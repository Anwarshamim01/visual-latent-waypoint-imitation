"""Pinned official V-JEPA2.1 architecture and verified weights; no UZH dependencies."""
from pathlib import Path
import hashlib, http.client, json, os, shutil, ssl, subprocess, sys, time, urllib.request, urllib.error
import torch
from .util import atomic_torch, atomic_json, sha256 as file_hash
WEIGHT_URL = "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt"
WEIGHT_URLS = (
    "https://s3.us-west-2.amazonaws.com/dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt",
    WEIGHT_URL,
)
WEIGHT_SHA256 = "7ea9b7cb4a75d10644a8a8d42cff9e177b10dca8f02173f0eaf2b0bed82838c6"
WEIGHT_BYTES = 5151198524

def tls_context():
    """Use a current CA bundle while retaining hostname and expiry verification."""
    import certifi
    cafile = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE") or certifi.where()
    return ssl.create_default_context(cafile=cafile)


def certificate_error(error):
    cause = getattr(error,"reason",error)
    return isinstance(cause,ssl.SSLCertVerificationError)


def download(url, destination, expected_sha256=None, attempts=3):
    """Bounded retry, range resume and verified TLS; promotion follows checksum validation."""
    if not url.startswith("https://"): raise ValueError("Checkpoint downloads require HTTPS")
    destination = Path(destination); destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".part")
    for attempt in range(attempts):
        offset = tmp.stat().st_size if tmp.exists() else 0
        if offset and expected_sha256 and file_hash(tmp)==expected_sha256:
            os.replace(tmp,destination); return str(destination)
        headers = {"User-Agent":"UAVFlow-Waypoint-Imitation","Accept-Encoding":"identity"}
        if offset: headers["Range"] = f"bytes={offset}-"
        try:
            request = urllib.request.Request(url,headers=headers)
            with urllib.request.urlopen(request,timeout=120,context=tls_context()) as response:
                append = response.status==206
                if append and not response.headers.get("Content-Range","").startswith(f"bytes {offset}-"):
                    raise ValueError("Unexpected download range; partial bytes were not changed")
                if response.status not in (200,206): raise IOError(f"Unexpected download status {response.status}")
                if not append: offset=0
                expected=int(response.headers.get("Content-Length",0))
                if expected and shutil.disk_usage(destination.parent).free < expected+2**30:
                    raise OSError("Not enough temp space for the remaining checkpoint download")
                with tmp.open("ab" if append else "wb") as stream:
                    shutil.copyfileobj(response,stream,length=2**20)
            if expected and tmp.stat().st_size!=offset+expected:
                raise IOError("Incomplete checkpoint download; only the .part file was retained")
            if expected_sha256 and file_hash(tmp)!=expected_sha256:
                # Never allow a failed mirror's bytes to contaminate another attempt.
                tmp.unlink()
                raise ValueError("Downloaded checkpoint SHA256 differs from the pinned official file")
            os.replace(tmp,destination); return str(destination)
        except urllib.error.HTTPError as error:
            if error.code==416 and offset:
                tmp.unlink(missing_ok=True)
            elif error.code not in (408,429,500,502,503,504): raise
            if attempt+1==attempts: raise
        except (urllib.error.URLError,TimeoutError,ConnectionError,http.client.IncompleteRead,IOError) as error:
            if certificate_error(error) or isinstance(error,PermissionError) or "Not enough temp space" in str(error): raise
            if attempt+1==attempts: raise
        print(f"Checkpoint download interrupted; retry {attempt+2}/{attempts}: {url}",flush=True)
        time.sleep(min(2**attempt,4))
    raise IOError("Checkpoint download attempts exhausted")


def preflight_checkpoint(cfg):
    """Check verified endpoint availability before copying an attached run."""
    attached = getattr(cfg,"vjepa_weights","")
    if attached:
        path=Path(attached)
        if not path.is_file(): raise FileNotFoundError(f"Attached VJEPA_WEIGHTS does not exist: {path}")
        if file_hash(path)!=WEIGHT_SHA256: raise ValueError("Attached VJEPA_WEIGHTS is not the pinned official checkpoint")
        return {"source":"attached","path":str(path),"sha256":WEIGHT_SHA256,"bytes":path.stat().st_size}
    original=Path(cfg.assets_root)/"vjepa2_1_vitl_dist_vitG_384.pt"
    lean=Path(cfg.assets_root)/"vjepa2_1_vitl_encoder_only.pt"; metadata=Path(cfg.assets_root)/"vjepa_encoder_asset.json"
    if original.is_file() and file_hash(original)==WEIGHT_SHA256:
        return {"source":"cached","path":str(original),"sha256":WEIGHT_SHA256}
    if lean.is_file() and metadata.is_file():
        info=json.loads(metadata.read_text())
        if info.get("official_checkpoint_sha256")==WEIGHT_SHA256 and info.get("encoder_sha256")==file_hash(lean):
            return {"source":"cached_encoder","path":str(lean),"sha256":WEIGHT_SHA256}
    if not cfg.allow_download: raise FileNotFoundError("Attach the pinned official VJEPA_WEIGHTS or enable Internet")
    errors=[]
    for url in WEIGHT_URLS:
        for attempt in range(2):
            try:
                request=urllib.request.Request(url,method="HEAD",headers={"User-Agent":"UAVFlow-Waypoint-Imitation"})
                with urllib.request.urlopen(request,timeout=20,context=tls_context()) as response:
                    size=int(response.headers.get("Content-Length",0))
                    if response.status!=200 or size!=WEIGHT_BYTES:
                        raise ValueError("Endpoint is not the expected official checkpoint size")
                    result={"source":"verified_https","url":url,"bytes":size,"expected_sha256":WEIGHT_SHA256,
                        "etag":response.headers.get("ETag"),"certificate_verification":True}
                    root=Path(cfg.assets_root);root.mkdir(parents=True,exist_ok=True)
                    atomic_json(root/"checkpoint_endpoint.json",result)
                    return result
            except (OSError,ValueError) as error:
                errors.append(f"{url}: {error}")
                if certificate_error(error): break
                if attempt==0: time.sleep(1)
    raise ConnectionError("No verified checkpoint endpoint is reachable. Attach the original official checkpoint through VJEPA_WEIGHTS, or retry with working Internet/CA certificates. TLS verification was not disabled. "+"; ".join(errors))


def download_checkpoint(destination, preferred_url=None):
    urls=list(WEIGHT_URLS)
    if preferred_url in urls: urls.remove(preferred_url); urls.insert(0,preferred_url)
    errors=[]
    for url in urls:
        try:
            print(f"Downloading pinned V-JEPA2.1 checkpoint over verified HTTPS: {url}",flush=True)
            download(url,destination,expected_sha256=WEIGHT_SHA256)
            return url
        except (OSError,ValueError) as error:
            if isinstance(error,PermissionError) or "Not enough temp space" in str(error): raise
            errors.append(f"{url}: {error}")
            print("Checkpoint endpoint failed; trying the next official endpoint",flush=True)
    raise ConnectionError("All official checkpoint download endpoints failed; the original SHA256 remains required. "+"; ".join(errors))

def load_vision(cfg, device):
    """Use the actual V-JEPA2.1 architecture, not the incompatible older ViT class."""
    repo = Path(cfg.assets_root) / f"vjepa2-{cfg.vjepa_revision[:12]}"
    if not (repo / ".git").exists():
        if not cfg.allow_download:
            raise FileNotFoundError(f"Missing pinned V-JEPA source: {repo}")
        repo.mkdir(parents=True, exist_ok=True)
        for args in (["git", "init"], ["git", "remote", "add", "origin",
                     "https://github.com/facebookresearch/vjepa2.git"]):
            subprocess.run(args, cwd=repo, check=True, capture_output=True)
    try:
        actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True, stderr=subprocess.DEVNULL).strip()
    except subprocess.CalledProcessError:
        if not cfg.allow_download:raise FileNotFoundError("Pinned source checkout is incomplete.")
        for args in (["git","fetch","--depth","1","origin",cfg.vjepa_revision],
                     ["git","checkout","--detach","FETCH_HEAD"]):
            subprocess.run(args,cwd=repo,check=True,capture_output=True)
        actual=subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip()
    if actual != cfg.vjepa_revision:
        raise RuntimeError("V-JEPA source revision differs from the recorded configuration.")
    attached=getattr(cfg,"vjepa_weights","")
    original = Path(attached) if attached else Path(cfg.assets_root) / "vjepa2_1_vitl_dist_vitG_384.pt"
    lean = Path(cfg.assets_root) / "vjepa2_1_vitl_encoder_only.pt"
    asset_meta = Path(cfg.assets_root) / "vjepa_encoder_asset.json"
    origin = WEIGHT_URL
    reusable = False
    asset_info = {}
    if lean.exists() and asset_meta.exists():
        asset_info = json.loads(asset_meta.read_text())
        reusable = (asset_info.get("origin") == origin and asset_info.get("encoder_sha256") == file_hash(lean)
            and asset_info.get("official_checkpoint_sha256")==WEIGHT_SHA256)
    weights = lean if reusable else original
    if not weights.exists():
        if attached or not cfg.allow_download:
            raise FileNotFoundError(weights)
        endpoint=Path(cfg.assets_root)/"checkpoint_endpoint.json"
        preferred=json.loads(endpoint.read_text()).get("url") if endpoint.exists() else None
        actual_url=download_checkpoint(weights,preferred)
    else: actual_url=asset_info.get("download_url",str(original) if attached else WEIGHT_URL)
    if not reusable and file_hash(weights)!=WEIGHT_SHA256:
        raise ValueError("The visual checkpoint does not match the verified official V-JEPA2.1 file SHA256.")
    sys.path.insert(0, str(repo))
    from app.vjepa_2_1.models import vision_transformer as architecture
    from src.hub.backbones import _clean_backbone_key
    encoder = architecture.vit_large(
        patch_size=16, img_size=(384, 384), num_frames=64, tubelet_size=2,
        use_sdpa=True, use_silu=False, wide_silu=True, uniform_power=False,
        use_rope=True, img_temporal_dim_size=1, interpolate_rope=True)
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    if "ema_encoder" not in checkpoint:
        raise KeyError(f"Expected ema_encoder in official ViT-L2.1 checkpoint; found {list(checkpoint)[:10]}")
    state = _clean_backbone_key(checkpoint["ema_encoder"])
    encoder.load_state_dict(state, strict=True)
    original_hash = asset_info["official_checkpoint_sha256"] if reusable else file_hash(weights)
    if not reusable:
        # Official download is ~5.15 GB and includes unused training state. Keep
        # a strictly loaded encoder-only derivative; never delete attached inputs.
        atomic_torch(lean, {"ema_encoder": state})
        atomic_json(asset_meta, {"origin": origin, "official_checkpoint_sha256": original_hash,
                                "encoder_sha256": file_hash(lean), "source_revision": actual,"download_url":actual_url})
    del checkpoint
    del state
    encoder.requires_grad_(False).eval().to(device)
    return encoder, {"source_revision": actual, "checkpoint_sha256": original_hash,
                     "frozen_parameters": sum(p.numel() for p in encoder.parameters()),"download_url":actual_url}
