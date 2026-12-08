"""Kaggle entry point: large ephemeral data/assets, persistent resumable outputs."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import time
import torch
from .checkpoint_compatibility import source_matches
from .config import Config
from .data import prepare
from .train import train
from .util import SessionPause, atomic_copy, atomic_json, ensure_space, probe_writable, sha256, source_identity


def setup_storage(cfg):
    temporary = Path(cfg.temp_root); output = Path(cfg.output_root)
    for folder in (temporary,output): folder.mkdir(parents=True,exist_ok=True)
    os.environ["HF_HOME"] = str(temporary/"assets/hf_home")
    os.environ["TORCH_HOME"] = str(temporary/"assets/torch_home")
    os.environ["PIP_CACHE_DIR"] = str(temporary/"pip")
    os.environ["TMPDIR"] = str(temporary/"tmp"); Path(os.environ["TMPDIR"]).mkdir(parents=True,exist_ok=True)
    # Real available space is measured; no assumption that every Kaggle session has 1.7 TB.
    atomic_json(output/"storage.json",{str(p):probe_writable(p) for p in (temporary,output)})


def restore_output(cfg):
    if not cfg.resume_root: return
    source = Path(cfg.resume_root).resolve(); destination = Path(cfg.output_root).resolve()
    if source==destination: return
    if not (source/"preparation.json").exists(): raise FileNotFoundError("Resume root must contain preparation.json, not a UZH cache")
    if json.loads((source/"preparation.json").read_text())["cache_identity"] != cfg.cache_identity():
        raise ValueError("Attached output belongs to a different dataset/cache configuration")
    # Do not overwrite newer optimizer state or silently combine two divergent runs.
    incoming = source/"experiments"/cfg.run_name/"status.json"
    existing = destination/"experiments"/cfg.run_name/"status.json"
    if existing.exists() and incoming.exists():
        if existing.read_bytes()!=incoming.read_bytes(): raise ValueError("Local training already differs: resume its own output root or use a fresh kernel")
    needed = sum(p.stat().st_size for p in source.rglob("*") if p.is_file() and not (destination/p.relative_to(source)).exists())
    ensure_space(destination,needed)
    for path in sorted(source.rglob("*")):
        if not path.is_file(): continue
        target = destination/path.relative_to(source)
        if target.exists():
            if sha256(path)!=sha256(target): raise ValueError(f"Conflicting resume output: {target}")
        else: atomic_copy(path,target)


def run(cfg, stage="all", mode="fresh", deadline=None):
    cfg.validate(); setup_storage(cfg)
    if torch.device(cfg.device).type=="cuda" and not torch.cuda.is_available(): raise RuntimeError("Enable a Kaggle GPU")
    deadline = deadline or time.monotonic()+cfg.session_hours*3600
    if mode=="resume": restore_output(cfg)
    elif cfg.resume_root: raise ValueError("Set mode=resume to restore an attached new-protocol output")
    out = Path(cfg.output_root); checkpoint = out/"experiments"/cfg.run_name/"last.pt"
    if mode=="fresh" and checkpoint.exists(): raise ValueError("A task checkpoint exists; use mode=resume or a new output root")
    identity_path = out/"code_identity.json"
    if identity_path.exists() and not source_matches(json.loads(identity_path.read_text()), source_identity()):
        raise ValueError("Output was created with different source code; use a fresh output root")
    atomic_json(identity_path,source_identity()); atomic_json(out/"config.json",asdict(cfg))
    current_stage = "prepare"
    try:
        if stage in ("prepare","all"):
            manifest = prepare(cfg,deadline)
        else:
            if not (out/"manifest.json").exists(): raise FileNotFoundError("Prepare the NEW UAV-Flow features before training")
            from .data import build_manifest
            manifest = build_manifest(cfg)
        if stage=="prepare":
            status = {"status":"prepared","next":"Use this feature cache for the study stage."}
        else:
            current_stage = "train"
            train(cfg,manifest,deadline)
            status = {"status":"complete","scope":"One trained variant/seed plus offline test evaluation; closed-loop evaluation is separate"}
    except SessionPause as pause:
        status = {"status":"paused","stage":current_stage,"reason":str(pause),
            "next":"Save and attach the complete working output to continue preparation."}
    except Exception as error:
        atomic_json(out/"pipeline_status.json",{"status":"error","stage":current_stage,"error":repr(error)})
        raise
    atomic_json(out/"pipeline_status.json",status); print(json.dumps(status,indent=2),flush=True)
    from .reports import summarize
    print(json.dumps(summarize(out),indent=2),flush=True)
    return status


def main():
    p = argparse.ArgumentParser(); p.add_argument("--config",required=True); p.add_argument("--stage",choices=("all","prepare","train"),default="all")
    p.add_argument("--mode",choices=("fresh","resume"),default="fresh"); p.add_argument("--deadline",type=float)
    args = p.parse_args(); cfg = Config(**json.loads(Path(args.config).read_text()))
    run(cfg,args.stage,args.mode,args.deadline)


if __name__ == "__main__": main()
