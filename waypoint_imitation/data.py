"""Official real UAV-Flow parquet -> validated episodes -> causal action chunks."""
from collections import OrderedDict
from dataclasses import asdict
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import time
import uuid
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from .config import digest
from .util import SessionPause, atomic_copy, atomic_json, ensure_space, is_temp_storage_error, sha256, storage_status

SCHEMA = "uavflow-real-local-xyzyaw-v1"


class DatasetConflictError(RuntimeError): pass


def wrap(angle):
    return (angle+np.pi) % (2*np.pi)-np.pi


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def local_chunk(raw, t, horizon):
    """Waypoints ALL expressed in the heading frame at observation t; metres/radians."""
    raw = np.asarray(raw, dtype=np.float64)
    output = np.zeros((horizon, 4), np.float32); valid = np.zeros(horizon, np.float32)
    yaw = np.deg2rad(raw[t, 4]); R = rotation(yaw)
    for k in range(horizon):
        j = t+k+1
        if j >= len(raw): break
        output[k, :3] = R.T @ (raw[j, :3]-raw[t, :3])
        output[k, 3] = wrap(np.deg2rad(raw[j, 4])-yaw)
        valid[k] = 1
    return output, valid


def observed_state(raw, t):
    """Only measurements at/before t: current-heading velocity, yaw rate, roll/pitch sin/cos."""
    raw = np.asarray(raw, dtype=np.float64); state = np.zeros(8, np.float32)
    if t:
        dt = raw[t, 6]-raw[t-1, 6]
        state[:3] = rotation(np.deg2rad(raw[t, 4])).T @ (raw[t, :3]-raw[t-1, :3])/dt
        state[3] = wrap(np.deg2rad(raw[t, 4]-raw[t-1, 4]))/dt
    roll, pitch = np.deg2rad(raw[t, [3, 5]])
    state[4:] = [np.sin(roll), np.cos(roll), np.sin(pitch), np.cos(pitch)]
    return state


def validate_log(log, episode_id, cfg):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", episode_id): raise ValueError("Unsafe/invalid episode ID")
    raw = np.asarray(log["raw_logs"], dtype=np.float64)
    pre = np.asarray(log["preprocessed_logs"], dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 7 or len(raw)<2:
        raise ValueError("Real UAV-Flow requires [x,y,z,roll,yaw,pitch,timestamp] raw logs")
    if pre.shape != (len(raw), 6) or not np.isfinite(raw).all() or not np.isfinite(pre).all():
        raise ValueError("Invalid/nonfinite or unaligned poses")
    dt = np.diff(raw[:, 6])
    if np.any(dt <= 0) or np.max(np.abs(dt-1/cfg.expected_hz)) > cfg.max_dt_error_seconds:
        raise ValueError(f"Non-monotonic or irregular 5-Hz timestamps: {dt.min():.5f}..{dt.max():.5f}")
    speed = np.linalg.norm(np.diff(raw[:,:3],axis=0),axis=-1)/dt
    yaw_rate = np.rad2deg(np.abs(wrap(np.deg2rad(np.diff(raw[:,4])))))/dt
    if speed.max()>cfg.max_observed_speed_mps or yaw_rate.max()>cfg.max_observed_yaw_rate_deg_s:
        raise ValueError(f"Conservative telemetry quality gate: max speed={speed.max():.3f} m/s, yaw rate={yaw_rate.max():.3f} deg/s")
    instruction = log.get("instruction", "").strip()
    canonical = log.get("instruction_unified", "").strip()
    if not instruction or not canonical: raise ValueError("Missing natural-language instruction")
    return {"id": episode_id, "raw": raw.tolist(), "n": len(raw), "instruction": instruction,
            "instruction_unified": canonical, "schema": SCHEMA,
            "dt_range_seconds": [float(dt.min()), float(dt.max())],
            "max_observed_speed_mps":float(speed.max()),"max_observed_yaw_rate_deg_s":float(yaw_rate.max())}


def parquet_rows(path):
    import pyarrow.parquet as pq
    file = pq.ParquetFile(path)
    expected = {"id", "frame_idx", "image", "log"}
    if not expected.issubset(file.schema_arrow.names): raise ValueError("Unexpected parquet schema")
    for batch in file.iter_batches(batch_size=16, columns=sorted(expected)):
        yield from batch.to_pylist()


def source_files(cfg):
    from huggingface_hub import HfApi
    if not cfg.allow_download:
        inventory = Path(cfg.local_parquet_root)/"source_inventory.json"
        if not inventory.exists(): raise FileNotFoundError("Offline raw data needs the saved official source_inventory.json")
        data = json.loads(inventory.read_text())
        if data["dataset"]!=cfg.dataset or data["revision"]!=cfg.dataset_revision: raise ValueError("Offline inventory identity differs")
        files = data["files"]
    else:
        info = HfApi().dataset_info(cfg.dataset, revision=cfg.dataset_revision, files_metadata=True)
        if info.sha != cfg.dataset_revision: raise ValueError("Dataset commit changed")
        files = [{"name": p.rfilename, "size": p.size,
                  "sha256": p.lfs.sha256 if p.lfs else None} for p in info.siblings if p.rfilename.endswith(".parquet")]
    files.sort(key=lambda p:p["name"])
    if (not cfg.max_shards and len(files)!=54) or (cfg.max_shards and len(files)<cfg.max_shards):
        raise ValueError("Source inventory does not cover the requested pinned release/subset")
    selected = files[:cfg.max_shards or None]
    if cfg.local_parquet_root:
        for item in selected:
            item["local"] = str(Path(cfg.local_parquet_root)/item["name"])
            if not Path(item["local"]).exists(): raise FileNotFoundError(item["local"])
    return selected


def acquire_shard(cfg, item):
    if "local" in item: path = Path(item["local"])
    else:
        from huggingface_hub import hf_hub_download
        root = Path(cfg.temp_root)/"parquet"; ensure_space(root, item["size"])
        path = Path(hf_hub_download(cfg.dataset, item["name"], repo_type="dataset",
            revision=cfg.dataset_revision, local_dir=root, local_files_only=not cfg.allow_download))
    if path.stat().st_size != item["size"]: raise IOError("Parquet size differs from source inventory")
    if item.get("sha256") and sha256(path) != item["sha256"]: raise IOError("Parquet SHA256 differs from official LFS record")
    return path


def save_features(path, features):
    path = Path(path); ensure_space(path.parent, features.nbytes)
    tmp = path.with_name(path.name+".tmp")
    with tmp.open("wb") as f: np.save(f, features, allow_pickle=False)
    os.replace(tmp, path)


def prepare(cfg, deadline, extractor=None, rows_override=None, files_override=None):
    """Cross-shard safe, idempotent episode commits; no all-dataset RAM accumulation."""
    out = Path(cfg.output_root); cache = out/"features"; metadata = out/"episodes"
    for p in (cache, metadata): p.mkdir(parents=True, exist_ok=True)
    staging = Path(cfg.temp_root)/"pending_images"; staging.mkdir(parents=True, exist_ok=True)
    snapshots = out/"pending_snapshots"
    progress_path = out/"preparation.json"
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {
        "cache_identity": cfg.cache_identity(), "completed_shards": [], "complete": False,
        "rejected_episodes": {}, "source": {"dataset": cfg.dataset, "revision": cfg.dataset_revision},
        "development_subset": bool(cfg.max_shards), "encoded_episodes": 0}
    if progress["cache_identity"] != cfg.cache_identity(): raise ValueError("Incompatible cache/preparation configuration")
    if progress["complete"]: return build_manifest(cfg)
    if progress.get("pending_snapshot"):
        pending = snapshots/progress["pending_snapshot"]
        if not pending.is_dir(): raise FileNotFoundError("Saved preparation is missing its committed pending-image snapshot")
        shutil.copytree(pending,staging,dirs_exist_ok=True)
    # Recover feature transactions committed after the last shard/progress marker.
    recorded_count = progress.get("encoded_episodes",0)
    committed_ids = set()
    print("Checking saved episode/feature transactions before extraction...",flush=True)
    for path in metadata.glob("*.json"):
        record = json.loads(path.read_text())
        if not record.get("feature_sha256"): continue  # An unfinished episode is replayable.
        feature = cache/(path.stem+".npy")
        if not feature.is_file(): raise FileNotFoundError(f"Committed feature is missing from the saved output: {feature}")
        if sha256(feature) != record["feature_sha256"]: raise IOError(f"Feature checksum mismatch: {feature}")
        values = np.load(feature,mmap_mode="r",allow_pickle=False)
        if values.shape != (record["n"],4,cfg.vision_dim) or values.dtype != np.float16:
            raise ValueError(f"Invalid saved feature shape/dtype: {feature}")
        committed_ids.add(path.stem)
    progress["encoded_episodes"] = len(committed_ids)
    print(f"Recovered {len(committed_ids)} committed feature episodes; "
          f"{len(progress['completed_shards'])} completed shards. Existing features will be reused.",flush=True)
    files = files_override if files_override is not None else source_files(cfg)
    atomic_json(out/"source_inventory.json", {"dataset":cfg.dataset,"revision":cfg.dataset_revision,"files":files})
    if extractor is None:
        from .vision import Extractor
        extractor = Extractor(cfg)
    asset_info = getattr(extractor, "asset_info", {"fixture": True})
    precision = getattr(extractor, "dtype_name", "fixture")
    if "extraction_precision" in progress and progress["extraction_precision"] != precision:
        raise ValueError("Resume extraction precision changed; do not mix FP16/BF16/CPU feature caches")
    progress["extraction_precision"] = precision
    atomic_json(out/"visual_assets.json", asset_info)
    atomic_json(out/"resume_recovery.json",{
        "recorded_encoded_episodes":recorded_count,"recovered_encoded_episodes":len(committed_ids),
        "completed_shards":len(progress["completed_shards"]),"extraction_precision":precision,
        "policy":"Reuse committed features; replay unfinished shards without changing feature mathematics"})
    atomic_json(progress_path,progress)
    records = {}; seen = {}; rejected = progress["rejected_episodes"]
    ready = []; ready_ids = set(); ready_frames = 0

    def flush_ready(shard_name):
        nonlocal ready_frames
        if not ready: return
        paths = [path for _,episode_paths,_ in ready for path in episode_paths]
        values = extractor(paths, deadline)
        if values.shape != (len(paths),4,cfg.vision_dim) or not np.isfinite(values).all():
            raise ValueError("Invalid frozen feature array; no episode in this group was committed")
        offset = 0
        for record,episode_paths,image_hashes in ready:
            eid = record["id"]; feature_path = cache/(eid+".npy")
            episode_values = values[offset:offset+len(episode_paths)].astype(np.float16)
            save_features(feature_path,episode_values); offset += len(episode_paths)
            record.update(feature_sha256=sha256(feature_path),frame_sha256=image_hashes)
            atomic_json(metadata/(eid+".json"),record)
            committed_ids.add(eid); seen.pop(eid,None)
            progress["encoded_episodes"] += 1
            try: shutil.rmtree(staging/eid)
            except OSError as error:
                # rmtree can report a relative name from its dir_fd traversal.
                raise OSError(error.errno,error.strerror,str(staging/eid)) from error
            if progress["encoded_episodes"] % 20 == 0:
                print(f"Prepared episodes: {progress['encoded_episodes']}; current shard: {shard_name}",flush=True)
        ready.clear(); ready_ids.clear(); ready_frames=0
        if hasattr(extractor,"diagnostics"):
            performance = extractor.diagnostics()
            performance.update(encoded_episodes=progress["encoded_episodes"],current_shard=shard_name)
            atomic_json(out/"feature_performance.json",performance)

    def commit():
        # Immutable snapshots + an atomic pointer protect the LAST committed shard boundary
        # even if a kernel dies halfway through copying the next pending-image snapshot.
        new_snapshot = None
        # A failed write can leave .writing files, and a failed cleanup can leave
        # images for an already committed feature. Neither belongs in a snapshot.
        pending = [(folder,sorted(folder.glob("*.jpg"))) for folder in staging.iterdir()
                   if folder.is_dir() and folder.name not in committed_ids]
        pending = [(folder,images) for folder,images in pending if images]
        if pending:
            needed = sum(p.stat().st_size for _,images in pending for p in images)
            ensure_space(out, needed)
            snapshots.mkdir(exist_ok=True); new_snapshot = snapshots/uuid.uuid4().hex
            new_snapshot.mkdir()
            for folder,images in pending:
                for image in images: atomic_copy(image,new_snapshot/folder.name/image.name)
        progress["pending_snapshot"] = new_snapshot.name if new_snapshot else None
        atomic_json(progress_path, progress)
        if snapshots.exists():
            for old_snapshot in snapshots.iterdir():
                if old_snapshot.is_dir() and old_snapshot != new_snapshot: shutil.rmtree(old_snapshot)

    def get_record(row):
        eid = row["id"]
        text_hash = hashlib.sha256(row["log"].encode()).hexdigest()
        if eid in records:
            record = records[eid]
            if text_hash != record["log_text_sha256"] and digest(json.loads(row["log"])) != record["log_hash"]:
                raise DatasetConflictError(f"Conflicting repeated logs for {eid}")
            return record
        log = json.loads(row["log"])
        record = validate_log(log, eid, cfg)
        log_hash = digest(log)
        record["log_hash"] = log_hash
        record["log_text_sha256"] = text_hash
        path = metadata/(eid+".json")
        if path.exists():
            stored = json.loads(path.read_text())
            if stored["log_hash"] != log_hash: raise DatasetConflictError(f"Conflicting logs for episode {eid}")
            record = stored
        else: atomic_json(path, record)
        records[eid] = record
        return record

    try:
        for item in files:
            if item["name"] in progress["completed_shards"]: continue
            if time.monotonic()>deadline-180: commit(); raise SessionPause("Preparation budget reached before next shard")
            path = None if rows_override is not None else acquire_shard(cfg, item)
            iterator = rows_override(item) if rows_override is not None else parquet_rows(path)
            for row in iterator:
                if time.monotonic()>deadline-120:
                    commit(); raise SessionPause("Preparation budget reached; pending images saved before the next frame write")
                eid = row["id"]
                if eid in rejected: continue
                try: record = get_record(row)
                except (KeyError, ValueError, TypeError) as error:
                    rejected[eid] = str(error); continue
                feature_path = cache/(eid+".npy")
                if record.get("feature_sha256") and feature_path.exists(): continue
                frame = int(row["frame_idx"])
                if frame<0 or frame>=record["n"]:
                    raise ValueError(f"Frame outside log length: {eid}/{frame}")
                image = row["image"]
                encoded = image.get("bytes") if isinstance(image, dict) else None
                if not encoded: raise ValueError("Parquet image must carry embedded bytes, not an inaccessible path")
                folder = staging/eid; folder.mkdir(exist_ok=True)
                frame_path = folder/f"{frame:06d}.jpg"
                if frame_path.exists() and frame_path.read_bytes() != encoded:
                    raise ValueError(f"Conflicting duplicate frame {eid}/{frame}")
                if eid in ready_ids: continue  # already queued; duplicate bytes were checked above
                temporary_frame = frame_path.with_suffix(".writing")
                temporary_frame.write_bytes(encoded); os.replace(temporary_frame,frame_path)
                if eid not in seen: seen[eid] = set(p.stem for p in folder.glob("*.jpg"))
                seen[eid].add(frame_path.stem)
                if len(seen[eid]) != record["n"]: continue
                paths = [folder/f"{i:06d}.jpg" for i in range(record["n"])]
                image_hashes = [sha256(p) for p in paths]
                ready.append((record,paths,image_hashes)); ready_ids.add(eid); ready_frames+=len(paths)
                # Aggregate complete short episodes to fill BOTH extraction GPUs;
                # preserve episode boundaries when atomically committing results.
                if ready_frames >= getattr(extractor,"target_batch_size",1) or time.monotonic()>deadline-180:
                    flush_ready(item["name"])
                if time.monotonic()>deadline-120:
                    flush_ready(item["name"])
                    commit(); raise SessionPause("Preparation paused after a committed episode; current shard is replayed safely")
            flush_ready(item["name"])
            progress["completed_shards"].append(item["name"]); commit()
            if path is not None and not cfg.keep_parquet and not cfg.local_parquet_root: path.unlink()
        incomplete = sorted(p.stem for p in metadata.glob("*.json") if not (cache/(p.stem+".npy")).exists())
        progress["incomplete_excluded"] = incomplete
        progress["complete"] = True; commit()
    except OSError as error:
        if not is_temp_storage_error(error,cfg.temp_root): raise
        # Scratch can become read-only during a long session. Reading it may
        # still work: rescue pending frames to working before reporting a pause.
        # If rescue/working storage fails, propagate that error rather than claim
        # to have saved a complete continuation point.
        commit()
        atomic_json(out/"storage_interruption.json",{
            "status":"saved_for_resume","errno":error.errno,"error":str(error),
            "filename":error.filename,"temp_root":cfg.temp_root,
            "temp_volume":storage_status(cfg.temp_root),
            "encoded_episodes":progress["encoded_episodes"],
            "completed_shards":len(progress["completed_shards"]),
            "pending_snapshot":progress.get("pending_snapshot"),
            "next":"Save the complete working output and attach it in a fresh Kaggle session"})
        raise SessionPause(f"Temporary storage is unavailable ({error.strerror}); "
            f"saved {progress['encoded_episodes']} committed episodes and pending images. "
            "Continue from this output in a fresh Kaggle session.") from error
    finally:
        if hasattr(extractor,"close"): extractor.close()
        elif hasattr(extractor, "model"): del extractor.model
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    return build_manifest(cfg)


def build_manifest(cfg):
    out = Path(cfg.output_root)
    progress = json.loads((out/"preparation.json").read_text())
    if not progress["complete"]: raise ValueError("Preparation is incomplete")
    records = []
    for path in sorted((out/"episodes").glob("*.json")):
        record = json.loads(path.read_text()); feature = out/"features"/(record["id"]+".npy")
        if not record.get("feature_sha256"): continue
        if not feature.is_file(): raise FileNotFoundError(f"Committed feature is missing from the saved output: {feature}")
        if sha256(feature) != record["feature_sha256"]: raise IOError(f"Feature checksum mismatch: {feature}")
        records.append(record)
    if len(records)<3: raise ValueError("Need at least three valid episodes")
    groups = {}
    for r in records:
        if cfg.split_group == "recording_day":
            if not re.match(r"^\d{4}-\d{2}-\d{2}_", r["id"]): raise ValueError("Cannot derive recording day")
            group = r["id"][:10]
        else: group = r["id"]
        groups[r["id"]] = group
    parent = {g:g for g in groups.values()}
    def find(g):
        while parent[g] != g: parent[g] = parent[parent[g]]; g = parent[g]
        return g
    owner = {}; duplicate_edges = 0
    for r in records:
        g = groups[r["id"]]
        for frame_hash in r["frame_sha256"]:
            if frame_hash in owner:
                a, b = find(g), find(owner[frame_hash])
                if a != b: parent[max(a,b)] = min(a,b); duplicate_edges += 1
            else: owner[frame_hash] = g
    unique = sorted({find(g) for g in groups.values()}, key=lambda g:digest([cfg.split_seed,g]))
    if len(unique)<3:
        raise ValueError("Fewer than three independent groups after duplicate-frame merging. Use more data; episode split is an explicitly weaker development option.")
    nt = max(1, min(len(unique)-2, int(len(unique)*cfg.train_fraction)))
    nv = max(1, min(len(unique)-nt-1, int(len(unique)*cfg.val_fraction)))
    assignment = {g: ("train" if i<nt else "val" if i<nt+nv else "test") for i,g in enumerate(unique)}
    episodes = []
    for r in records:
        episodes.append({"id": r["id"], "n": r["n"], "split": assignment[find(groups[r["id"]])],
            "group": find(groups[r["id"]]), "feature_sha256": r["feature_sha256"], "log_hash": r["log_hash"]})
    manifest = {"schema": SCHEMA, "dataset": cfg.dataset, "revision": cfg.dataset_revision,
        "cache_identity": cfg.cache_identity(), "extraction_precision": progress["extraction_precision"],
        "development_subset": bool(cfg.max_shards), "split_group": cfg.split_group,
        "split_seed": cfg.split_seed, "split_fractions": [cfg.train_fraction,cfg.val_fraction],
        "duplicate_group_merges": duplicate_edges, "episodes": episodes,
        "scope": "Held-out recording groups; site identities unavailable. No unseen-site claim."}
    manifest["fingerprint"] = digest(manifest)
    old = out/"manifest.json"
    if old.exists() and json.loads(old.read_text())["fingerprint"] != manifest["fingerprint"]:
        raise ValueError("Manifest/split changed; use a fresh output root")
    atomic_json(old, manifest)
    by_split = {}
    for split in ("train","val","test"):
        selected = [e for e in episodes if e["split"]==split]
        by_split[split] = {"episodes":len(selected),"frames":sum(e["n"] for e in selected),
            "groups":len({e["group"] for e in selected}),
            "windows":sum(len(range(0,e["n"]-1,cfg.window_stride)) for e in selected)}
    record_by_id = {r["id"]:r for r in records}
    train_commands = {record_by_id[e["id"]]["instruction_unified"] for e in episodes if e["split"]=="train"}
    test_commands = {record_by_id[e["id"]]["instruction_unified"] for e in episodes if e["split"]=="test"}
    atomic_json(out/"data_quality.json",{"splits":by_split,"rejected_episodes":progress["rejected_episodes"],
        "incomplete_excluded":progress.get("incomplete_excluded",[]),"duplicate_group_merges":duplicate_edges,
        "unique_train_canonical_instructions":len(train_commands),"unique_test_canonical_instructions":len(test_commands),
        "test_canonical_instructions_also_in_train":len(test_commands&train_commands),
        "quality_gate_speed_mps":cfg.max_observed_speed_mps,"quality_gate_yaw_deg_s":cfg.max_observed_yaw_rate_deg_s,
        "limitations":["No authoritative site labels; recording days are grouping proxies",
            "Exact encoded-frame duplicates are merged; near-duplicate scenes and annotation correctness are not certified"]})
    return manifest


class FlowDataset(Dataset):
    def __init__(self, cfg, manifest, split, episode_ids=None, stop_check=None):
        self.cfg = cfg; self.root = Path(cfg.cached_data_root or cfg.output_root); self.episodes = {}; self.samples = []; self._cache = OrderedDict()
        for entry in manifest["episodes"]:
            if entry["split"] != split or (episode_ids is not None and entry["id"] not in episode_ids): continue
            if stop_check is not None:
                stop_check()
            record = json.loads((self.root/"episodes"/(entry["id"]+".json")).read_text())
            record["raw"] = np.asarray(record["raw"], np.float64)
            record["group"] = entry["group"]
            self.episodes[entry["id"]] = record
            self.samples += [(entry["id"], t) for t in range(0, entry["n"]-1, cfg.window_stride)]
        if not self.samples: raise ValueError(f"Empty split: {split}")

    def __len__(self): return len(self.samples)

    def features(self, eid):
        if eid not in self._cache:
            self._cache[eid] = np.load(self.root/"features"/(eid+".npy"), mmap_mode="r", allow_pickle=False)
            if len(self._cache)>32: self._cache.popitem(last=False)
        self._cache.move_to_end(eid)
        return self._cache[eid]

    def __getitem__(self, index):
        eid, t = self.samples[index]; r = self.episodes[eid]; f = self.features(eid)
        times = np.arange(t-self.cfg.history+1, t+1)
        history_mask = times>=0; observed = f[np.maximum(times,0)].copy().astype(np.float32)
        action, valid = local_chunk(r["raw"], t, self.cfg.horizon)
        future_t = min(t+self.cfg.horizon, r["n"]-1)
        return {"features": torch.from_numpy(observed), "history_mask": torch.from_numpy(history_mask),
            "future": torch.from_numpy(f[future_t].copy().astype(np.float32)),
            "world_mask": torch.tensor(float(t+self.cfg.horizon<r["n"])),
            "state": torch.from_numpy(observed_state(r["raw"],t)),
            "action": torch.from_numpy(action), "action_mask": torch.from_numpy(valid),
            "horizon_dt":torch.tensor([float(r["raw"][min(t+k+1,r["n"]-1),6]-r["raw"][t,6]) for k in range(self.cfg.horizon)]),
            "instruction": r["instruction"], "canonical": r["instruction_unified"], "episode": eid,
            "t": t, "frame_time": float(r["raw"][t,6])}


def training_statistics(data):
    sums = np.zeros((data.cfg.horizon,3)); squares = sums.copy(); counts = np.zeros(data.cfg.horizon)
    yaw_sin = np.zeros(data.cfg.horizon); yaw_cos = yaw_sin.copy(); states = []
    for eid,t in data.samples:
        raw = data.episodes[eid]["raw"]; a, mask = local_chunk(raw,t,data.cfg.horizon)
        sums += a[:,:3]*mask[:,None]; squares += a[:,:3]**2*mask[:,None]; counts += mask
        yaw_sin += np.sin(a[:,3])*mask; yaw_cos += np.cos(a[:,3])*mask
        states.append(observed_state(raw,t))
    if (counts==0).any(): raise ValueError("Training split lacks labels for an action horizon")
    mean = sums/counts[:,None]; std = np.sqrt(np.maximum(squares/counts[:,None]-mean**2,0))
    states = np.asarray(states, np.float64)
    return {"action_mean": mean.tolist(), "action_scale": np.maximum(std,.02).tolist(),
        "mean_yaw": np.arctan2(yaw_sin,yaw_cos).tolist(), "state_mean": states.mean(0).tolist(),
        "state_scale": np.maximum(states.std(0),.05).tolist(), "source_split": "train"}
