import contextlib
import errno
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import shutil
import signal
import time
import uuid
import numpy as np
import torch


class SessionPause(Exception):
    """A committed session boundary, not a completed scientific experiment."""


@contextlib.contextmanager
def stop_on_signal():
    """Defer a catchable shutdown to the next safe checkpoint boundary."""
    owner_pid = os.getpid()
    handlers = {number: signal.getsignal(number) for number in (signal.SIGTERM, signal.SIGINT)}
    requested = None

    def defer(number, _frame):
        nonlocal requested
        if os.getpid() != owner_pid:
            # Do not keep forked data-loader workers alive on termination.
            signal.signal(number, signal.SIG_DFL)
            os.kill(os.getpid(), number)
            return
        if requested is None:
            requested = number

    def check():
        if requested is not None:
            raise SessionPause(f"Shutdown requested ({signal.Signals(requested).name})")

    for number in handlers:
        signal.signal(number, defer)
    try:
        yield check
    finally:
        for number, handler in handlers.items():
            signal.signal(number, handler)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4*1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False, default=str))
    os.replace(tmp, path)


def atomic_torch(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+".tmp")
    torch.save(value, tmp); os.replace(tmp, path)


def atomic_copy(source, destination):
    destination = Path(destination); destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name(destination.name+".copying")
    shutil.copy2(source, tmp); os.replace(tmp, destination)


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def precision_dtype(cfg, device):
    if torch.device(device).type != "cuda" or cfg.precision == "fp32": return torch.float32
    # Allocation/emulation support is not native tensor-core support. Check the
    # requested device, including inside each encoder worker thread.
    native_bf16 = torch.cuda.get_device_capability(torch.device(device))[0] >= 8
    if cfg.precision == "bf16":
        if not native_bf16: raise RuntimeError("BF16 needs native Ampere-or-newer hardware; use auto/FP16 on T4")
        return torch.bfloat16
    if cfg.precision == "fp16": return torch.float16
    return torch.bfloat16 if native_bf16 else torch.float16


def autocast(cfg, device):
    dtype = precision_dtype(cfg, device)
    return torch.autocast("cuda", dtype=dtype) if dtype != torch.float32 else contextlib.nullcontext()


def ensure_space(path, needed_bytes, reserve=2*1024**3):
    path = Path(path); path.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(path).free
    if free < needed_bytes+reserve:
        raise OSError(errno.ENOSPC,
            f"Need {(needed_bytes+reserve)/2**30:.2f} GiB, free {free/2**30:.2f} GiB",str(path))


def storage_status(path):
    """Measure the volume, including inodes and its current read-only flag."""
    stats = os.statvfs(path)
    return {"free_gib":stats.f_bavail*stats.f_frsize/2**30,
            "available_inodes":stats.f_favail,
            "read_only":bool(stats.f_flag & os.ST_RDONLY)}


def probe_writable(path):
    """Check actual create/write/rename/delete operations before expensive work."""
    path = Path(path); path.mkdir(parents=True,exist_ok=True)
    probe = path/(".write_probe_"+uuid.uuid4().hex)
    renamed = probe.with_suffix(".renamed")
    try:
        with probe.open("xb") as stream:
            stream.write(b"storage write probe\n"); stream.flush(); os.fsync(stream.fileno())
        os.replace(probe,renamed); renamed.unlink()
    finally:
        for item in (probe,renamed):
            try: item.unlink(missing_ok=True)
            except OSError: pass  # Preserve the original failing operation.
    return storage_status(path)


def is_temp_storage_error(error, temp_root):
    """Only recover known storage failures whose reported path is in scratch."""
    if error.errno not in (errno.EROFS,errno.ENOSPC,errno.EDQUOT): return False
    root = Path(temp_root).resolve()
    return any(name and Path(name).resolve().is_relative_to(root)
               for name in (error.filename,error.filename2))


def source_identity():
    root = Path(__file__).parent
    return {p.name: sha256(p) for p in sorted(root.glob("*.py"))
            if p.name not in ("build_notebook.py", "build_closeout_notebook.py")}


def runtime_identity(cfg):
    import platform
    versions = {name:importlib.metadata.version(name) for name in ("torch","transformers","tokenizers","numpy","huggingface_hub")}
    versions.update(python=platform.python_version(),device_type=torch.device(cfg.device).type,
        precision=str(precision_dtype(cfg,cfg.device)),deterministic_algorithms=torch.are_deterministic_algorithms_enabled())
    if torch.device(cfg.device).type=="cuda": versions["gpu_capability"] = list(torch.cuda.get_device_capability(cfg.device))
    return versions


def move_batch(batch, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def remaining(deadline):
    return deadline-time.monotonic()
