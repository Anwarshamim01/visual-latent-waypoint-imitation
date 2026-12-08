"""Frozen spatial features with adaptive per-GPU batches and overlapped decoding."""
from concurrent.futures import ThreadPoolExecutor
import contextlib
import copy
import gc
import time
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from .util import autocast, precision_dtype

BATCH_LEVELS = (512,256,128,64,32,16,8,4)


def image_tensor(image, resolution=384):
    # Same full-field-of-view transform and FP32 normalization as the original cache.
    array = np.array(image.convert("RGB").resize((resolution,resolution),Image.Resampling.BICUBIC),copy=True)
    x = torch.from_numpy(array).permute(2,0,1).float()/255
    return (x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]


def read_frame(path):
    with Image.open(path) as image: return image_tensor(image)


class SpatialEncoder(nn.Module):
    def __init__(self,backbone,cfg):
        super().__init__(); self.backbone=backbone; self.cfg=cfg

    def forward(self,images):
        clip=images[:,:,None].contiguous()  # V-JEPA2.1 trained image branch, T=1
        with torch.inference_mode(),autocast(self.cfg,images.device): tokens=self.backbone(clip)
        side=self.cfg.resolution//16
        if not torch.is_tensor(tokens) or tokens.shape[1:]!=(side*side,self.cfg.vision_dim):
            raise ValueError(f"Unexpected official encoder token layout: {getattr(tokens,'shape',None)}")
        grid=tokens.float().transpose(1,2).reshape(len(images),self.cfg.vision_dim,side,side)
        return F.adaptive_avg_pool2d(grid,(2,2)).flatten(2).transpose(1,2).contiguous()


class AdaptiveWorker:
    """One persistent model/device; retry exactly the same uncommitted input on OOM."""
    def __init__(self,model,device,initial_batch=512,minimum=4):
        self.model=model; self.device=torch.device(device)
        self.levels=BATCH_LEVELS[BATCH_LEVELS.index(initial_batch):BATCH_LEVELS.index(minimum)+1]; self.level=0
        self.oom_retries=0; self.micro_batches=0; self.images=0; self.largest_successful_batch=0

    @property
    def batch_size(self): return self.levels[self.level]

    def encode(self,images):
        with torch.inference_mode():
            value=self.model(images.to(self.device,non_blocking=True)).detach().cpu().float().numpy()
        if not np.isfinite(value).all(): raise FloatingPointError("Nonfinite frozen visual features; no precision downgrade is applied")
        return value

    def clear_oom(self):
        gc.collect()
        if self.device.type=="cuda":
            with torch.cuda.device(self.device): torch.cuda.empty_cache()

    def __call__(self,images):
        output=[]; position=0
        context=torch.cuda.device(self.device) if self.device.type=="cuda" else contextlib.nullcontext()
        with context:
            while position<len(images):
                end=min(position+self.batch_size,len(images)); failed=False
                try: value=self.encode(images[position:end])
                except torch.cuda.OutOfMemoryError:
                    failed=True
                # Leave the exception handler before clearing the allocator so its
                # traceback cannot retain the failed model's activation tensors.
                if failed:
                    self.oom_retries+=1; self.clear_oom()
                    if self.level+1==len(self.levels):
                        raise torch.cuda.OutOfMemoryError(
                            f"{self.device}: extraction failed at the minimum batch of {self.batch_size}; no frames were skipped. Resume this checkpoint with sufficient GPU memory.")
                    old=self.batch_size; self.level+=1
                    print(f"{self.device}: CUDA OOM at batch limit {old}; retrying the same frames with {self.batch_size}",flush=True)
                    continue
                output.append(value); self.micro_batches+=1; self.images+=len(value); position=end
                self.largest_successful_batch=max(self.largest_successful_batch,len(value))
        return np.concatenate(output)

    def diagnostics(self):
        return {"device":str(self.device),"batch_limit":self.batch_size,"oom_retries":self.oom_retries,
                "successful_micro_batches":self.micro_batches,"largest_successful_batch":self.largest_successful_batch,"images":self.images}


class Extractor:
    def __init__(self,cfg,backbone=None):
        self.cfg=cfg; self.device=torch.device(cfg.device)
        if backbone is None:
            from .assets import load_vision
            backbone,self.asset_info=load_vision(cfg,self.device)
        else: self.asset_info={"fixture":True}
        backbone.requires_grad_(False).eval()
        first=self.device.index if self.device.index is not None else 0
        devices=[self.device]
        if self.device.type=="cuda" and cfg.feature_devices=="auto":
            devices+=[torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count()) if i!=first]
        self.dtype_name=str(precision_dtype(cfg,self.device))
        if any(str(precision_dtype(cfg,device))!=self.dtype_name for device in devices):
            raise ValueError("Selected extraction GPUs resolve to different precisions; select one compatible GPU set")
        self.workers=[]
        for i,device in enumerate(devices):
            replica=backbone if i==0 else copy.deepcopy(backbone).to(device)
            model=SpatialEncoder(replica,cfg).to(device).eval()
            self.workers.append(AdaptiveWorker(model,device,cfg.feature_batch_size,cfg.feature_min_batch_size))
        self.model=self.workers[0].model  # the online single-image inference interface
        self.gpu_pool=ThreadPoolExecutor(max_workers=len(self.workers))
        self.decode_pool=ThreadPoolExecutor(max_workers=max(1,cfg.decode_workers))
        self.prefetch_pool=ThreadPoolExecutor(max_workers=1)
        self.calls=0; self.images=0; self.decode_seconds=0.; self.encode_wait_seconds=0.; self.elapsed_seconds=0.
        print(f"Feature extraction: {len(self.workers)} device(s), {self.dtype_name}, initial batch {cfg.feature_batch_size} per device; OOM ladder {BATCH_LEVELS}",flush=True)

    @property
    def target_batch_size(self): return sum(worker.batch_size for worker in self.workers)

    @property
    def batch_size(self): return self.target_batch_size

    def decode(self,paths):
        start=time.perf_counter()
        images=torch.stack(list(self.decode_pool.map(read_frame,paths)))
        if self.device.type=="cuda": images=images.pin_memory()
        return images,time.perf_counter()-start

    def __call__(self,paths,deadline=None):
        if not paths: raise ValueError("Cannot encode an empty frame list")
        started=time.perf_counter(); result=[]; position=0
        capacity=self.target_batch_size; end=min(len(paths),capacity)
        pending=self.prefetch_pool.submit(self.decode,paths[:end]); position=end
        try:
            while pending is not None:
                images,decode_seconds=pending.result(); self.decode_seconds+=decode_seconds
                if position<len(paths):
                    end=min(len(paths),position+self.target_batch_size)
                    pending=self.prefetch_pool.submit(self.decode,paths[position:end]); position=end
                else: pending=None
                capacity=sum(w.batch_size for w in self.workers); allocations=[]; used=0
                for i,worker in enumerate(self.workers):
                    count=len(images)-used if i==len(self.workers)-1 else int(round(len(images)*worker.batch_size/capacity))
                    count=min(count,len(images)-used); allocations.append((worker,images[used:used+count])); used+=count
                start=time.perf_counter()
                jobs=[self.gpu_pool.submit(worker,part) for worker,part in allocations if len(part)]
                values=[]; first_error=None
                for job in jobs:
                    try: values.append(job.result())
                    except Exception as error:
                        if first_error is None: first_error=error
                if first_error is not None: raise first_error
                self.encode_wait_seconds+=time.perf_counter()-start
                result.append(np.concatenate(values))
        finally:
            if pending is not None:
                pending.result()  # drain before episode files can be cleaned up
        values=np.concatenate(result).astype(np.float16)
        self.calls+=1; self.images+=len(values); self.elapsed_seconds+=time.perf_counter()-started
        return values

    def diagnostics(self):
        return {"precision":self.dtype_name,"devices":[w.diagnostics() for w in self.workers],
            "calls":self.calls,"images":self.images,"seconds":self.elapsed_seconds,
            "images_per_second":self.images/max(self.elapsed_seconds,1e-12),
            "decode_worker_seconds":self.decode_seconds,"encode_wait_seconds":self.encode_wait_seconds,
            "timing_note":"Decode and GPU encoding overlap; stage times are not additive. Excludes shard download/read/hash and checkpoint I/O."}

    def close(self):
        self.prefetch_pool.shutdown(wait=True); self.decode_pool.shutdown(wait=True); self.gpu_pool.shutdown(wait=True)
        self.workers.clear(); del self.model
