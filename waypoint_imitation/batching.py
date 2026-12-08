"""Retry CUDA activation OOM without dropping rows or advancing an optimizer step."""
import gc
import torch
from .util import move_batch


def slice_batch(batch,start,end):
    return {key:value[start:end] if isinstance(value,(torch.Tensor,list,tuple)) else value
            for key,value in batch.items()}


class AdaptiveBatch:
    def __init__(self,initial,device,notify=None,minimum=1):
        self.initial=int(initial); self.limit=self.initial; self.device=torch.device(device)
        self.retries=0; self.largest_successful_batch=0; self.notify=notify
        self.minimum = int(minimum)
        if not 1 <= self.minimum <= self.initial:
            raise ValueError("Invalid adaptive batch bounds")

    def state_dict(self):
        return {"initial":self.initial,"limit":self.limit,"oom_retries":self.retries,
                "largest_successful_batch":self.largest_successful_batch}

    def load_state_dict(self,state):
        if state["initial"]!=self.initial or not self.minimum<=state["limit"]<=self.initial:
            raise ValueError("Incompatible adaptive batch checkpoint")
        self.limit=state["limit"];self.retries=state["oom_retries"]
        self.largest_successful_batch=state["largest_successful_batch"]

    def reduce(self):
        self.retries+=1
        gc.collect()
        if self.device.type=="cuda":
            with torch.cuda.device(self.device): torch.cuda.empty_cache()
        if self.limit==self.minimum:
            raise torch.cuda.OutOfMemoryError(f"Task computation failed at minimum batch {self.minimum}; no optimizer update was committed")
        previous=self.limit;self.limit=max(self.minimum,self.limit//2)
        print(f"{self.device}: task CUDA OOM at batch limit {previous}; retrying with {self.limit}",flush=True)
        if self.notify: self.notify(self.state_dict())

    def _backward_attempt(self,group,compute,scaler):
        rows=sum(len(batch["features"]) for batch in group)
        averaged={"loss":0.,"bc":0.,"coarse_bc":0.,"jepa":0.}
        for logical_batch in group:
            for start in range(0,len(logical_batch["features"]),self.limit):
                batch=move_batch(slice_batch(logical_batch,start,start+self.limit),self.device)
                loss,logs=compute(batch)
                if not torch.isfinite(loss): raise FloatingPointError("Nonfinite loss; checkpoint was not advanced")
                size=len(batch["features"]);fraction=size/rows
                scaler.scale(loss*fraction).backward()
                for key in averaged: averaged[key]+=logs[key]*fraction
                self.largest_successful_batch=max(self.largest_successful_batch,size)
                del batch,loss,logs
        return averaged

    def backward(self,group,compute,optimizer,scaler,snapshot_rng,restore_rng):
        # Replaying the ENTIRE update removes partial gradients left by failed
        # backward calls. RNG rollback prevents failed attempts consuming dropout.
        rng=snapshot_rng()
        while True:
            optimizer.zero_grad(set_to_none=True);failed=False
            try: averaged=self._backward_attempt(group,compute,scaler)
            except torch.cuda.OutOfMemoryError: failed=True
            if not failed: return averaged
            optimizer.zero_grad(set_to_none=True);restore_rng(rng)
            self.reduce()  # Outside the handler: failed traceback cannot retain activations.

    def inference(self,batch,compute):
        cursor=0
        while cursor<len(batch["features"]):
            end=min(cursor+self.limit,len(batch["features"]));failed=False
            try: result=compute(move_batch(slice_batch(batch,cursor,end),self.device))
            except torch.cuda.OutOfMemoryError: failed=True
            if failed: self.reduce();continue
            self.largest_successful_batch=max(self.largest_successful_batch,end-cursor)
            cursor=end;yield result
