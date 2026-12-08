"""Fresh pretrained-backbone task training and exact optimizer-boundary continuation."""
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from .batching import AdaptiveBatch
from .checkpoint_compatibility import AMP_RETRY_PREDECESSOR, run_identity_matches
from .data import FlowDataset, training_statistics
from .evaluate import TokenCache, evaluate, predict_batch
from .model import Policy, objective, compact_state, load_compact
from .util import (SessionPause, atomic_json, atomic_torch, precision_dtype,
                   seed_all, source_identity, runtime_identity)


def rng_state():
    nr = np.random.get_state()
    return {"python":random.getstate(),"numpy":[nr[0],nr[1].tolist(),nr[2],nr[3],nr[4]],
        "torch":torch.get_rng_state(),"cuda":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    nr = state["numpy"]; np.random.set_state((nr[0],np.asarray(nr[1],dtype=np.uint32),nr[2],nr[3],nr[4]))
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state["cuda"]: torch.cuda.set_rng_state_all(state["cuda"])


def schedule(step, total, cfg):
    warmup = max(1,int(total*cfg.warmup_fraction))
    if step<warmup: return (step+1)/warmup
    progress = (step-warmup)/max(1,total-warmup)
    return .1+.9*.5*(1+math.cos(math.pi*min(progress,1)))


def validate_checkpoint_identity(saved, current):
    if run_identity_matches(saved, current):
        return
    if saved.get("source") == AMP_RETRY_PREDECESSOR and {**saved,"source":current["source"]} == current:
        return
    raise ValueError("Resume changes data, split, math, code, runtime or training schedule")


def finite_gradients(batcher, group, compute, optimizer, scaler, parameters, clip, step):
    """Replay a full optimizer batch after AMP detects overflow."""
    batch_rng = rng_state()
    for attempt in range(17):
        try:
            averaged = batcher.backward(group,compute,optimizer,scaler,lambda: batch_rng,restore_rng)
        except SessionPause:
            optimizer.zero_grad(set_to_none=True)
            restore_rng(batch_rng)
            raise
        scaler.unscale_(optimizer)
        grads = [parameter.grad for parameter in parameters if parameter.grad is not None]
        norm = torch.nn.utils.get_total_norm(grads)
        if torch.isfinite(norm):
            torch.nn.utils.clip_grads_with_norm_(parameters,clip,norm)
            return averaged
        if not scaler.is_enabled():
            break

        # unscale_ has already recorded inf/NaN detection for this optimizer.
        # Consume that result to back off and reset the growth tracker.
        old_scale = scaler.get_scale()
        scaler.update()
        new_scale = scaler.get_scale()
        optimizer.zero_grad(set_to_none=True)
        restore_rng(batch_rng)
        if not math.isfinite(new_scale) or not 0 < new_scale < old_scale:
            break
        if attempt < 16:
            print(f"AMP overflow at update {step + 1}; loss scale {old_scale:g} -> {new_scale:g}. Retrying the same batch.",flush=True)
    raise FloatingPointError(f"Non-finite gradient norm at update {step + 1}; no optimizer update or data advance was committed")


def train(cfg, manifest, deadline, decoder=None, tokenizer=None, pause_after_steps=None, stop_check=None):
    seed_all(cfg.seed)
    root = Path(cfg.output_root)/"experiments"/cfg.run_name; root.mkdir(parents=True,exist_ok=True)
    data = FlowDataset(cfg,manifest,"train",stop_check=stop_check)
    validation = FlowDataset(cfg,manifest,"val",stop_check=stop_check)
    checkpoint = root/"last.pt"; resumed = checkpoint.exists()
    identity = {"configuration":cfg.training_identity(),"manifest":manifest["fingerprint"],"source":source_identity(),"runtime":runtime_identity(cfg)}
    saved = torch.load(checkpoint,map_location="cpu",weights_only=True) if resumed else None
    if resumed:
        validate_checkpoint_identity(saved["identity"],identity)
        print(f"Resuming {cfg.run_name} from {checkpoint} at optimizer step {saved['steps']}, "
              f"completed epochs {saved['epoch']}, next batch offset {saved['cursor']}.",flush=True)
    stats = saved["statistics"] if resumed else training_statistics(data)
    atomic_json(root/"statistics.json",stats); atomic_json(root/"config.json",asdict(cfg))
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(cfg.qwen_model,revision=cfg.qwen_revision,
            cache_dir=str(Path(cfg.assets_root)/"huggingface"),local_files_only=not cfg.allow_download)
    tokens = TokenCache(tokenizer,cfg)
    # Validate every instruction before investing in training; do not silently truncate words.
    for split_data in (data,validation):
        for r in split_data.episodes.values():
            if stop_check is not None:
                stop_check()
            tokens([r["instruction"]],"cpu")
    model = Policy(cfg,stats,decoder=decoder).to(cfg.device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters,lr=cfg.lr,weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda",enabled=precision_dtype(cfg,cfg.device)==torch.float16)
    epoch = cursor = steps = 0; best = float("inf"); best_epoch = None; history = []
    training_totals = {"rows":0,"loss":0.,"bc":0.,"coarse_bc":0.,"jepa":0.}
    batches = math.ceil(len(data)/cfg.batch_size); updates_per_epoch = math.ceil(batches/cfg.accumulation)
    total_steps = updates_per_epoch*cfg.epochs
    def batch_notice(state):
        atomic_json(root/"training_batching.json",{**state,
            "effective_batch_size":cfg.batch_size*cfg.accumulation,
            "microbatches_per_full_update":math.ceil(cfg.batch_size*cfg.accumulation/state["limit"]),
            "policy":"Replay the entire optimizer update after CUDA OOM; preserve rows, RNG and schedule"})
    batcher=AdaptiveBatch(cfg.batch_size,cfg.device,notify=batch_notice,minimum=cfg.task_min_batch_size)
    if resumed:
        load_compact(model,saved["model"]); optimizer.load_state_dict(saved["optimizer"]); scaler.load_state_dict(saved["scaler"])
        epoch,cursor,steps = saved["epoch"],saved["cursor"],saved["steps"]
        best,best_epoch,history = saved["best"],saved["best_epoch"],saved["history"]
        training_totals = saved["training_totals"]
        restore_rng(saved["rng"])
        if "adaptive_batch" in saved: batcher.load_state_dict(saved["adaptive_batch"])
    batch_notice(batcher.state_dict())
    atomic_json(root/"provenance.json",{**identity,"pretrained_vjepa_revision":cfg.vjepa_revision,
        "pretrained_qwen":[cfg.qwen_model,cfg.qwen_revision],"trainable_parameters":sum(p.numel() for p in parameters),
        "frozen_qwen_parameters":sum(p.numel() for p in model.decoder.parameters() if not p.requires_grad),
        "initialization":"Pinned pretrained backbones, fresh task heads and LoRA at optimizer step zero",
        "resumed_this_session":resumed,"total_optimizer_steps":total_steps,
        "resumed_checkpoint_source":saved["identity"]["source"] if resumed else None,
        "architecture":{"variant":cfg.variant,"uses_forecast":cfg.uses_forecast,
                        "uses_latent_loss":cfg.uses_latent_loss},
        "visual_mode":"Official V-JEPA2.1 image branch T=1; 4 spatial tokens per frame, history fused downstream"})

    def save():
        atomic_torch(checkpoint,{"identity":identity,"statistics":stats,"model":compact_state(model),
            "optimizer":optimizer.state_dict(),"scaler":scaler.state_dict(),"rng":rng_state(),
            "epoch":epoch,"cursor":cursor,"steps":steps,"best":best,"best_epoch":best_epoch,"history":history,
            "training_totals":training_totals,"visual_precision":manifest["extraction_precision"],
            "adaptive_batch":batcher.state_dict()})
        atomic_json(root/"status.json",{"status":"complete" if epoch==cfg.epochs else "paused",
            "completed_epochs":epoch,"next_microbatch":cursor,"optimizer_steps":steps,"global_epochs":cfg.epochs,
            "best_epoch":best_epoch,"best_validation_loss":None if not math.isfinite(best) else best,
            "training_batch_limit":batcher.limit,"effective_batch_size":cfg.batch_size*cfg.accumulation,
            "scope":"One variant and seed; test results are generated only after all epochs complete"})
        atomic_json(root/"history.json",history)
        batch_notice(batcher.state_dict())

    def compute(batch):
        if stop_check is not None:
            stop_check()
        if time.monotonic() > deadline - 60:
            raise SessionPause("Training paused before committing the current optimizer update")
        return objective(model,predict_batch(model,batch,tokens),batch)

    try:
        while epoch<cfg.epochs:
            permutation = np.random.default_rng(cfg.seed+100003*epoch).permutation(len(data)).tolist()
            # Use a private loader generator so creating a resumed iterator cannot consume model/dropout RNG.
            generator = torch.Generator().manual_seed(cfg.seed+epoch)
            loader = DataLoader(Subset(data,permutation[cursor*cfg.batch_size:]),batch_size=cfg.batch_size,
                shuffle=False,num_workers=cfg.train_workers,generator=generator)
            iterator = iter(loader); model.train()
            while cursor<batches:
                if stop_check is not None:
                    stop_check()
                if time.monotonic()>deadline-180:
                    raise SessionPause("Training paused at a committed optimizer boundary")
                remaining_batches = min(cfg.accumulation,batches-cursor)
                group = [next(iterator) for _ in range(remaining_batches)]
                group_rows = sum(len(batch["features"]) for batch in group)
                averaged = finite_gradients(batcher,group,compute,optimizer,scaler,parameters,cfg.gradient_clip,steps)
                factor = schedule(steps,total_steps,cfg)
                for parameter_group in optimizer.param_groups: parameter_group["lr"] = cfg.lr*factor
                scaler.step(optimizer); scaler.update()
                # A nonfinite gradient raises before this point; no silent skipped update advances the schedule.
                cursor += remaining_batches; steps += 1
                training_totals["rows"] += group_rows
                for key in averaged: training_totals[key] += averaged[key]*group_rows
                if steps % 20==0:
                    print(f"{cfg.run_name} epoch={epoch+1}/{cfg.epochs} batch={cursor}/{batches} update={steps}/{total_steps} {averaged}",flush=True)
                if steps % cfg.checkpoint_steps==0: save()
                if pause_after_steps is not None and steps>=pause_after_steps:
                    raise SessionPause("Requested verification pause")
            # Validation can itself span a session boundary; cursor==batches re-enters it without retraining.
            save()
            val = evaluate(model,validation,tokens,cfg,deadline=deadline,stop_check=stop_check)
            score = val["bc_selection_loss"]
            if not math.isfinite(score): raise FloatingPointError("Nonfinite validation score")
            if score<best:
                best,best_epoch = score,epoch+1
                atomic_torch(root/"best.pt",{"identity":identity,"statistics":stats,"model":compact_state(model),
                    "selected_epoch":best_epoch,"validation_loss":best,"visual_precision":manifest["extraction_precision"]})
            history.append({"epoch":epoch+1,"steps":steps,"validation":val,
                "training":{key:value/max(1,training_totals["rows"]) for key,value in training_totals.items() if key!="rows"}})
            training_totals = {"rows":0,"loss":0.,"bc":0.,"coarse_bc":0.,"jepa":0.}
            epoch += 1; cursor = 0; save()
            print(f"Completed epoch {epoch}/{cfg.epochs}; validation BC={score:.6f}; best epoch={best_epoch}",flush=True)
        best_state = torch.load(root/"best.pt",map_location="cpu",weights_only=True)
        load_compact(model,best_state["model"])
        test = FlowDataset(cfg,manifest,"test",stop_check=stop_check)
        result = evaluate(model,test,tokens,cfg,diagnostics=True,output_dir=root/"test",deadline=deadline,stop_check=stop_check)
        atomic_json(root/"test"/"selection.json",{"checkpoint":"best.pt","selected_epoch":best_epoch,
            "selection_split":"val","identity":identity,"selected_checkpoint_source":best_state["identity"]["source"],
            "test_used_for_selection":False})
        plot_history(root,history)
        return model,result
    except SessionPause:
        save()
        raise
    finally:
        del optimizer


def plot_history(root, history):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,3,figsize=(15,4))
    for ax,key,label in zip(axes[:2],("bc_selection_loss","translation_ade_m"),("Validation BC loss","Validation ADE (m)")):
        ax.plot([h["epoch"] for h in history],[h["validation"][key] for h in history],"o-")
        ax.set_xlabel("Completed epoch"); ax.set_ylabel(label); ax.grid(alpha=.3)
    for key in ("bc","jepa"):
        axes[2].plot([h["epoch"] for h in history],[h["training"][key] for h in history],label=key)
    axes[2].set_xlabel("Completed epoch"); axes[2].set_ylabel("Training objective components"); axes[2].legend()
    fig.tight_layout(); fig.savefig(root/"validation_curves.png",dpi=160); plt.close(fig)
