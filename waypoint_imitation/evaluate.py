"""Episode-weighted offline metrics; these are not closed-loop task-success results."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from .batching import AdaptiveBatch
from .data import wrap
from .model import action_loss, frozen_latent
from .util import atomic_json


class TokenCache:
    def __init__(self, tokenizer, cfg):
        self.tokenizer = tokenizer; self.cfg = cfg; self.cache = {}
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        if self.pad_id is None: raise ValueError("Tokenizer has no pad/eos token")

    def __call__(self, instructions, device):
        from .model import instruction_text
        sequences = []
        for instruction in instructions:
            key = instruction if self.cfg.variant != "no_language" else ""
            if key not in self.cache:
                ids = self.tokenizer(instruction_text(key), add_special_tokens=True)["input_ids"]
                if len(ids)>self.cfg.max_text_tokens:
                    raise ValueError(f"Instruction needs {len(ids)} tokens; increase max_text_tokens before a fresh run")
                self.cache[key] = ids
            sequences.append(self.cache[key])
        length = max(map(len,sequences)); ids = torch.full((len(sequences),length),self.pad_id,dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, sequence in enumerate(sequences):
            ids[i,:len(sequence)] = torch.tensor(sequence); mask[i,:len(sequence)] = 1
        return ids.to(device), mask.to(device)


def predict_batch(model, batch, tokens, instructions=None):
    ids, mask = tokens(instructions if instructions is not None else batch["instruction"],batch["features"].device)
    return model(batch["features"],batch["history_mask"],batch["state"],ids,mask)


def metrics_per_example(target, prediction, mask, scale):
    distance = np.linalg.norm(prediction[:,:,:3]-target[:,:,:3],axis=-1)
    angle = np.abs(wrap(prediction[:,:,3]-target[:,:,3]))
    count = mask.sum(-1).clip(min=1)
    n = len(mask); last = mask.sum(-1).astype(int)-1
    with torch.no_grad():
        score = action_loss(torch.tensor(prediction),torch.tensor(target),torch.tensor(mask),torch.tensor(scale)).numpy()
    return {"translation_ade_m":(distance*mask).sum(-1)/count,
        "yaw_mae_deg":np.rad2deg((angle*mask).sum(-1)/count),
        "first_step_translation_error_m":distance[:,0],
        "first_step_yaw_error_deg":np.rad2deg(angle[:,0]),
        "last_valid_translation_error_m":distance[np.arange(n),last],
        "bc_selection_loss":score}


def episode_summary(per_example, episodes, bootstrap=0, seed=42):
    groups = sorted(set(episodes)); indices = {g: np.flatnonzero(episodes==g) for g in groups}
    means = {key:np.array([np.asarray(value)[indices[g]].mean() for g in groups]) for key,value in per_example.items()}
    summary = {key:float(value.mean()) for key,value in means.items()}
    if bootstrap and len(groups)>1:
        rng = np.random.default_rng(seed); draws = rng.integers(0,len(groups),(bootstrap,len(groups)))
        summary["episode_bootstrap_95ci"] = {key:np.quantile(value[draws].mean(1),[.025,.975]).tolist()
            for key,value in means.items()}
    summary["episodes"] = len(groups); summary["windows"] = len(episodes)
    return summary, groups, means


def cluster_intervals(episode_ids, episode_metrics, data, draws, seed):
    groups = sorted({data.episodes[e]["group"] for e in episode_ids})
    if len(groups)<3:
        return {"status":"insufficient independent recording groups for a reliable interval","groups":len(groups)}
    indices = [np.array([i for i,e in enumerate(episode_ids) if data.episodes[e]["group"]==g]) for g in groups]
    rng = np.random.default_rng(seed); sampled = rng.integers(0,len(groups),(draws,len(groups)))
    counts = np.array([len(i) for i in indices]); result = {}
    for key,value in episode_metrics.items():
        sums = np.array([value[i].sum() for i in indices])
        bootstrap = sums[sampled].sum(1)/counts[sampled].sum(1)
        result[key] = np.quantile(bootstrap,[.025,.975]).tolist()
    return {"status":"exploratory cluster bootstrap","groups":len(groups),"draws":draws,"intervals":result}


@torch.no_grad()
def evaluate(model, data, tokens, cfg, diagnostics=False, output_dir=None, deadline=None, stop_check=None):
    was_training = model.training; model.eval(); device = torch.device(cfg.device)
    loader = DataLoader(data,batch_size=cfg.batch_size,shuffle=False,num_workers=cfg.train_workers)
    arrays = defaultdict(list); world = defaultdict(list); latent_moments = {}
    # Derangement by canonical instruction, not by sample position within a homogeneous episode batch.
    instructions = sorted({(r["instruction_unified"],r["instruction"]) for r in data.episodes.values()})
    wrong = {}
    for canonical,instruction in instructions:
        candidates = [(c,s) for c,s in instructions if c != canonical]
        if candidates: wrong[(canonical,instruction)] = candidates[0][1]
    batcher=AdaptiveBatch(cfg.batch_size,device,minimum=cfg.task_min_batch_size)
    batcher.limit=min(cfg.batch_size,getattr(model,"evaluation_batch_limit",cfg.batch_size))
    def collect(batch):
        if stop_check is not None:
            stop_check()
        if deadline is not None and time.monotonic()>deadline-60:
            from .util import SessionPause
            raise SessionPause("Evaluation paused; restart from the committed checkpoint")
        arrays=defaultdict(list);world=defaultdict(list);latent_moments={}
        out = predict_batch(model,batch,tokens)
        for key in ("action","action_mask","state","world_mask","horizon_dt"):
            arrays[key].append(batch[key].cpu().numpy())
        arrays["prediction"].append(out["action"].cpu().numpy())
        arrays["episode"].extend(batch["episode"]); arrays["canonical"].extend(batch["canonical"])
        arrays["t"].append(batch["t"].cpu().numpy())
        if diagnostics:
            wrong_text = [wrong.get((c,s),s) for c,s in zip(batch["canonical"],batch["instruction"])]
            wrong_valid = np.array([(c,s) in wrong for c,s in zip(batch["canonical"],batch["instruction"])])
            arrays["wrong_instruction_available"].append(wrong_valid)
            arrays["wrong_instruction_prediction"].append(predict_batch(model,batch,tokens,wrong_text)["action"].cpu().numpy())
            masked = dict(batch); masked["features"] = torch.zeros_like(batch["features"])
            arrays["masked_vision_prediction"].append(predict_batch(model,masked,tokens)["action"].cpu().numpy())
            target = frozen_latent(batch["future"]); current = frozen_latent(batch["features"][:,-1])
            full = batch["world_mask"]>0
            if full.any() and (cfg.uses_forecast or cfg.uses_latent_loss):
                oracle_action = model.predict_future(out["context"],batch["action"],out["current"])
                mean_action = torch.cat([model.action_mean,model.mean_yaw[:,None]],-1)[None].expand(len(target),-1,-1)
                mean_action_future = model.predict_future(out["context"],mean_action,out["current"])
                policy_action = out["imagined"] if cfg.uses_forecast else model.predict_future(
                    out["context"],out["coarse"],out["current"])
                for key,value in (("expert_action_latent_mse",oracle_action),("policy_action_latent_mse",policy_action),
                                  ("mean_action_latent_mse",mean_action_future),("persistence_latent_mse",current)):
                    world[key].append((value[full]-target[full]).square().mean((1,2)).cpu().numpy())
                world["episode"].extend(np.asarray(batch["episode"])[full.cpu().numpy()].tolist())
                world["target_std_across_features"].append(target[full].std((1,2)).cpu().numpy())
                world["predicted_std_across_features"].append(oracle_action[full].std((1,2)).cpu().numpy())
                for name,value in (("target",target[full]),("prediction",oracle_action[full])):
                    z = value.double().cpu().numpy().reshape(int(full.sum()),-1)
                    old = latent_moments.setdefault(name,[0,np.zeros(z.shape[1]),np.zeros(z.shape[1])])
                    old[0] += len(z); old[1] += z.sum(0); old[2] += (z*z).sum(0)
        return arrays,world,latent_moments
    started = time.monotonic()
    try:
        for batch in loader:
            if stop_check is not None:
                stop_check()
            if deadline is not None and time.monotonic()>deadline-60:
                from .util import SessionPause
                raise SessionPause("Evaluation paused; restart evaluation from its committed best checkpoint")
            for piece_arrays,piece_world,piece_moments in batcher.inference(batch,collect):
                for key,value in piece_arrays.items(): arrays[key].extend(value)
                for key,value in piece_world.items(): world[key].extend(value)
                for key,value in piece_moments.items():
                    old=latent_moments.setdefault(key,[0,np.zeros_like(value[1]),np.zeros_like(value[2])])
                    old[0]+=value[0];old[1]+=value[1];old[2]+=value[2]
        packed = {key:(np.asarray(value) if key in ("episode","canonical") else np.concatenate(value)) for key,value in arrays.items()}
        metrics = metrics_per_example(packed["action"],packed["prediction"],packed["action_mask"],model.action_scale.cpu().numpy())
        result, episode_ids, episode_metrics = episode_summary(metrics,packed["episode"])
        result["scope"] = "Offline expert-observation waypoint prediction; no task-success or flight-stability claim"
        result["weighting"] = "Equal episode weight; windows averaged within each episode"
        result["evaluation_seconds"] = time.monotonic()-started
        result["batching"] = batcher.state_dict()
        if diagnostics:
            result["recording_group_bootstrap_95ci"] = cluster_intervals(episode_ids,episode_metrics,data,cfg.bootstrap_samples,cfg.seed)
            n, h, _ = packed["action"].shape
            stationary = np.zeros((n,h,4),np.float32)
            times = packed["horizon_dt"]
            velocity = stationary.copy(); velocity[:,:,:3] = packed["state"][:,None,:3]*times[:,:,None]
            velocity[:,:,3] = wrap(packed["state"][:,3,None]*times)
            mean = np.broadcast_to(np.c_[model.action_mean.cpu().numpy(),model.mean_yaw.cpu().numpy()],(n,h,4)).copy()
            result["baselines"] = {}
            for name,pred in (("stationary",stationary),("constant_velocity",velocity),("training_mean",mean),
                              ("wrong_instruction",packed["wrong_instruction_prediction"]),("masked_vision",packed["masked_vision_prediction"])):
                keep = packed["wrong_instruction_available"] if name=="wrong_instruction" else np.ones(n,bool)
                if not keep.any(): result["baselines"][name] = {"status":"unavailable: no different canonical instruction"}; continue
                m = metrics_per_example(packed["action"][keep],pred[keep],packed["action_mask"][keep],model.action_scale.cpu().numpy())
                result["baselines"][name] = episode_summary(m,packed["episode"][keep])[0]
            result["instruction_diagnostic_caveat"] = "Wrong-instruction error/sensitivity is not counterfactual instruction-following accuracy; it can be out of distribution. Run matched retraining and closed-loop tasks."
            if world:
                we = np.asarray(world.pop("episode")); w = {k:np.concatenate(v) for k,v in world.items()}
                result["jepa"] = episode_summary(w,we)[0]
                for name,(count,total,square) in latent_moments.items():
                    std = np.sqrt(np.maximum(square/count-(total/count)**2,0))
                    result["jepa"][name+"_mean_std_across_observations"] = float(std.mean())
                result["jepa"]["variance_ratio_prediction_to_target"] = result["jepa"]["prediction_mean_std_across_observations"]/max(result["jepa"]["target_mean_std_across_observations"],1e-12)
                p = result["jepa"]["persistence_latent_mse"]
                result["jepa"]["expert_action_relative_improvement_over_persistence"] = 1-result["jepa"]["expert_action_latent_mse"]/max(p,1e-12)
                result["jepa"]["caveat"] = "Expert-action conditioning is an offline dynamics diagnostic, not deployable policy performance."
            result["closed_loop"] = {"status":"not_run","success_rate":None,"collision_rate":None}
            result["full_horizon_windows"] = int(packed["world_mask"].sum())
        if output_dir:
            root = Path(output_dir); root.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(root/"predictions.npz",**packed)
            atomic_json(root/"metrics.json",result)
            with (root/"per_episode.csv").open("w",newline="") as f:
                writer = csv.writer(f); writer.writerow(["episode",*episode_metrics])
                writer.writerows([eid,*[episode_metrics[key][i] for key in episode_metrics]] for i,eid in enumerate(episode_ids))
            plot_predictions(root,packed)
        return result
    finally:
        model.evaluation_batch_limit=batcher.limit
        model.train(was_training)


def plot_predictions(root, packed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ids = sorted(set(packed["episode"]))[:6]
    fig, axes = plt.subplots(2,3,figsize=(13,8),squeeze=False)
    for ax,eid in zip(axes.flat,ids):
        index = np.flatnonzero(packed["episode"]==eid)[0]; valid = packed["action_mask"][index]>0
        gt = np.vstack([np.zeros(3),packed["action"][index,valid,:3]])
        pred = np.vstack([np.zeros(3),packed["prediction"][index,valid,:3]])
        ax.plot(gt[:,0],gt[:,1],"o-",label="Expert waypoints")
        ax.plot(pred[:,0],pred[:,1],"x--",label="Predicted waypoints")
        ax.set_title(eid,fontsize=8); ax.set_xlabel("Local x (m)"); ax.set_ylabel("Local y (m)")
        ax.axis("equal"); ax.legend(fontsize=7)
    fig.suptitle("Offline waypoint chunks at expert observations; not closed-loop rollouts")
    fig.tight_layout(); fig.savefig(root/"offline_waypoints.png",dpi=160); plt.close(fig)
