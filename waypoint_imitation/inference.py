"""Measured-observation inference and the official UAV-Flow-Eval /predict protocol."""
import argparse
import base64
from collections import deque
import io
import json
from pathlib import Path
import threading
import time
import numpy as np
from PIL import Image
import torch
from .config import Config
from .data import observed_state, rotation, wrap
from .evaluate import TokenCache, predict_batch
from .model import Policy, load_compact
from .util import atomic_json
from .vision import Extractor, image_tensor


def to_world_waypoints(current_pose, chunk):
    """pose/chunk: [x,y,z,yaw], metres/radians; no roll/pitch or motor commands."""
    result = np.asarray(chunk,dtype=np.float64).copy()
    result[:,:3] = result[:,:3] @ rotation(current_pose[3]).T+np.asarray(current_pose[:3])
    result[:,3] = wrap(result[:,3]+current_pose[3])
    return result


def limit_first_action(action, dt=.2, max_speed=5.0, max_yaw_rate=np.pi/2):
    action = np.asarray(action,dtype=np.float64).copy()
    if not np.isfinite(action).all(): raise ValueError("Nonfinite action")
    norm = np.linalg.norm(action[:3]); clipped = norm>max_speed*dt or abs(action[3])>max_yaw_rate*dt
    action[:3] *= min(1,max_speed*dt/max(norm,1e-12))
    action[3] = np.clip(action[3],-max_yaw_rate*dt,max_yaw_rate*dt)
    return action,bool(clipped)


class OnlinePolicy:
    def __init__(self, cfg, model, tokens, extractor):
        self.cfg = cfg; self.model = model.eval(); self.tokens = tokens; self.extractor = extractor
        self.reset()

    def reset(self):
        self.features = deque(maxlen=self.cfg.history); self.raw = deque(maxlen=2); self.instruction = None

    @torch.no_grad()
    def observe(self, image, raw_pose, instruction):
        # raw_pose has the SAME documented seven fields used by training.
        if self.instruction is not None and instruction != self.instruction:
            raise ValueError("Instruction changed within an episode: call /reset before the new task")
        self.instruction = instruction
        if self.raw and raw_pose[6] <= self.raw[-1][6]: raise ValueError("Observation timestamps must increase")
        x = image_tensor(image,self.cfg.resolution)[None].to(self.cfg.device)
        # Match the FP16 persistent-cache quantization used during task training.
        feature = self.extractor.model(x).detach().cpu().half().float()
        self.features.append(feature[0]); self.raw.append(np.asarray(raw_pose,np.float64))
        padded = [self.features[0]]*(self.cfg.history-len(self.features))+list(self.features)
        valid = [False]*(self.cfg.history-len(self.features))+[True]*len(self.features)
        state = observed_state(np.asarray(self.raw),len(self.raw)-1)
        batch = {"features":torch.stack(padded)[None].to(self.cfg.device),
            "history_mask":torch.tensor(valid,device=self.cfg.device)[None],
            "state":torch.tensor(state,device=self.cfg.device)[None],"instruction":[instruction]}
        start = time.perf_counter()
        result = predict_batch(self.model,batch,self.tokens)["action"][0].cpu().numpy()
        if torch.cuda.is_available(): torch.cuda.synchronize()
        return result,{"policy_seconds":time.perf_counter()-start,"history_frames":len(self.features)}


def load_online(cfg, checkpoint):
    from transformers import AutoTokenizer
    saved = torch.load(checkpoint,map_location="cpu",weights_only=True)
    if saved["identity"]["configuration"] != cfg.training_identity():
        raise ValueError("Inference must use the saved experiment config and preprocessing")
    from .util import source_identity
    if saved["identity"]["source"] != source_identity(): raise ValueError("Inference source differs from training")
    model = Policy(cfg,saved["statistics"]).to(cfg.device); load_compact(model,saved["model"])
    tokenizer = AutoTokenizer.from_pretrained(cfg.qwen_model,revision=cfg.qwen_revision,
        cache_dir=str(Path(cfg.assets_root)/"huggingface"),local_files_only=not cfg.allow_download)
    from dataclasses import replace
    recorded = saved.get("visual_precision", "")
    feature_precision = {"torch.float16":"fp16","torch.bfloat16":"bf16","torch.float32":"fp32"}.get(recorded,cfg.precision)
    extractor_cfg = replace(cfg,precision=feature_precision,feature_devices="single")
    return OnlinePolicy(cfg,model,TokenCache(tokenizer,cfg),Extractor(extractor_cfg))


def run_measured_episode(environment, online, task, max_steps=200, output=None):
    """Run a sensor-feedback loop through an explicit environment adapter.

    reset(task) and step(global_xyzyaw_setpoint, nominal_dt) must return a new
    {'image': PIL.Image, 'raw_pose': [x,y,z,roll,yaw,pitch,timestamp], ...}.
    Pose fields/units must match real UAV-Flow. The adapter supplies actual
    measurements, never the requested setpoint as fabricated feedback.
    """
    if max_steps<1 or not getattr(environment,"evaluation_kind",None):
        raise ValueError("Declare environment evaluation_kind and a positive step limit")
    online.reset(); observation=environment.reset(task); records=[]; dt=1/online.cfg.expected_hz
    for step in range(max_steps):
        raw=np.asarray(observation["raw_pose"],np.float64)
        if raw.shape!=(7,) or not np.isfinite(raw).all(): raise ValueError("Invalid measured raw pose")
        started=time.perf_counter()
        chunk,timing=online.observe(observation["image"],raw,task["instruction"])
        first,limited=limit_first_action(chunk[0],dt)
        pose=[*raw[:3],np.deg2rad(raw[4])]; target=to_world_waypoints(pose,first[None])[0]
        records.append({"step":step,"observed_pose":pose,"measured_timestamp":float(raw[6]),
            "local_predicted_chunk":np.asarray(chunk).tolist(),"executed_local_setpoint":first.tolist(),
            "setpoint_was_limited":limited,"server_compute_seconds":time.perf_counter()-started,**timing})
        previous_time=raw[6]
        observation=environment.step(target,dt)
        measured=np.asarray(observation["raw_pose"],np.float64)
        if measured.shape!=(7,) or not np.isfinite(measured).all() or measured[6]<=previous_time:
            raise ValueError("Environment must return a newer actual measured pose after execution")
        if observation.get("done",False): break
    records.append({"step":len(records),"observed_pose":[*measured[:3],np.deg2rad(measured[4])],
        "measured_timestamp":float(measured[6]),"final_observation":True,"executed_local_setpoint":None})
    result={"evaluation_kind":environment.evaluation_kind,"instruction":task["instruction"],
        "position_units":"metres","angle_units":"radians","records":records,
        "semantic_success":observation.get("semantic_success"),"collision":observation.get("collision"),
        "end_reason":"environment_done" if observation.get("done",False) else "step_budget"}
    if output: atomic_json(output,result)
    return result


def create_app(online, position_units_per_metre=100.0, log_root="rollouts"):
    """Official simulator uses cm/degrees; policy training uses metres/radians.

    The official evaluator applies pose setters (kinematic execution). This endpoint
    must never be reported as a physics flight controller or real-robot validation.
    """
    from flask import Flask, jsonify, request
    if position_units_per_metre <= 0: raise ValueError("Invalid simulator unit conversion")
    app = Flask(__name__); lock = threading.Lock(); session = {"index":0,"step":0,"records":[]}
    root = Path(log_root); root.mkdir(parents=True,exist_ok=True)

    def save():
        if session["records"]:
            atomic_json(root/f"episode_{session['index']:05d}.json",{
                "evaluation_kind":"closed_loop_kinematic_pose_execution",
                "position_units":"metres","angle_units":"radians",
                "nominal_control_dt_seconds":1/online.cfg.expected_hz,
                "source_domain":"real UAV-Flow training; simulated observations are out of domain",
                "semantic_success":None,"collision":None,"records":session["records"]})

    @app.post("/reset")
    def reset():
        with lock:
            save(); session["index"] += 1; session["step"] = 0; session["records"] = []; online.reset()
        return jsonify({"status":"success"})

    @app.post("/predict")
    def predict():
        with lock:
            started = time.perf_counter()
            body = request.get_json()
            pose = np.asarray(body["proprio"],np.float64)
            if pose.shape != (4,) or not np.isfinite(pose).all(): return jsonify({"error":"Expected finite x,y,z,yaw(degrees)"}),400
            pose[:3] /= position_units_per_metre
            yaw = np.deg2rad(pose[3]); dt = 1/online.cfg.expected_hz
            # The released kinematic client supplies no sensor timestamps or roll/pitch.
            raw = [*pose[:3],0.,pose[3],0.,session["step"]*dt]
            image = Image.open(io.BytesIO(base64.b64decode(body["image"]))).convert("RGB")
            chunk,timing = online.observe(image,raw,body["instr"])
            first,clipped = limit_first_action(chunk[0],dt)
            world = to_world_waypoints([*pose[:3],yaw],first[None])
            session["records"].append({"step":session["step"],"observed_pose":[*pose[:3],yaw],
                "instruction":body["instr"],"local_predicted_chunk":chunk.tolist(),
                "executed_local_setpoint":first.tolist(),"setpoint_was_limited":clipped,
                "server_compute_seconds":time.perf_counter()-started,
                "latency_scope":"Request decode through setpoint conversion; excludes transport, logging and actuator execution",**timing})
            session["step"] += 1; save()
            returned = world.copy(); returned[:,:3] *= position_units_per_metre
            return jsonify({"status":"success","action":returned.tolist(),"action_ori":first[None].tolist(),
                "action_units":"returned position in simulator units, yaw radians; local action_ori metres/radians"})
    return app


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--config",required=True); parser.add_argument("--checkpoint",required=True)
    parser.add_argument("--port",type=int,default=5007); parser.add_argument("--position-units-per-metre",type=float,default=100.)
    parser.add_argument("--log-root",default="rollouts"); args = parser.parse_args()
    cfg = Config(**json.loads(Path(args.config).read_text())).validate()
    from .pipeline import setup_storage
    setup_storage(cfg)
    online = load_online(cfg,args.checkpoint)
    create_app(online,args.position_units_per_metre,args.log_root).run(host="127.0.0.1",port=args.port,threaded=False)


if __name__ == "__main__": main()
