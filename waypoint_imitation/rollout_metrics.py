"""Metrics for actual observed rollout paths; no expert-image replay as a simulator."""
import argparse
import json
from pathlib import Path
import numpy as np
from .data import wrap
from .util import atomic_json


def ndtw_position(observed_xyz, reference_xyz, distance_threshold_m=1.):
    observed = np.asarray(observed_xyz,np.float64); reference = np.asarray(reference_xyz,np.float64)
    if not len(observed) or not len(reference) or distance_threshold_m<=0: raise ValueError("Invalid nDTW inputs")
    if observed.ndim!=2 or reference.ndim!=2 or observed.shape[1]!=3 or reference.shape[1]!=3 or not np.isfinite(observed).all() or not np.isfinite(reference).all():
        raise ValueError("nDTW requires finite Nx3 positions in the same metre-valued frame")
    previous = np.full(len(reference)+1,np.inf); previous[0] = 0
    for point in observed:
        current = np.full_like(previous,np.inf)
        for j,target in enumerate(reference,1):
            current[j] = np.linalg.norm(point-target)+min(previous[j],previous[j-1],current[j-1])
        previous = current
    return float(np.exp(-previous[-1]/(len(reference)*distance_threshold_m)))


def score_rollout(rollout, reference, semantic_success=None, collision=None):
    observed = np.array([r["observed_pose"] for r in rollout["records"]])
    reference = np.asarray(reference,np.float64)
    if observed.ndim!=2 or observed.shape[1]!=4 or reference.ndim!=2 or reference.shape[1]!=4:
        raise ValueError("Rollout and reference require measured [x,y,z,yaw] in metres/radians")
    actions=[r for r in rollout["records"] if r.get("executed_local_setpoint") is not None]
    if not actions: raise ValueError("Rollout has no executed actions")
    return {"evaluation_kind":rollout["evaluation_kind"],"steps":len(actions),
        "position_ndtw_threshold_1m":ndtw_position(observed[:,:3],reference[:,:3]),
        "endpoint_distance_m":float(np.linalg.norm(observed[-1,:3]-reference[-1,:3])),
        "endpoint_yaw_error_deg":float(np.rad2deg(abs(wrap(observed[-1,3]-reference[-1,3])))),
        "semantic_success":rollout.get("semantic_success") if semantic_success is None else semantic_success,
        "collision":rollout.get("collision") if collision is None else collision,
        "limited_setpoint_fraction":float(np.mean([r["setpoint_was_limited"] for r in actions])),
        "mean_server_compute_seconds":float(np.mean([r["server_compute_seconds"] for r in actions])),
        "metric_note":"Position-only nDTW is not numerically equivalent to the paper's mixed position/orientation implementation. Endpoint proximity is not semantic success."}


def main():
    p = argparse.ArgumentParser(); p.add_argument("--rollout",required=True); p.add_argument("--reference",required=True)
    p.add_argument("--output",required=True); args = p.parse_args()
    rollout = json.loads(Path(args.rollout).read_text()); reference = json.loads(Path(args.reference).read_text())
    atomic_json(args.output,score_rollout(rollout,reference))


if __name__ == "__main__": main()
