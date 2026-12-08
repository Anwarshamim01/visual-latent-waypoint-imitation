"""Run the bounded offline UAV-Flow ablation and summarize completed comparisons."""
from dataclasses import replace
import csv
import json
from pathlib import Path
import shutil
import tempfile
import time
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .checkpoint_compatibility import run_identity_matches
from .config import digest
from .data import FlowDataset, local_chunk, observed_state, wrap
from .pipeline import setup_storage
from .train import train
from .util import SessionPause, atomic_copy, atomic_json, ensure_space, runtime_identity, sha256, source_identity


VARIANTS = ("no_jepa", "forecast_only", "aux_only", "full", "context_only", "direct_bc")
LABELS = ("Neither", "Forecast only", "Loss only", "Forecast + loss", "Context-only forecast", "Direct imitation")
METRICS = ("translation_ade_m", "yaw_mae_deg", "first_step_yaw_error_deg")
MAX_SESSION_HOURS = 11.5
EXPORT_RESERVE_SECONDS = 7 * 60


def manifest_for(cfg, smoke):
    source = Path(cfg.cached_data_root)
    manifest = json.loads((source / "manifest.json").read_text())
    progress = json.loads((source / "preparation.json").read_text())
    if (not progress["complete"] or manifest["development_subset"]
            or manifest["cache_identity"] != cfg.cache_identity()
            or progress["cache_identity"] != manifest["cache_identity"]
            or manifest["split_group"] != cfg.split_group
            or manifest["split_seed"] != cfg.split_seed
            or digest({k: v for k, v in manifest.items() if k != "fingerprint"}) != manifest["fingerprint"]):
        raise ValueError("Attach the completed, matching full-data feature snapshot")
    if not smoke:
        return manifest
    # Keep the assignments of the original split and deterministically choose
    # one episode per represented recording day, within each partition.
    episodes = []
    for split, size in (("train", 6), ("val", 2), ("test", 2)):
        by_day = {}
        for row in manifest["episodes"]:
            if row["split"] == split and row["n"] > cfg.horizon:
                by_day.setdefault(row["group"], []).append(row)
        if len(by_day) < size:
            raise ValueError(f"Not enough recording days in {split} for the smoke split")
        for group in sorted(by_day, key=lambda day: digest([cfg.split_seed, day]))[:size]:
            episode = min(by_day[group], key=lambda row: digest([cfg.split_seed, row["id"]]))
            for folder, suffix in (("episodes", ".json"), ("features", ".npy")):
                if not (source / folder / (episode["id"] + suffix)).is_file():
                    raise FileNotFoundError(f"Missing {folder} for {episode['id']} in {source}")
            if sha256(source / "features" / (episode["id"] + ".npy")) != episode["feature_sha256"]:
                raise ValueError(f"Feature digest mismatch for {episode['id']}")
            episodes.append(episode)
    selected = dict(manifest, episodes=episodes, development_subset=True, scope="10-episode smoke test")
    del selected["fingerprint"]
    selected["fingerprint"] = digest(selected)
    return selected


def kinematic_reference(cfg, manifest, stop_check=None):
    """Choose velocity and yaw-rate multipliers on validation episodes."""
    def arrays(split):
        data = FlowDataset(cfg, manifest, split, stop_check=stop_check)
        targets, masks, inputs, motion, episodes = [], [], [], [], []
        for index, (episode, t) in enumerate(data.samples):
            if stop_check is not None and index % 256 == 0:
                stop_check()
            raw = data.episodes[episode]["raw"]
            action, mask = local_chunk(raw, t, cfg.horizon)
            dt = raw[np.minimum(t + np.arange(1, cfg.horizon + 1), len(raw) - 1), 6] - raw[t, 6]
            targets.append(action)
            masks.append(mask)
            state = observed_state(raw, t)
            inputs.append(dt[:, None] * state[None, :4])
            motion.append([np.linalg.norm(state[:3]), abs(state[3])])
            episodes.append(episode)
        _, index, counts = np.unique(episodes, return_inverse=True, return_counts=True)
        masks = np.asarray(masks)
        weight = masks / masks.sum(axis=1, keepdims=True) / counts[index, None] / len(counts)
        return np.asarray(targets), np.asarray(inputs), weight, np.asarray(motion)

    def scores(data, translation, yaw):
        target, inputs, weight, _ = data
        position_error = np.linalg.norm(inputs[:, :, :3] * translation - target[:, :, :3], axis=-1)
        yaw_error = np.rad2deg(np.abs(wrap(inputs[:, :, 3] * yaw - target[:, :, 3])))
        return float((position_error * weight).sum()), float((yaw_error * weight).sum())

    return fit_kinematic(arrays("val"), arrays("test"), scores)


def fit_kinematic(validation, test, scores):
    grid = np.linspace(0, 1.5, 31)
    results = {"fit_split": "val"}
    for metric, name in enumerate(("translation", "yaw")):
        global_gain = float(min(grid, key=lambda gain: scores(validation, gain, gain)[metric]))
        boundaries = np.unique(np.quantile(validation[3][:, metric], [.25, .5, .75]))
        bins = np.searchsorted(boundaries, validation[3][:, metric], side="right")
        gains = []
        for index in range(len(boundaries) + 1):
            keep = bins == index
            subset = tuple(value[keep] for value in validation)
            gain = min(grid, key=lambda g: scores(subset, g, g)[metric]) if keep.any() else global_gain
            gains.append(float(gain))
        assignment = np.searchsorted(boundaries, test[3][:, metric], side="right")
        test_gain = np.array(gains)[assignment]
        args = (test_gain[:, None, None], 1) if metric == 0 else (1, test_gain[:, None])
        results[name] = {"global_gain": global_gain,
                         "global_error": scores(test, global_gain, global_gain)[metric],
                         "boundaries": boundaries.tolist(), "gains": gains,
                         "stratified_error": scores(test, *args)[metric]}
    return results


def report(root, plan, scope, session):
    rows = []
    for variant, seed in plan:
        folder = root / "experiments" / variant / f"seed_{seed}" / "test"
        if not (folder / "selection.json").is_file() or not (folder / "metrics.json").is_file():
            continue
        metrics = json.loads((folder / "metrics.json").read_text())
        selection = json.loads((folder / "selection.json").read_text())
        rows.append({"scope": scope, "variant": variant, "seed": seed,
                     "episodes": metrics["episodes"], "selected_epoch": selection["selected_epoch"],
                     **{key: metrics[key] for key in METRICS}})
    with (root / "ablation.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["scope", "variant", "seed", "episodes", "selected_epoch", *METRICS])
        writer.writeheader()
        writer.writerows(rows)

    blocks, matched_pairs = [], []
    for seed in sorted({seed for _, seed in plan}):
        values = {row["variant"]: row for row in rows if row["seed"] == seed}
        if "full" in values and "no_jepa" in values:
            matched_pairs.append({"seed": seed, **{key: values["full"][key] - values["no_jepa"][key]
                                                  for key in METRICS}})
        if all(variant in values for variant in VARIANTS[:4]):
            blocks.append({"seed": seed, **{
                key: {"forecast_without_loss": values["forecast_only"][key] - values["no_jepa"][key],
                      "forecast_with_loss": values["full"][key] - values["aux_only"][key],
                      "loss_without_forecast": values["aux_only"][key] - values["no_jepa"][key],
                      "loss_with_forecast": values["full"][key] - values["forecast_only"][key],
                      "interaction": values["full"][key] - values["aux_only"][key]
                                     - values["forecast_only"][key] + values["no_jepa"][key]}
                for key in METRICS}})
    atomic_json(root / "factorial_contrasts.json", {"scope": scope, "differences": blocks,
                                                   "full_minus_no_jepa": matched_pairs})
    completed = {(row["variant"], row["seed"]) for row in rows}
    progress = {"scope": scope, "completed_runs": len(completed),
                "remaining": [f"{variant}/seed_{seed}" for variant, seed in plan
                              if (variant, seed) not in completed]}
    atomic_json(root / "ablation_progress.json", progress)
    atomic_json(root / "session_status.json", {**progress, **session})
    print(json.dumps(progress, indent=2), flush=True)
    if rows:
        plot(root, rows, scope)
    report_zip = root / "ablation_reports.zip"
    with ZipFile(report_zip.with_suffix(".tmp"), "w", ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob("*")):
            if (path.is_file() and path.suffix in {".json", ".npz", ".csv", ".pdf", ".png"}
                    and path.relative_to(root).parts[0] != "source"):
                archive.write(path, path.relative_to(root))
    report_zip.with_suffix(".tmp").replace(report_zip)


def plot(root, rows, scope):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5), layout="constrained")
    labels = ("Translation ADE (m)", "Yaw MAE (°)", "First-waypoint yaw error (°)")
    for ax, metric, label in zip(axes, METRICS, labels):
        for seed in sorted({r["seed"] for r in rows}):
            results = {r["variant"]: r[metric] for r in rows if r["seed"] == seed}
            ax.plot(range(len(VARIANTS)), [results.get(v, np.nan) for v in VARIANTS],
                    "o-", linewidth=1, label=f"Seed {seed}")
        ax.set_ylabel(label)
        ax.set_xticks(range(len(VARIANTS)), LABELS, rotation=40, ha="right")
        ax.grid(axis="y", alpha=.25)
    axes[0].legend(frameon=False)
    fig.suptitle(scope)
    fig.savefig(root / "ablation.pdf")
    plt.close(fig)


def restore_session(root, previous, protocol):
    if previous is None or previous.resolve() == root.resolve():
        return
    if not run_identity_matches(json.loads((previous / "closeout_protocol.json").read_text()), protocol):
        raise ValueError("Previous Kaggle output does not match the current split, code or training protocol")
    # Stage completed run directories as a unit. An interrupted copy must
    # never mix an old best/last pairing into a newer local run.
    runs = [p for p in sorted((previous / "experiments").glob("*/seed_*"))
            if p.is_dir() and (p / "status.json").is_file()
            and not (root / p.relative_to(previous)).exists()]
    ensure_space(root, sum(p.stat().st_size for run in runs for p in run.rglob("*") if p.is_file()))
    for source in runs:
        destination = root / source.relative_to(previous)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".restore_", dir=destination.parent) as temporary:
            staged = Path(temporary) / destination.name
            shutil.copytree(source, staged, ignore=shutil.ignore_patterns("*.tmp", "*.copying"))
            staged.replace(destination)
    fitted = previous / "kinematic_reference.json"
    if fitted.exists() and not (root / fitted.name).exists():
        atomic_copy(fitted, root / fitted.name)
    print(f"Restored {len(runs)} run directories from {previous}", flush=True)


def run(cfg, smoke=True, seed=None, variants=VARIANTS, *, started=None, previous=None, stop_check=None):
    if not cfg.cached_data_root:
        raise ValueError("A completed UAV-Flow feature snapshot is required")
    if not variants or len(set(variants)) != len(variants) or any(v not in VARIANTS for v in variants):
        raise ValueError("Choose distinct variants from the offline ablation suite")
    cfg.validate()
    started = time.monotonic() if started is None else started
    end = started + min(cfg.session_hours, MAX_SESSION_HOURS) * 3600
    deadline = end - EXPORT_RESERVE_SECONDS
    setup_storage(cfg)
    root = Path(cfg.output_root)
    (root / "experiments").mkdir(exist_ok=True)
    manifest = manifest_for(cfg, smoke)
    plan = [(variant, 42 if seed is None else seed) for variant in variants]
    if not smoke and seed is None:
        plan.extend((variant, repeat) for repeat in (43, 44) for variant in ("full", "no_jepa")
                    if variant in variants)
    scope = "10-episode smoke test" if smoke else "Full held-out UAV-Flow evaluation"
    protocol_file = root / "closeout_protocol.json"
    protocol = {"scope": scope, "manifest": manifest["fingerprint"],
                "training": replace(cfg, variant="full", seed=42).training_identity(),
                "source": source_identity(), "runtime": runtime_identity(cfg)}
    if protocol_file.exists() and not run_identity_matches(json.loads(protocol_file.read_text()), protocol):
        raise ValueError("Different closeout protocol in the output directory")
    atomic_json(protocol_file, protocol)
    atomic_json(root / "manifest.json", manifest)
    restore_session(root, previous, protocol)
    # Include completed runs from earlier seeds in this protocol's output.
    existing_runs = {(p.parent.parent.name, int(p.parent.name.removeprefix("seed_")))
                     for p in (root / "experiments").glob("*/seed_*/status.json")}
    report_plan = sorted(existing_runs | set(plan), key=lambda pair: (pair[1], VARIANTS.index(pair[0])))
    reason = None
    status = "complete"
    try:
        if stop_check is not None:
            stop_check()
        if not (root / "kinematic_reference.json").exists() and time.monotonic() < deadline - 120:
            atomic_json(root / "kinematic_reference.json", kinematic_reference(cfg, manifest, stop_check))
        for variant, model_seed in plan:
            if stop_check is not None:
                stop_check()
            selected = root / "experiments" / variant / f"seed_{model_seed}" / "test"
            if (selected / "selection.json").exists() and (selected / "metrics.json").exists():
                continue
            if time.monotonic() >= deadline - (120 if smoke else 15 * 60):
                raise SessionPause("Session budget reached before starting the next variant")
            train(replace(cfg, variant=variant, seed=model_seed), manifest, deadline, stop_check=stop_check)
    except SessionPause as pause:
        status = "paused"
        reason = str(pause)
        print(reason, flush=True)
    except Exception as error:
        status = "failed"
        reason = repr(error)
        raise
    finally:
        report(root, report_plan, scope, {
            "status": status,
            "reason": reason,
            "elapsed_seconds": round(time.monotonic() - started, 1),
            "session_cap_hours": min(cfg.session_hours, MAX_SESSION_HOURS),
            "resume": "Attach this saved notebook output and the original UAV-Flow feature snapshot."
        })
