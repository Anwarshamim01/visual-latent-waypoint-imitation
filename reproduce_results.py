#!/usr/bin/env python3
"""Regenerate the UAV-Flow ablation figures and LaTeX tables from report ZIPs."""

import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


VARIANTS = ("no_jepa", "forecast_only", "aux_only", "full", "context_only", "direct_bc")
NAMES = dict(zip(VARIANTS, ("Current-feature control", "Forecast only", "Auxiliary only", "Full model",
                           "Context forecast", "Direct imitation")))
SEEDS = (42, 43, 44)
REPLICATES = dict(zip(SEEDS, ("A", "B", "C")))
KEYS = ("translation_ade_m", "yaw_mae_deg", "first_step_translation_error_m",
        "first_step_yaw_error_deg")
TITLES = ("Translation ADE (m)", "Yaw MAE (°)", "First-waypoint translation (m)",
          "First-waypoint yaw (°)")
COLORS = {"full": "#1f579e", "no_jepa": "#a64624", "forecast_only": "#6a5194",
          "aux_only": "#257363", "context_only": "#986422", "direct_bc": "#4b5c78",
          "kinematic": "#576175", "tuned": "#28745a"}
DASHES = {"full": "-", "no_jepa": "--", "kinematic": ":", "tuned": "-."}
MARKERS = {"full": "o", "no_jepa": "s", "kinematic": "^", "tuned": "D"}
SPLIT = "14f14aafc4290e4b6eec607c5046100594e1d7b816494f9eb2842cc1a4201491"
DRAWS = 10000


def load(paths):
    expected = {(variant, 42) for variant in VARIANTS}
    expected |= {(variant, seed) for seed in SEEDS[1:] for variant in ("full", "no_jepa")}
    runs = {}
    protocol = None
    for path in sorted(set(paths)):
        with ZipFile(path) as archive:
            read = lambda name: json.loads(archive.read(name))
            current = read("closeout_protocol.json")
            if current["manifest"] != SPLIT or (protocol is not None and current != protocol):
                raise ValueError(f"Incompatible report protocol in {path}")
            protocol = current
            manifest = read("manifest.json")
            reference = read("kinematic_reference.json")
            names = set(archive.namelist())
            for variant, seed in sorted(expected):
                root = f"experiments/{variant}/seed_{seed}"
                test = f"{root}/test"
                required = [f"{test}/{name}" for name in
                            ("metrics.json", "selection.json", "predictions.npz")]
                if not all(name in names for name in required):
                    continue
                metrics, selection, status, history = (
                    read(f"{test}/metrics.json"), read(f"{test}/selection.json"),
                    read(f"{root}/status.json"), read(f"{root}/history.json"),
                )
                checks = (
                    status["completed_epochs"] == len(history) == 20,
                    status["optimizer_steps"] == history[-1]["steps"] == 8040,
                    status["effective_batch_size"] == 512,
                    metrics["episodes"] == 3448 and metrics["windows"] == 43784,
                    selection["checkpoint"] == "best.pt" and selection["selection_split"] == "val",
                    selection["test_used_for_selection"] is False,
                    selection["selected_epoch"] == min(
                        history, key=lambda epoch: epoch["validation"]["bc_selection_loss"]
                    )["epoch"],
                    np.isfinite([metrics[key] for key in KEYS]).all(),
                )
                if not all(checks):
                    raise ValueError(f"Unexpected result or selection in {path} for {root}")
                crc = tuple(archive.getinfo(name).CRC for name in required)
                if (variant, seed) in runs:
                    if runs[(variant, seed)]["crc"] != crc:
                        raise ValueError(f"Conflicting duplicate for {root} in {path}")
                    continue
                with np.load(io.BytesIO(archive.read(required[-1])), allow_pickle=False) as data:
                    packed = dict(data)
                runs[(variant, seed)] = dict(metrics=metrics, history=history, packed=packed,
                                             selected=selection["selected_epoch"], crc=crc)
    if set(runs) != expected:
        raise ValueError(f"Missing runs: {sorted(expected - set(runs))}")
    data = runs[("full", 42)]["packed"]
    pairing = ("episode", "t", "action", "action_mask", "world_mask",
               "horizon_dt", "state", "canonical")
    for key, run in runs.items():
        if any(not np.array_equal(run["packed"][field], data[field]) for field in pairing):
            raise ValueError(f"Mismatched held-out windows for {key}")
    return runs, data, manifest, reference


def masked_mean(values, valid, axis):
    count = np.broadcast_to(valid, values.shape).sum(axis=axis)
    return np.divide(np.where(valid, values, 0).sum(axis=axis), count,
                     out=np.full(count.shape, np.nan), where=count > 0)


def yaw_error(prediction, target):
    delta = prediction[..., 3].astype(float) - target[..., 3]
    return np.rad2deg(np.abs((delta + np.pi) % (2 * np.pi) - np.pi))


def errors(prediction, target):
    distance = np.linalg.norm(prediction[..., :3].astype(float) - target[..., :3], axis=-1)
    return np.stack((distance, yaw_error(prediction, target)), axis=-1)


class TestPartition:
    def __init__(self, data, manifest):
        episode, self.index = np.unique(data["episode"], return_inverse=True)
        lookup = {row["id"]: row["group"] for row in manifest["episodes"] if row["split"] == "test"}
        self.days, self.day_index = np.unique([lookup[e] for e in episode], return_inverse=True)
        self.n = len(episode)
        if len(self.days) != 6 or self.n != 3448:
            raise ValueError("Unexpected number of recording days or episodes")
        self.resamples = np.random.default_rng(42).integers(0, len(self.days), (DRAWS, len(self.days)))

    def by_episode(self, values):
        values = np.asarray(values, dtype=float)
        flat = values.reshape(len(values), -1)
        summed = np.zeros((self.n, flat.shape[1]))
        counts = np.zeros(summed.shape, dtype=int)
        valid = np.isfinite(flat)
        np.add.at(summed, self.index, np.where(valid, flat, 0))
        np.add.at(counts, self.index, valid)
        means = np.divide(summed, counts, out=np.full(summed.shape, np.nan), where=counts > 0)
        return means.reshape((self.n, *values.shape[1:]))

    def interval(self, values):
        values = np.array(values)
        total = np.array([np.nansum(values[self.day_index == d], axis=0) for d in range(len(self.days))])
        count = np.array([np.isfinite(values[self.day_index == d]).sum(axis=0) for d in range(len(self.days))])
        draws = total[self.resamples].sum(axis=1) / count[self.resamples].sum(axis=1)
        return np.quantile(draws, (0.025, 0.975), axis=0)


def save(fig, target, name):
    fig.savefig(target / f"{name}.pdf", bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)


def series(ax, x, y, variant, label=None, **kwargs):
    ax.plot(x, y, DASHES.get(variant, "-"), marker=MARKERS.get(variant, "o"),
            color=COLORS[variant], label=label or NAMES.get(variant, variant), **kwargs)


def paired_plot(deltas, partition, target):
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.25), layout="constrained")
    labels = ("Pair A", "Pair B", "Pair C", "Mean")
    for ax, i in zip(axes, (0, 1, 3)):
        for y, matrix in enumerate([*deltas, deltas.mean(axis=0)]):
            points = matrix[:, i]
            mean, (lo, hi) = points.mean(), partition.interval(points)
            color = COLORS["full"] if y == 3 else "#4b5c78"
            ax.plot([lo, hi], [y, y], color=color, lw=1.5)
            ax.plot(mean, y, "D" if y == 3 else "o", color=color, ms=4)
        ax.axvline(0, color="#81909c", ls=":", lw=1)
        ax.set_yticks(range(4), labels if i == 0 else [])
        ax.invert_yaxis()
        ax.set_xlabel(TITLES[i])
        ax.grid(axis="x", alpha=.25)
    save(fig, target, "paired_seeds")


def factorial_plot(by_run, target):
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.5), layout="constrained")
    for ax, i in zip(axes, (0, 1, 3)):
        for variants, color, label in [
            (("no_jepa", "forecast_only"), COLORS["no_jepa"], "Imitation only"),
            (("aux_only", "full"), COLORS["full"], "Latent supervision"),
        ]:
            y = [by_run[(v, 42)][:, i].mean() for v in variants]
            ax.plot([0, 1], y, "o-", color=color, label=label)
        ax.set_xticks([0, 1], ["Current", "Forecast"])
        ax.set_ylabel(TITLES[i])
        ax.grid(axis="y", alpha=.25)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center",
               ncol=2, frameon=False)
    save(fig, target, "factorial")


def horizon_plot(step_errors, target):
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.2), layout="constrained")
    steps = np.arange(1, 6)
    for i, unit in enumerate(("Translation (m)", "Yaw (°)")):
        ax = axes[0, i]
        for variant in ("full", "no_jepa", "kinematic", "tuned"):
            series(ax, steps, np.nanmean(step_errors[variant][..., i], axis=0), variant,
                   label={"kinematic": "Constant rates", "tuned": "Validation-tuned"}.get(variant))
        ax.set_ylabel(unit)
        ax = axes[1, i]
        for seed in SEEDS:
            delta = step_errors[("full", seed)][..., i] - step_errors[("no_jepa", seed)][..., i]
            ax.plot(steps, np.nanmean(delta, axis=0), "o-", alpha=.62, ms=3, label=REPLICATES[seed])
        ax.axhline(0, color="#81909c", ls=":")
        ax.set_xlabel("Waypoint index")
        ax.set_ylabel("Full model − control")
    for ax in axes.flat:
        ax.set_xticks(steps)
        ax.grid(axis="y", alpha=.25)
    axes[0, 1].legend(frameon=False, fontsize=7)
    axes[1, 0].legend(frameon=False, fontsize=7, ncol=3, title="Training pair")
    save(fig, target, "waypoint_horizons")


def latent_plot(runs, target):
    active = [(v, 42) for v in ("aux_only", "context_only", "forecast_only")]
    active += [("full", seed) for seed in SEEDS]
    names = [f"{NAMES[v]} ({REPLICATES[s]})" for v, s in active]
    latent = [runs[key]["metrics"]["jepa"] for key in active]
    fig, (ax, inset) = plt.subplots(1, 2, figsize=(7.1, 2.8), layout="constrained",
                                   gridspec_kw={"width_ratios": [1.32, 1]})
    for i, condition in enumerate(("expert", "policy", "mean")):
        field = f"{condition}_action_latent_mse"
        marker, color = [("o", "#1f579e"), ("s", "#a64624"), ("^", "#257363")][i]
        values = [item[field] / item["persistence_latent_mse"] for item in latent]
        ax.plot(values, np.arange(len(names)) + (i - 1) * .17, marker, color=color, ms=4,
                label=("Demonstrated waypoints", "Coarse waypoints", "Training-mean waypoints")[i])
        inset.plot([(x[field] - x["expert_action_latent_mse"]) * 1e6 for x in latent],
                   np.arange(len(names)) + (i - 1) * .17, marker, color=color, ms=4)
    for axis, ref in ((ax, 1), (inset, 0)):
        axis.axvline(ref, color="#81909c", ls=":")
        axis.set_ylim(len(names) - .55, -.55)
        axis.set_yticks(range(len(names)), names if axis is ax else [])
        axis.grid(axis="x", alpha=.25)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10], ["1", "2", "5", "10"])
    ax.set_xlabel("Latent MSE / persistence MSE")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    inset.set_xlabel("MSE difference (×10⁻⁶)")
    save(fig, target, "latent_forecasts")


def diagnostics_plots(by_run, all_errors, data, partition, runs, target):
    variants = ("full", "no_jepa", "kinematic")
    values = dict(full=by_run[("full", 42)], no_jepa=by_run[("no_jepa", 42)], kinematic=by_run["kinematic"])
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.65), layout="constrained")
    for i, ax in enumerate(axes):
        for v in variants:
            sorted_error = np.sort(values[v][:, i])
            ax.step(sorted_error, 100 * np.arange(len(sorted_error), 0, -1) / len(sorted_error),
                    where="pre", ls=DASHES[v], color=COLORS[v], label=NAMES.get(v, "Constant rates"))
        ax.set_yscale("log")
        ax.set_ylabel("Episodes at or above error (%)")
        ax.set_xlabel(TITLES[i])
        ax.grid(axis="y", alpha=.25)
    axes[1].legend(frameon=False)
    save(fig, target, "ablation_error_tails")

    mask = data["action_mask"].astype(bool)
    observed = [np.linalg.norm(data["state"][:, :3], axis=-1), np.rad2deg(abs(data["state"][:, 3]))]
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.25), layout="constrained")
    motion = []
    for i, values in enumerate(observed):
        eligible = np.flatnonzero(data["t"] > 0)
        order = np.argsort(values[eligible], kind="stable")
        groups = np.array_split(eligible[order], 4)
        summaries = {v: [] for v in variants}
        for group in groups:
            present = np.isin(np.arange(len(mask)), group)
            for v in variants:
                window = masked_mean(all_errors[v][:, :, i], mask, axis=1)
                summaries[v].append(partition.by_episode(np.where(present, window, np.nan)))
        x = np.arange(4)
        for v in variants:
            series(axes[0, i], x, [np.nanmean(ep) for ep in summaries[v]], v,
                   label=NAMES.get(v, "Constant rates"))
            if v != "kinematic":
                delta = np.stack(summaries[v], axis=1) - np.stack(summaries["kinematic"], axis=1)
                points = np.nanmean(delta, axis=0)
                lo, hi = partition.interval(delta)
                axes[1, i].errorbar(x, points, yerr=(points - lo, hi - points), color=COLORS[v],
                                   ls=DASHES[v], marker=MARKERS[v], capsize=3)
        cuts = [values[g[0]] for g in groups[1:]]
        axes[0, i].set_ylabel(TITLES[i])
        axes[0, i].set_xticks(x, [])
        axes[1, i].axhline(0, color="#81909c", ls=":")
        axes[1, i].set_ylabel("Difference vs. reference")
        axes[1, i].set_xticks(x, [f"Q{j+1}" for j in x])
        measure = ("Observed speed (m/s)", "Observed |yaw rate| (°/s)")[i]
        axes[1, i].set_xlabel(measure + "\nCut points " + ", ".join(f"{c:.2f}" for c in cuts))
        motion.append({v: [float(np.nanmean(ep)) for ep in summaries[v]] for v in variants})
    for ax in axes.flat:
        ax.grid(axis="y", alpha=.25)
    axes[0, 0].legend(frameon=False, fontsize=7)
    save(fig, target, "ablation_motion_regimes")

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.5), layout="constrained", sharey=True)
    for ax, seed in zip(axes, SEEDS):
        for v in ("full", "no_jepa"):
            run = runs[(v, seed)]
            history = run["history"]
            y = [record["validation"]["bc_selection_loss"] for record in history]
            series(ax, np.arange(1, 21), y, v, ms=2)
            ax.plot(run["selected"], y[run["selected"]-1], marker="o", mfc="white", mec=COLORS[v], ms=5)
        ax.set_title(f"Pair {REPLICATES[seed]}")
        ax.set_xlabel("Training epoch")
        ax.grid(axis="y", alpha=.25)
    axes[0].set_ylabel("Validation imitation loss")
    axes[-1].legend(frameon=False, fontsize=7)
    save(fig, target, "ablation_validation")

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.55), layout="constrained")
    full = mask.all(axis=1)
    ade = np.mean(all_errors["full"][:, :, 0], axis=1)
    ep_ade = partition.by_episode(np.where(full, ade, np.nan))
    ordered = np.flatnonzero(np.isfinite(ep_ade))
    ordered = ordered[np.argsort(ep_ade[ordered])]
    for ax, percentile in zip(axes, (.1, .5, .9)):
        episode = ordered[int(percentile * (len(ordered) - 1))]
        rows = np.flatnonzero((partition.index == episode) & full)
        window = rows[np.argsort(ade[rows])[len(rows)//2]]
        for v, pred in (("Expert", data["action"]), ("full", data["prediction"]),
                        ("no_jepa", runs[("no_jepa", 42)]["packed"]["prediction"])):
            xy = np.vstack((np.zeros((1, 2)), pred[window, :, :2]))
            if v == "Expert":
                ax.plot(*xy.T, "o:", color="#232a33", label=v, ms=3)
            else:
                series(ax, *xy.T, v, ms=3)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(f"Episode percentile {100*percentile:.0f}")
        ax.set_xlabel("Local x (m)")
        ax.grid(alpha=.22)
    axes[0].set_ylabel("Local y (m)")
    axes[-1].legend(frameon=False, fontsize=7)
    save(fig, target, "ablation_trajectories")
    return motion


def result_tables(runs, by_run, deltas, partition, target):
    summary = {k: v.mean(axis=0) for k, v in by_run.items()}
    row_end = r" \\"
    f = lambda values: " & ".join(f"{v:.4f}" for v in values)
    def row(label, values):
        return f"{label} & {f(values)}" + row_end
    def spread(variant):
        values = np.array([summary[(variant, seed)] for seed in SEEDS])
        mean, sd = values.mean(axis=0), values.std(axis=0, ddof=1)
        cells = " & ".join(f"${m:.4f} \\pm {s:.4f}$" for m, s in zip(mean, sd))
        return f"{NAMES[variant]} & {cells}" + row_end, mean
    a, full = spread("full")
    n, no_jepa = spread("no_jepa")
    base = [row(label, summary[key]) for label, key in [
        ("Stationary", "stationary"), ("Training mean", "training_mean"),
        ("Constant rates (nominal time)", "nominal"), ("Constant rates (logged time)", "kinematic"),
        ("Tuned rates (logged time)", "tuned"),
    ]]
    base.extend([r"\midrule", n, a])
    block = [row(NAMES[v], summary[(v, 42)]) for v in VARIANTS]
    block.insert(4, r"\midrule")
    detailed = [row(f"{seed} & {NAMES[v]} & {runs[(v, seed)]['selected']}", summary[(v, seed)])
                for seed in SEEDS for v in ("full", "no_jepa")]
    z, fcast, aux, both = [by_run[(v, 42)] for v in VARIANTS[:4]]
    effects = {
        "Forecast, without latent loss": fcast-z,
        "Forecast, with latent loss": both-aux,
        "Latent loss, current features": aux-z,
        "Latent loss, forecast features": both-fcast,
        "Interaction (difference of differences)": both-aux-fcast+z,
    }
    fmt = lambda x, digits: f"{x:+.{digits}f}"
    contrasts = []
    for name, effect in effects.items():
        cells = []
        bounds = partition.interval(effect)
        for i in (0, 1):
            values = [fmt(x, 4) for x in [effect[:, i].mean(), *bounds[:, i]]]
            cells.append(rf"${values[0]}\;[{values[1]},\,{values[2]}]$")
        contrasts.append(name + " & " + " & ".join(cells) + row_end)
    latent = []
    for v, s in [("aux_only", 42), ("context_only", 42), ("forecast_only", 42),
                 *(("full", seed) for seed in SEEDS)]:
        metric = runs[(v, s)]["metrics"]["jepa"]
        values = [metric[f"{c}_action_latent_mse"] for c in ("expert", "policy", "mean")]
        cells = " & ".join(f"{x:.6f}" for x in values)
        gain = 100 * (1-values[0]/metric["persistence_latent_mse"])
        latent.append(f"{NAMES[v]} & {s} & {cells} & {gain:+.2f}" + row_end)
    input_rows = [row("Original input", [*full[:2], *no_jepa[:2]])]
    for label, key in [("Different instruction", "wrong_instruction"), ("Zero visual features", "masked_vision")]:
        values = [np.mean([runs[(variant, seed)]["metrics"]["baselines"][key][metric]
                           for seed in SEEDS]) for variant in ("full", "no_jepa") for metric in KEYS[:2]]
        input_rows.append(row(label, values))
    d = deltas.mean(axis=0)
    d_lo, d_hi = partition.interval(d)
    d_vs_k = np.mean([by_run[("full", seed)] for seed in SEEDS], axis=0) - by_run["kinematic"]
    k_lo, k_hi = partition.interval(d_vs_k)
    names = {
        "PrimaryResults": base, "FactorialResults": block, "SeedResults": detailed,
        "FactorialContrasts": contrasts, "LatentResults": latent, "InputResults": input_rows,
        "FullADE": f"{full[0]:.4f}", "ControlADE": f"{no_jepa[0]:.4f}",
        "FullTranslationGain": f"{100 * (1-full[0]/summary['kinematic'][0]):.1f}",
        "DeltaYaw": fmt(d[:, 1].mean(), 3),
        "TransInterval": f"[{d_lo[0]:+.4f},{d_hi[0]:+.4f}]",
        "YawInterval": f"[{d_lo[1]:+.3f},{d_hi[1]:+.3f}]",
        "TransKinematicInterval": f"[{k_lo[0]:+.4f},{k_hi[0]:+.4f}]",
    }
    with target.open("w", encoding="utf-8") as handle:
        handle.write("% Generated by reproduce_results.py from the verified report ZIPs.\n")
        for name, body in names.items():
            body = "\n".join(body) if isinstance(body, list) else body
            handle.write(f"\\newcommand{{\\{name}}}{{{body}}}\n")
    return summary, effects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+", help="Report ZIP files or directories to scan")
    parser.add_argument("--paper", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    paths = [file for path in args.reports for file in
             (path.rglob("ablation_reports.zip") if path.is_dir() else [path])]
    runs, data, manifest, reference = load(paths)
    if reference["fit_split"] != "val":
        raise ValueError("Reference must be fit on validation")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "xtick.labelsize": 7.5,
                         "ytick.labelsize": 7.5})
    target = args.paper / "figures"
    target.mkdir(parents=True, exist_ok=True)
    partition = TestPartition(data, manifest)
    mask = data["action_mask"].astype(bool)
    target_xyzyaw = data["action"]
    kinematic = data["state"][:, None, :4] * data["horizon_dt"][:, :, None]
    nominal_times = 0.2 * np.arange(1, target_xyzyaw.shape[1] + 1)
    nominal = data["state"][:, None, :4] * nominal_times[None, :, None]
    tuned = kinematic.copy()
    for name, motion, channel in [
        ("translation", np.linalg.norm(data["state"][:, :3], axis=-1), slice(0, 3)),
        ("yaw", abs(data["state"][:, 3]), slice(3, 4)),
    ]:
        gains = reference[name]["gains"]
        group = np.searchsorted(reference[name]["boundaries"], motion, side="right")
        tuned[..., channel] *= np.array(gains)[group, None, None]
    predictions = {key: run["packed"]["prediction"] for key, run in runs.items()}
    predictions.update(kinematic=kinematic, tuned=tuned, nominal=nominal,
                       stationary=np.zeros_like(kinematic))
    stats = runs[("full", 42)]["metrics"]
    by_run, step, per_waypoint = {}, {}, {}
    for key, prediction in predictions.items():
        value = errors(prediction, target_xyzyaw)
        per_waypoint[key] = value
        step[key] = partition.by_episode(np.where(mask[..., None], value, np.nan))
        by_run[key] = partition.by_episode(np.column_stack(
            (masked_mean(value, mask[..., None], axis=1), value[:, 0])))
        if key in runs:
            np.testing.assert_allclose(by_run[key].mean(axis=0), [runs[key]["metrics"][k] for k in KEYS],
                                       rtol=0, atol=1e-6)
    by_run["training_mean"] = np.tile([stats["baselines"]["training_mean"][k] for k in KEYS],
                                      (partition.n, 1))
    np.testing.assert_allclose(by_run["kinematic"].mean(axis=0),
                               [stats["baselines"]["constant_velocity"][k] for k in KEYS], atol=1e-6)
    np.testing.assert_allclose(by_run["tuned"][:, :2].mean(axis=0),
                               [reference[k]["stratified_error"] for k in ("translation", "yaw")], atol=1e-6)
    deltas = np.array([by_run[("full", s)] - by_run[("no_jepa", s)] for s in SEEDS])
    paired_plot(deltas, partition, target)
    factorial_plot(by_run, target)
    latent_plot(runs, target)
    for variant in ("full", "no_jepa"):
        step[variant] = np.mean([step[(variant, s)] for s in SEEDS], axis=0)
    horizon_plot(step, target)
    regimes = diagnostics_plots(by_run, dict(full=per_waypoint[("full", 42)],
                                no_jepa=per_waypoint[("no_jepa", 42)],
                                kinematic=per_waypoint["kinematic"]), data, partition, runs, target)
    summary, effects = result_tables(runs, by_run, deltas, partition, args.paper / "ablation_results.tex")
    print("Paired differences per seed (ADE, yaw, first translation, first yaw)")
    print(deltas.mean(axis=1))
    print("Effects", {k: v.mean(axis=0).tolist() for k,v in effects.items()})
    print("Regimes", regimes)
    print("Input perturbations for both policies averaged across three seeds")
    for v in ("full", "no_jepa"):
        for b in ("wrong_instruction", "masked_vision"):
            print(v, b, np.mean([[runs[(v,s)]["metrics"]["baselines"][b][k] for k in KEYS[:2]]
                                 for s in SEEDS], axis=0))
    print("First-waypoint counts", mask.sum(axis=0).tolist())
    print("Kinematics (nominal timestamps)", summary["nominal"])
    print("Tuned kinematics", summary["tuned"])
    print("Seed-42 tails", {v: np.quantile(by_run[k][:, :2], (.9, .99), axis=0).tolist()
                           for v,k in [("full", ("full",42)), ("no_jepa", ("no_jepa",42)), ("kinematic", "kinematic")]})
    print("Episode counts by day", np.bincount(partition.day_index).tolist())


if __name__ == "__main__":
    main()
