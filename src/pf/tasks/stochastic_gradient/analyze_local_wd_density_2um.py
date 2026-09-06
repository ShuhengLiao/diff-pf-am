"""Offline PNGs and existing independent metrics for the retained WD run."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "0")

import numpy as np

from src.pf.tasks.stochastic_gradient import analyze_bspline_vgg_robustness_2um as old
from src.pf.tasks.stochastic_gradient.analyze_bspline_dists_region_vgg_2um import figure_style, save_figure
from src.pf.tasks.stochastic_gradient.plot_normalized_bspline_roi_design_50step_2um import _morphology_fields
from src.pf.tasks.stochastic_gradient.run_local_wd_density_10step_2um import validate_archive


def matching_dists(cfg, reference):
    """Only compare the historical run when the frozen contracts match."""
    checks = {key: cfg[key] == reference[key] for key in ("controller", "physics", "roi_mode")}
    checks["learning_rate"] = cfg["optimizer"]["learning_rate_q"] == reference["optimizer"]["learning_rate_q"] == 0.1
    for key in ("beta1", "beta2", "epsilon", "projection"):
        checks[f"optimizer_{key}"] = cfg["optimizer"][key] == reference["optimizer"][key]
    for key in ("fixed_bbox", "boundary_beta", "preprocessing", "vertical_flip"):
        checks[f"loss_{key}"] = cfg["loss"][key] == reference["loss"][key]
    for key in ("candidate", "target", "baseline", "normalizers"):
        checks[key] = cfg[key]["sha256"] == reference[key]["sha256"]
    checks["dists"] = reference.get("variant") == "dists"
    return {"matched": all(checks.values()), "checks": checks}


def plot_curves(output, states, best):
    import matplotlib.pyplot as plt

    figure_style()
    x = np.arange(11)
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for key, label, color in (("total_loss", "Total", "#202124"),
                              ("wd_normalized", "WD", "#2166AC"),
                              ("density_normalized", "Density", "#D55E00")):
        ax.plot(x, [float(s[key]) for s in states], marker="o", markersize=3,
                linewidth=1.6, color=color, label=label)
    ax.set(xlabel="Update", ylabel="Normalized loss", xlim=(0, 10), xticks=np.arange(0, 11, 2))
    ax.legend(frameon=False)
    save_figure(fig, [ax], output / "loss.png")

    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    tau = np.linspace(0, 1, 134)
    selected = dict.fromkeys((0, 1, 10, best))
    for u, state in enumerate(states):
        if u not in selected:
            ax.plot(tau, state["power_W"], color="#B0B0B0", alpha=.65, linewidth=.7)
    colors = {0: "#202124", 1: "#2166AC", 10: "#D55E00", best: "#009E73"}
    for u in selected:
        label = f"u{u}" + (" (best)" if u == best else "")
        ax.plot(tau, states[u]["power_W"], color=colors[u], linewidth=1.6, label=label)
    ax.set(xlabel="Normalized scan time", ylabel="Power (W)", xlim=(0, 1), ylim=(0, 700))
    ax.legend(frameon=False, ncol=2)
    save_figure(fig, [ax], output / "power.png")


def plot_morphology(path, output):
    import matplotlib.pyplot as plt

    validate_archive(path)
    states = old.arrays(path)
    figure_style()
    # Five horizontal full-domain panels; no crop, rotation, or phase eligibility.
    fig, axes = plt.subplots(1, 5, figsize=(20, 2.8))
    dz, _, dx = 1000 * states["spacing_mm"]
    nz, _, nx = states["shape_zyx"]
    extent = (0, nx * dx, 0, nz * dz)
    for i, ax in enumerate(axes):
        fields = _morphology_fields(states, i)
        ax.imshow(fields["orientation_rgb"], origin="lower", interpolation="nearest", extent=extent, aspect="equal")
        ax.imshow(fields["boundary_rgba"], origin="lower", interpolation="nearest", extent=extent, aspect="equal")
        ax.set(xlim=extent[:2], ylim=extent[2:], xlabel=r"$x$ (µm)", xticks=(0, 250, 500), yticks=(0, 50, 100))
        ax.set_title(str(states["labels"][i]), fontsize=10, pad=7)
        if i == 0:
            ax.set_ylabel(r"$z$ (µm)")
    save_figure(fig, axes, output / "morphology.png")


def paired_boundaries(output, states, historical, target):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13, 4))
    for row, u in enumerate((1, 10)):
        for ax, image, label in zip(axes[row], (target, states[u]["boundary"], historical[u]["boundary"]),
                                    ("Target", f"WD+density u{u}", f"DISTS u{u}"), strict=True):
            ax.imshow(image, origin="lower", cmap="gray", vmin=0, vmax=1,
                      extent=(8, 506, 0, 100), interpolation="nearest", aspect="equal")
            ax.set(xlabel=r"$x$ (µm)", ylabel=r"$z$ (µm)", xticks=(100, 300, 500), yticks=(0, 50, 100))
            ax.set_title(label, fontsize=10)
    save_figure(fig, axes, output / "dists_paired_boundary.png")


def analyze(args):
    cfg = json.loads((args.output_dir / "reports/run_config.json").read_text())
    summary = json.loads((args.output_dir / "reports/summary.json").read_text())
    if not summary["complete"] or summary["completed_updates"] != 10:
        raise RuntimeError("optimization/archiving has not completed")
    states = [old.arrays(args.output_dir / "numpy" / f"u{u:02d}.npz") for u in range(11)]
    if [int(s["update"]) for s in states] != list(range(11)):
        raise RuntimeError("saved update indices disagree")
    target, target_boundary = old.load_target(argparse.Namespace(target_archive=args.input_dir / "target.npz"), cfg)
    fit_power = old.arrays(args.input_dir / "fit_power.npz")["fit_power_W"]
    rows = [dict(variant="local_wd_density", update=u,
                 **old.independent_metrics(s, s["boundary"], target, target_boundary, cfg, fit_power))
            for u, s in enumerate(states)]
    historical_dir = args.input_dir / "historical_dists"
    reference = json.loads((historical_dir / "run_config.json").read_text())
    match = matching_dists(cfg, reference)
    historical = {}
    if match["matched"]:
        historical = {u: old.arrays(historical_dir / f"u{u:02d}.npz") for u in (0, 1, 10)}
        # Require the actual retained initial controls as well as matching configs.
        match["checks"]["retained_q0"] = np.array_equal(states[0]["q"], historical[0]["q"])
        match["checks"]["retained_power0"] = np.allclose(
            states[0]["power_W"], historical[0]["power_W"], rtol=0, atol=1e-4)
        match["matched"] = all(match["checks"].values())
    if match["matched"]:
        rows += [dict(variant="dists_lr0p1", update=u,
                      **old.independent_metrics(s, s["boundary"], target, target_boundary, cfg, fit_power))
                 for u, s in historical.items()]
    else:
        historical = {}
    reports, figures = args.output_dir / "reports", args.output_dir / "figures"
    figures.mkdir(exist_ok=True)
    old.write_csv(reports / "independent_metrics.csv", rows)
    old.write_csv(reports / "raw_loss.csv", [dict(update=u, wd_raw=float(s["wd_raw"]),
                  density_raw=float(s["density_raw"]), **{f"density_{k}px": float(s[f"density_{k}px"]) for k in (5, 15, 31)})
                  for u, s in enumerate(states)])
    best = int(summary["best_update"])
    chosen = {str(u): dict(total=float(states[u]["total_loss"]),
                         wd_raw=float(states[u]["wd_raw"]), wd_normalized=float(states[u]["wd_normalized"]),
                         density_raw=float(states[u]["density_raw"]), density_normalized=float(states[u]["density_normalized"]),
                         **rows[u]) for u in dict.fromkeys((0, 1, 10, best))}
    old.write_json(reports / "comparison.json", dict(source_commit=cfg["source_commit"],
                   dists_comparison=match, selected_states=chosen, best_update=best,
                   independent_metrics_definition="existing melt IoU, soft melt Dice, boundary MSE",
                   dists_full_eta_u1_u10_available=False))
    plot_curves(figures, states, best)
    plot_morphology(args.output_dir / "numpy/morphology_forward_states.npz", figures)
    if historical:
        paired_boundaries(figures, states, historical, target_boundary)
    print(json.dumps(dict(postprocess_complete=True, reports=str(reports), figures=str(figures))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    analyze(parser.parse_args())


if __name__ == "__main__":
    main()
