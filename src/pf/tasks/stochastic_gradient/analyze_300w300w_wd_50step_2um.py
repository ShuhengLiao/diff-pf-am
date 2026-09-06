"""Read retained WD states, compare Fit-200, and render without PF evaluation."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "0")

import numpy as np
from src.pf.tasks.stochastic_gradient import run_300w300w_wd_50step_2um as run
from src.pf.tasks.stochastic_gradient.analyze_bspline_dists_region_vgg_2um import figure_style, save_figure


def update_diagnostics(path, states, beta1):
    """Use recorded moments, or replay A's gradients without evaluating PF."""
    import jax.numpy as jnp
    import optax

    optimizer = optax.adam(run.LEARNING_RATE, b1=beta1, b2=.999, eps=1e-8)
    optimizer_state = optimizer.init(jnp.asarray(states[0]["q"]))
    rows = []
    replay_errors = dict(raw_update=0., next_q=0., mu=0., nu=0.)
    for u in range(run.N_UPDATES):
        saved = run.wd.read(path / "numpy" / f"update_{u:02d}.npz")
        for key, actual, expected in (("q", saved["q"], states[u]["q"]),
                                      ("next_q", saved["next_q"], states[u + 1]["q"])):
            np.testing.assert_array_equal(actual, expected, err_msg=f"u{u} {key} disagrees with state")
        raw, optimizer_state = optimizer.update(jnp.asarray(saved["gradient_q"]), optimizer_state,
                                                jnp.asarray(saved["q"]))
        next_q = np.asarray(jnp.clip(jnp.asarray(saved["q"]) + raw, 0, 1))
        for key, actual, expected in (("raw_update", np.asarray(raw), saved["adam_updates_q"]),
                                      ("next_q", next_q, saved["next_q"])):
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-7, err_msg=f"u{u} replay {key}")
            replay_errors[key] = max(replay_errors[key], float(np.max(np.abs(actual - expected))))
        if "adam_mu" in saved:
            moment = SimpleNamespace(mu=saved["adam_mu"], nu=saved["adam_nu"], count=saved["adam_count"])
            for key, actual, expected in (("mu", optimizer_state[0].mu, moment.mu),
                                          ("nu", optimizer_state[0].nu, moment.nu)):
                np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-7)
                replay_errors[key] = max(replay_errors[key], float(np.max(np.abs(np.asarray(actual) - expected))))
        else:
            moment = optimizer_state[0]
        if int(moment.count) != u + 1:
            raise RuntimeError(f"STOP: Adam count differs at update {u}")
        _, row = run.momentum_diagnostics(saved["gradient_q"], saved["adam_updates_q"],
                                      saved["q"], saved["next_q"], moment)
        projection = run.normalized.projection_diagnostics(saved["q"], saved["q"] + saved["adam_updates_q"])
        row.update(run.normalized._update_record(u, saved["gradient_q"], projection))
        row["predicted_delta_loss"] = float(saved["gradient_q"].astype(np.float64) @ saved["delta_q"].astype(np.float64))
        row["actual_delta_loss"] = float(states[u + 1]["total_loss"] - states[u]["total_loss"])
        row["beta1"] = beta1
        rows.append(row)
    checkpoint = run.wd.read(path / "checkpoints/latest.npz")
    if int(checkpoint["update"]) != run.N_UPDATES or int(checkpoint["adam_count"]) != run.N_UPDATES:
        raise RuntimeError("STOP: expected final u50 Adam checkpoint")
    np.testing.assert_array_equal(checkpoint["q"], states[run.N_UPDATES]["q"])
    for key, actual in (("mu", optimizer_state[0].mu), ("nu", optimizer_state[0].nu)):
        expected = checkpoint[f"adam_{key}"]
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-7)
        replay_errors[key] = max(replay_errors[key], float(np.max(np.abs(np.asarray(actual) - expected))))
    return rows, replay_errors


def read_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def style():
    import matplotlib as mpl
    from matplotlib.font_manager import findfont, FontProperties
    figure_style()
    family = FontProperties(fname=findfont(FontProperties(family=["Arial", "Helvetica", "DejaVu Sans"]))).get_name()
    mpl.rcParams.update({"font.family": family, "mathtext.rm": family, "mathtext.it": family + ":italic",
                        "mathtext.bf": family + ":bold", "mathtext.fontset": "custom", "mathtext.fallback": "stix"})


def reference_scores(input_dir, scales):
    rows = read_rows(input_dir / "forward/reports/scores.csv")
    fit = next(x for x in rows if x["state"] == "fit_200")
    mapping = {"total_loss": "total", "wd_raw": "raw_WD", "wd_normalized": "normalized_WD",
               "density_raw": "raw_density", "density_normalized": "normalized_density",
               "target_melt_iou": "melt_IoU", "geometry_dice_loss": "Dice", "boundary_mse": "boundary_MSE",
               "P_front_mean": "front_mean_power_W", "P_back_mean": "back_mean_power_W"}
    result = {**{k: float(fit[v]) for k, v in mapping.items()}, "target_fit_rms_W": 0.}
    result["wd_normalized"] = result["wd_raw"] / scales["wd0"]
    result["density_normalized"] = result["density_raw"] / scales["density0"]
    result["total_loss"] = result["wd_normalized"] + result["density_normalized"]
    return result


def morphology_panels(paths, labels, destination):
    import matplotlib.pyplot as plt
    style()
    fig, axes = plt.subplots(len(paths), 1, figsize=(8., 2.05 * len(paths)), squeeze=False)
    for ax, path, label in zip(axes[:, 0], paths, labels, strict=True):
        state = run.wd.read(path)
        if state["eta"].dtype != np.float32 or tuple(state["shape_zyx"]) != run.reference.SHAPE:
            raise RuntimeError("STOP: invalid retained morphology")
        fields = run.reference.morphology_fields(state)
        for key in ("orientation_rgb", "boundary_rgba"):
            ax.imshow(fields[key], origin="lower", interpolation="nearest", extent=(0, 520, 0, 100), aspect="equal")
        ax.set(xlim=(0, 520), ylim=(0, 100), xticks=(0, 250, 500), yticks=(0, 50, 100),
               xlabel=r"$x$ (µm)", ylabel=r"$z$ (µm)")
        ax.set_title(label, loc="left", fontsize=10, pad=5)
        del state, fields
    save_figure(fig, axes[:, 0], destination)


def render_snapshot(run_dir, input_dir, update):
    """Optional hourly view of an already-archived milestone; no live forward."""
    source = run_dir / f"numpy/morphology/u{update:02d}.npz"
    destination = run_dir / f"figures/morphology_u{update:02d}.png"
    if not destination.exists():
        destination.parent.mkdir(exist_ok=True)
        morphology_panels([input_dir / "forward/numpy/target.npz", source, input_dir / "forward/numpy/fit_200.npz"],
                          ["Target", f"u{update}", "Fit-200"], destination)
    return destination


def plot_run(path, states, updates, status, fit, control, limits):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch
    style()
    out = path / "figures"
    out.mkdir(exist_ok=True)
    colors = ("#2166AC", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#202124")

    def lines(name, fields, label, rows=states, ylim=None, log=False):
        fig, ax = plt.subplots(figsize=(6., 3.8))
        for (field, legend), color in zip(fields, colors):
            ax.plot(range(len(rows)), [float(x[field]) for x in rows], color=color, lw=1.5, label=legend)
        ax.set(xlabel="From update" if rows is updates else "Update", ylabel=label, xlim=(0, 50), xticks=range(0, 51, 10))
        if log:
            ax.set_yscale("log")
        if ylim is not None:
            ax.set_ylim(*ylim)
        if len(fields) > 1:
            ax.legend(frameon=False, ncol=2 if len(fields) > 3 else 1)
        save_figure(fig, [ax], out / name)

    lines("loss.png", (("total_loss", "Total"), ("wd_normalized", "WD"), ("density_normalized", "Density")),
          "Normalized loss", ylim=(0, limits["loss"]))
    lines("front_back_power.png", (("P_front_mean", "Front"), ("P_back_mean", "Back"),
                                  ("P_front_minus_back", "Front - back")), "Power (W)", ylim=(-700, 700))
    lines("back_controls.png", tuple((f"q_{i:02d}", f"q{i}") for i in range(7, 13)), r"$q$", ylim=(0, 1))
    lines("gradient_norm.png", (("q_gradient_l2", "Gradient"),), "Gradient norm", rows=updates,
          log=True, ylim=limits["gradient"])
    lines("clip_counts.png", (("clipped_low_count", "Clipped below 0"), ("post_at_zero_count", "At 0")),
          "Control count", rows=updates, ylim=(0, 12))
    lines("momentum_lag.png", (("back_momentum_lag_count", "Adam requests decrease"),
                              ("back_actual_down_against_gradient_count", "Actual decrease")),
          "Back control count", rows=updates, ylim=(0, 6))
    for field, label in (("target_melt_iou", "Melt IoU"), ("geometry_dice_loss", "Melt Dice loss"),
                         ("boundary_mse", "Boundary MSE"), ("target_fit_rms_W", "Power RMS to Fit-200 (W)")):
        fig, ax = plt.subplots(figsize=(6., 3.8))
        ax.plot(range(51), [float(s[field]) for s in states], color=colors[0], lw=1.5, label="Trajectory")
        ax.axhline(fit[field], color="#202124", linestyle="--", lw=1.2, label="Fit-200")
        ax.set(xlabel="Update", ylabel=label, xlim=(0, 50), xticks=range(0, 51, 10),
               ylim=(0, 700 if field == "target_fit_rms_W" else 1))
        ax.legend(frameon=False)
        save_figure(fig, [ax], out / (field + ".png"))

    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    selected = list(dict.fromkeys((*run.MILESTONES, int(status["best_update"]))))
    palette = plt.get_cmap("viridis")
    tau = np.linspace(0, 1, 134)
    for i, u in enumerate(selected):
        ax.plot(tau, [float(states[u][f"P_bin_{j:03d}_W"]) for j in range(1, 135)],
                color=palette(i / max(1, len(selected) - 1)), lw=1.5,
                label=f"u{u}" + (" (Best)" if u == int(status["best_update"]) else ""))
    ax.plot(tau, control["fitted_power_W"], "--", color="#202124", lw=1.8, label="Fit-200")
    ax.set(xlabel="Normalized scan time", ylabel="Power (W)", xlim=(0, 1), ylim=(0, 700))
    ax.legend(frameon=False, ncol=3, fontsize=8)
    save_figure(fig, [ax], out / "power.png")

    fig, axes = plt.subplots(1, 4, figsize=(13.5, 4), sharey=True)
    cmap = ListedColormap(("#2166AC", "#FFFFFF", "#D55E00"))
    norm = BoundaryNorm((-1.5, -.5, .5, 1.5), cmap.N)
    for ax, prefix, title in zip(axes, ("gradient_sign", "momentum_sign", "adam_update_sign", "actual_update_sign"),
                                ("Gradient", "Moment", "Adam step", "Actual step"), strict=True):
        values = [[float(r[f"{prefix}_{i:02d}"]) for r in updates] for i in range(1, 13)]
        ax.imshow(values, cmap=cmap, norm=norm, aspect="auto", origin="lower", extent=(-.5, 49.5, .5, 12.5), interpolation="nearest")
        ax.set(xlabel="From update", xticks=(0, 10, 20, 30, 40), yticks=range(1, 13))
        ax.set_title(title)
    axes[0].set_ylabel("Control point")
    axes[-1].legend(handles=[Patch(facecolor="#2166AC", label="Negative"), Patch(facecolor="white", edgecolor="#202124", label="Zero"),
                             Patch(facecolor="#D55E00", label="Positive")], loc="upper left", bbox_to_anchor=(1.03, 1), frameon=False)
    save_figure(fig, axes, out / "direction_signs.png")


def analyze_run(path, input_dir, limits):
    cfg = json.loads((path / "reports/run_config.json").read_text())
    status = json.loads((path / "reports/summary.json").read_text())
    states, updates = read_rows(path / "reports/states.csv"), read_rows(path / "reports/updates.csv")
    if not status["complete"] or [int(s["update"]) for s in states] != list(range(51)) or [int(u["from_update"]) for u in updates] != list(range(50)):
        raise RuntimeError("STOP: requires 51 ordered states and 50 updates")
    small = [run.wd.read(path / f"numpy/u{u:02d}.npz") for u in range(51)]
    momentum, replay_errors = update_diagnostics(path, small, cfg["optimizer"]["beta1"])
    base = run.base
    base._atomic_csv(path / "reports/momentum.csv", momentum, tuple(momentum[0]))
    fit = reference_scores(input_dir, cfg["normalization"])
    comparison = []
    for label, u in (("best", int(status["best_update"])), ("u50", 50)):
        for key, ref in fit.items():
            value, initial = float(states[u][key]), float(states[0][key])
            comparison.append(dict(state=label, update=u, metric=key, value=value, fit_200=ref, delta_to_fit=value-ref,
                                   initial=initial, fraction_of_initial_fit_gap_closed=(value-initial)/(ref-initial) if ref != initial else None))
    base._atomic_csv(path / "reports/fit_comparison.csv", comparison, tuple(comparison[0]))
    loss = np.asarray([float(s["total_loss"]) for s in states])
    summary = dict(beta1=cfg["optimizer"]["beta1"], complete=True, best_update=int(status["best_update"]),
                   best_loss=float(loss.min()), final_loss=float(loss[-1]), final_front_W=float(states[-1]["P_front_mean"]),
                   final_back_W=float(states[-1]["P_back_mean"]), min_back_W=min(float(s["P_back_mean"]) for s in states),
                   max_zero_controls=max(int(s["post_at_zero_count"]) for s in states),
                   final_zero_controls=int(states[-1]["post_at_zero_count"]),
                   positive_loss_variation=float(np.maximum(np.diff(loss), 0).sum()),
                   back_raw_lag_component_updates=sum(int(r["back_momentum_lag_count"]) for r in updates),
                   optimizer_replay_passed=True, replay_max_absolute_errors=replay_errors,
                   fit_reference=fit, source_commit=cfg["source_commit"],
                   scientific_decision="requires joint independent-metric and morphology review")
    base._atomic_json(path / "reports/analysis_summary.json", summary)
    control = run.wd.read(input_dir / "forward/controls/power_fit.npz")
    plot_run(path, states, updates, status, fit, control, limits)
    paths = [input_dir / "forward/numpy/target.npz", path / "numpy/morphology/u00.npz",
             *[path / f"numpy/morphology/u{u:02d}.npz" for u in (10, 20, 30, 40, 50)],
             path / "numpy/morphology/best.npz", input_dir / "forward/numpy/fit_200.npz"]
    labels = ["Target", "Initial", "u10", "u20", "u30", "u40", "u50", f"Best u{status['best_update']}", "Fit-200"]
    morphology_panels(paths, labels, path / "figures/morphology.png")
    print(json.dumps(summary), flush=True)
    return summary


def compare_runs(paths, output):
    import matplotlib.pyplot as plt
    style()
    rows = [read_rows(p / "reports/states.csv") for p in paths]
    betas = [json.loads((p / "reports/run_config.json").read_text())["optimizer"]["beta1"] for p in paths]
    all_states = [dict(beta1=beta, **{k:v for k,v in r.items() if k != "beta1"}) for beta, rr in zip(betas, rows) for r in rr]
    run.base._atomic_csv(output / "reports/states_comparison.csv", all_states, tuple(all_states[0]))
    groups = [("loss_comparison.png", ("total_loss", "wd_normalized", "density_normalized"), ("Total", "Normalized WD", "Normalized density")),
              ("front_back_comparison.png", ("P_front_mean", "P_back_mean"), ("Front power (W)", "Back power (W)")),
              ("independent_metrics_comparison.png", ("target_melt_iou", "geometry_dice_loss", "boundary_mse"), ("Melt IoU", "Melt Dice loss", "Boundary MSE"))]
    for name, keys, labels in groups:
        fig, axes = plt.subplots(1, len(keys), figsize=(5.2 * len(keys), 3.8), squeeze=False)
        for ax, key, label in zip(axes[0], keys, labels):
            for beta, rr, color in zip(betas, rows, ("#2166AC", "#D55E00")):
                ax.plot(range(51), [float(x[key]) for x in rr], label=rf"$\beta_1={beta}$", color=color, lw=1.5)
            ax.set(xlabel="Update", ylabel=label, xlim=(0, 50), xticks=range(0, 51, 10))
            if name == "front_back_comparison.png":
                ax.set_ylim(0, 700)
            ax.legend(frameon=False)
        save_figure(fig, axes[0], output / "figures" / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--run-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--comparison-dir", type=Path)
    args = parser.parse_args()
    losses, norms = [], []
    for path in args.run_dirs:
        losses += [float(x["total_loss"]) for x in read_rows(path / "reports/states.csv")]
        norms += [float(x["q_gradient_l2"]) for x in read_rows(path / "reports/updates.csv")]
    positive = [v for v in norms if v > 0]
    gradient_limits = (10.**np.floor(np.log10(min(positive))), 10.**(1 + np.floor(np.log10(max(positive))))) if positive else (1e-8, 1.)
    limits = dict(loss=max(3., 1.1 * max(losses)), gradient=gradient_limits)
    summaries = [analyze_run(path, args.input_dir, limits) for path in args.run_dirs]
    if len(args.run_dirs) == 2:
        if args.comparison_dir is None:
            parser.error("--comparison-dir required for two runs")
        for name in ("reports", "figures"):
            (args.comparison_dir / name).mkdir(parents=True, exist_ok=True)
        run.base._atomic_json(args.comparison_dir / "reports/comparison.json", dict(runs=summaries))
        compare_runs(args.run_dirs, args.comparison_dir)


if __name__ == "__main__":
    main()
