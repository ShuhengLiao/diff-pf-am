"""Array-only Adam diagnostics and separate trend figures for one WD run."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "0")

import numpy as np

from src.pf.tasks.stochastic_gradient import analyze_bspline_vgg_robustness_2um as old
from src.pf.tasks.stochastic_gradient.analyze_bspline_dists_region_vgg_2um import figure_style, save_figure
from src.pf.tasks.stochastic_gradient.run_local_wd_density_10step_2um import (
    momentum_diagnostics, normalized, read,
)


def update_diagnostics(run, states, beta1):
    """Use recorded moments, or replay A's gradients without evaluating PF."""
    import jax.numpy as jnp
    import optax

    optimizer = optax.adam(.1, b1=beta1, b2=.999, eps=1e-8)
    optimizer_state = optimizer.init(jnp.asarray(states[0]["q"]))
    rows = []
    replay_errors = dict(raw_update=0., next_q=0., mu=0., nu=0.)
    for u in range(10):
        saved = read(run / "numpy" / f"update_{u:02d}.npz")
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
        _, row = momentum_diagnostics(saved["gradient_q"], saved["adam_updates_q"],
                                      saved["q"], saved["next_q"], moment)
        projection = normalized.projection_diagnostics(saved["q"], saved["q"] + saved["adam_updates_q"])
        row.update(normalized._update_record(u, saved["gradient_q"], projection))
        row["predicted_delta_loss"] = float(saved["gradient_q"].astype(np.float64) @ saved["delta_q"].astype(np.float64))
        row["actual_delta_loss"] = float(states[u + 1]["total_loss"] - states[u]["total_loss"])
        row["beta1"] = beta1
        rows.append(row)
    checkpoint = read(run / "checkpoints/latest.npz")
    if int(checkpoint["update"]) != 10 or int(checkpoint["adam_count"]) != 10:
        raise RuntimeError("STOP: expected final u10 Adam checkpoint")
    np.testing.assert_array_equal(checkpoint["q"], states[10]["q"])
    for key, actual in (("mu", optimizer_state[0].mu), ("nu", optimizer_state[0].nu)):
        expected = checkpoint[f"adam_{key}"]
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-7)
        replay_errors[key] = max(replay_errors[key], float(np.max(np.abs(np.asarray(actual) - expected))))
    return rows, replay_errors


def plot_trends(output, states, updates):
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    figure_style()
    colors = ("#2166AC", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#202124")

    def lines(filename, fields, ylabel, ylim=None, log=False, update_rows=False):
        fig, ax = plt.subplots(figsize=(5.6, 3.7))
        source = updates if update_rows else states
        for (field, label), color in zip(fields, colors):
            ax.plot(np.arange(len(source)), [float(row[field]) for row in source],
                    color=color, linewidth=1.6, marker="o", markersize=3, label=label)
        ax.set(xlabel="From update" if update_rows else "Update", ylabel=ylabel,
               xlim=(0, 10), xticks=np.arange(0, 11, 2))
        if ylim is not None:
            ax.set_ylim(*ylim)
        if log:
            ax.set_yscale("log")
        if len(fields) > 1:
            ax.legend(frameon=False, ncol=2 if len(fields) > 3 else 1)
        save_figure(fig, [ax], output / filename)

    loss_max = max(3., max(float(s["total_loss"]) for s in states) * 1.1)
    lines("loss.png", (("total_loss", "Total"), ("wd_normalized", "WD"),
                       ("density_normalized", "Density")), "Normalized loss", (0, loss_max))
    lines("wd_raw.png", (("wd_raw", "WD"),), "WD", (0, max(20., max(float(s['wd_raw']) for s in states) * 1.1)))
    lines("density_raw.png", (("density_raw", "Density"),), "Density",
          (0, max(.02, max(float(s['density_raw']) for s in states) * 1.1)))
    lines("gradient_norm.png", (("q_gradient_l2", "Gradient norm"),), "Gradient norm", log=True, update_rows=True)
    lines("front_back_power.png", (("P_front_mean", "Front"), ("P_back_mean", "Back"),
                                    ("P_front_minus_back", "Front - back")), "Power (W)", (-100, 700))
    lines("back_controls.png", tuple((f"q_{i:02d}", f"q{i}") for i in range(7, 13)), r"$q$", (0, 1))
    lines("clip_counts.png", (("clipped_low_count", "Clipped below 0"),
                              ("post_at_zero_count", "At 0 after update")), "Control count", (0, 12), update_rows=True)
    lines("momentum_lag.png", (("back_momentum_lag_count", "Adam requests decrease"),
                               ("back_actual_down_against_gradient_count", "Actual decrease")),
          "Back control count", (0, 6), update_rows=True)

    fig, ax = plt.subplots(figsize=(6.3, 4.1))
    tau = np.linspace(0, 1, 134)
    palette = plt.get_cmap("viridis")
    for u, state in enumerate(states):
        ax.plot(tau, [state[f"P_bin_{i:03d}_W"] for i in range(1, 135)],
                color=palette(u / 10), linewidth=1.25, label=f"u{u}")
    ax.set(xlabel="Normalized scan time", ylabel="Power (W)", xlim=(0, 1), ylim=(0, 700))
    ax.legend(frameon=False, ncol=4, fontsize=8, loc="upper center")
    save_figure(fig, [ax], output / "power.png")

    fig, axes = plt.subplots(1, 4, figsize=(13.5, 4), sharey=True)
    cmap = ListedColormap(("#2166AC", "#FFFFFF", "#D55E00"))
    norm = BoundaryNorm((-1.5, -.5, .5, 1.5), cmap.N)
    for ax, prefix, label in zip(axes, ("gradient_sign", "momentum_sign", "adam_update_sign", "actual_update_sign"),
                                ("Gradient", "Moment", "Adam step", "Actual step"), strict=True):
        values = np.asarray([[r[f"{prefix}_{i:02d}"] for r in updates] for i in range(1, 13)])
        ax.imshow(values, cmap=cmap, norm=norm, aspect="auto", origin="lower",
                  extent=(-.5, 9.5, .5, 12.5), interpolation="nearest")
        ax.set(xlabel="From update", xticks=(0, 2, 4, 6, 8), yticks=range(1, 13))
        ax.set_title(label)
    axes[0].set_ylabel("Control point")
    from matplotlib.patches import Patch
    axes[-1].legend(handles=[Patch(facecolor="#2166AC", label="Negative"),
                             Patch(facecolor="white", edgecolor="#202124", label="Zero"),
                             Patch(facecolor="#D55E00", label="Positive")],
                    loc="upper left", bbox_to_anchor=(1.03, 1), frameon=False)
    save_figure(fig, axes, output / "direction_signs.png")


def analyze(args):
    cfg = json.loads((args.run_dir / "reports/run_config.json").read_text())
    status = json.loads((args.run_dir / "reports/summary.json").read_text())
    if not status.get("complete") or status["completed_updates"] != 10:
        raise RuntimeError("STOP: requires the completed ten-update run")
    states = [read(args.run_dir / "numpy" / f"u{u:02d}.npz") for u in range(11)]
    if [int(s["update"]) for s in states] != list(range(11)):
        raise RuntimeError("STOP: state indices disagree")
    beta1 = cfg["optimizer"]["beta1"]
    updates, replay_errors = update_diagnostics(args.run_dir, states, beta1)
    target, boundary = old.load_target(argparse.Namespace(target_archive=args.input_dir / "target.npz"), cfg)
    fit_power = read(args.input_dir / "fit_power.npz")["fit_power_W"]
    rows = []
    for u, state in enumerate(states):
        power = state["power_W"].astype(np.float64)
        row = dict(beta1=beta1, update=u,
                   **{k: float(state[k]) for k in ("total_loss", "wd_raw", "wd_normalized", "density_raw",
                                                   "density_normalized", "density_5px", "density_15px", "density_31px")},
                   **old.independent_metrics(state, state["boundary"], target, boundary, cfg, fit_power),
                   P_front_mean=float(power[:67].mean()), P_back_mean=float(power[67:].mean()),
                   P_front_minus_back=float(power[:67].mean() - power[67:].mean()),
                   post_at_zero_count=int(np.count_nonzero(state["q"] == 0)),
                   **{k: np.asarray(state[k]).item() for k in ("finite", "invalid_time_count", "ordering_error_count", "overflow_count")},
                   **{f"q_{i:02d}": float(value) for i, value in enumerate(state["q"], 1)},
                   **{f"P_bin_{i:03d}_W": float(value) for i, value in enumerate(power, 1)})
        if u < 10:
            row["q_gradient_l2"] = updates[u]["q_gradient_l2"]
        else:
            row["q_gradient_l2"] = None
        rows.append(row)
    reports, figures = args.output_dir / "reports", args.output_dir / "figures"
    reports.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    old.write_csv(reports / "trend_states.csv", rows)
    old.write_csv(reports / "momentum.csv", updates)
    losses = np.asarray([r["total_loss"] for r in rows])
    summary = dict(beta1=beta1, complete=True, source_commit=cfg["source_commit"],
                   evaluated_states=11, completed_updates=10, best_update=int(losses.argmin()),
                   best_loss=float(losses.min()), final_loss=float(losses[-1]),
                   first_zero_update=next((r["update"] for r in rows if r["post_at_zero_count"]), None),
                   max_zero_count=max(r["post_at_zero_count"] for r in rows),
                   min_back_power_W=min(r["P_back_mean"] for r in rows),
                   final_back_power_W=rows[-1]["P_back_mean"],
                   back_momentum_lag_component_updates=sum(r["back_momentum_lag_count"] for r in updates),
                   back_actual_down_component_updates=sum(r["back_actual_down_against_gradient_count"] for r in updates),
                   loss_increase_transitions=[u for u in range(1, 11) if losses[u] > losses[u - 1]],
                   optimizer_replay_passed=True, replay_max_absolute_errors=replay_errors,
                   independent_metric_note="geometry_dice_loss is a loss: lower is better; IoU higher is better",
                   morphology_compared=False)
    old.write_json(reports / "trend_summary.json", summary)
    plot_trends(figures, rows, updates)
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    analyze(parser.parse_args())


if __name__ == "__main__":
    main()
