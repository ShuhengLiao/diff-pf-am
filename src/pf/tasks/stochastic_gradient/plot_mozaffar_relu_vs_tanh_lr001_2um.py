"""Render the retained Mozaffar ReLU/lr versus tanh/smaller-lr diagnostic.

Figure contract:
    Core conclusion: show whether direct ReLU or a smaller Adam step avoids the
        immediate all-power collapse of the retained tanh/lr=0.1 baseline.
    Evidence: per-case power/loss trajectories and matched A/B loss and power
        statistics over u0 through u5.
    Archetype: quantitative grid; Python/matplotlib; PNG only.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.pf.tasks.stochastic_gradient.plot_mlp_time_control_2um import (
    _apply_relative_frame_style,
    _configure_style as _configure_base_style,
    _style_axis,
)


N_UPDATES = 5
CASES = {
    "relu_lr01": {
        "mapping": "direct_relu",
        "learning_rate": 0.1,
        "label": "ReLU, lr=0.1",
        "color": "#2166AC",
    },
    "tanh_lr001": {
        "mapping": "bounded_tanh",
        "learning_rate": 0.01,
        "label": "tanh, lr=0.01",
        "color": "#B2182B",
    },
}
CURVE_COLORS = {
    "target": "#111111",
    "u0": "#7F7F7F",
    "u1": "#D6604D",
    "best": "#2166AC",
    "u5": "#B2182B",
}


def _configure_style():
    _configure_base_style()
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.fallback": "stix",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "font.size": 7.0,
        }
    )


def _save_png(figure, path):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _load_run(output_dir, case_name):
    expected = CASES[case_name]
    output = Path(output_dir).expanduser().resolve()
    summary = json.loads(
        (output / "reports" / "summary.json").read_text(encoding="utf-8")
    )
    if not summary.get("complete") or not summary.get("software_valid"):
        raise RuntimeError(f"{case_name} must be complete and software-valid")
    if int(summary["history_row_count"]) != N_UPDATES + 1:
        raise RuntimeError(f"{case_name} must contain u0 through u5")
    configuration = summary["configuration"]
    if configuration["control_parameterization"] != expected["mapping"]:
        raise RuntimeError(f"{case_name} mapping changed")
    if float(configuration["Adam"]["learning_rate"]) != expected["learning_rate"]:
        raise RuntimeError(f"{case_name} learning rate changed")
    if configuration["vgg_preprocessing"] != "native":
        raise RuntimeError(f"{case_name} did not use Native VGG")
    if configuration.get("retain_morphology_states") is not False:
        raise RuntimeError(f"{case_name} unexpectedly retained morphology states")
    if float(
        configuration["controller_initialization"]["global_strength_alpha"]
    ) != 0.25:
        raise RuntimeError(f"{case_name} alpha changed")

    with (output / "reports" / "trajectory.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    if [int(row["update"]) for row in rows] != list(range(N_UPDATES + 1)):
        raise RuntimeError(f"{case_name} trajectory is not ordered u0 through u5")
    numeric_fields = (
        "L_VGG",
        "raw_min",
        "raw_mean",
        "raw_max",
        "P_min",
        "P_mean",
        "P_max",
        "P_std",
        "P_peak_to_peak",
        "P_front_mean",
        "P_back_mean",
        "P_front_minus_back",
        "raw_negative_bin_count",
        "P_zero_bin_count",
    )
    values = {
        field: np.asarray([float(row[field]) for row in rows], dtype=np.float64)
        for field in numeric_fields
    }
    gradients = np.asarray(
        [float(rows[update]["controller_gradient_norm"]) for update in range(5)],
        dtype=np.float64,
    )
    if rows[5]["controller_gradient_norm"] != "":
        raise RuntimeError(f"{case_name} u5 must be forward-only")
    if not all(np.all(np.isfinite(value)) for value in values.values()):
        raise RuntimeError(f"{case_name} trajectory contains nonfinite values")
    if not np.all(np.isfinite(gradients)):
        raise RuntimeError(f"{case_name} gradients are nonfinite")

    with np.load(output / "numpy" / "control_curves.npz", allow_pickle=False) as archive:
        controls = {
            name: np.asarray(archive[name])
            for name in (
                "updates",
                "tau_visual",
                "P_history",
                "target_P_visual",
            )
        }
    if not np.array_equal(
        controls["updates"], np.arange(N_UPDATES + 1, dtype=np.int32)
    ):
        raise RuntimeError(f"{case_name} control updates changed")
    if controls["P_history"].shape != (N_UPDATES + 1, 257):
        raise RuntimeError(f"{case_name} controls must contain 6 x 257 curves")
    return output, summary, rows, values, gradients, controls


def _validate_matched(left, right):
    shared_fields = (
        "fixed_velocity_mm_per_s",
        "normalizer_reference_process",
        "target_process",
        "target_archive",
        "scalar_reference_archive",
        "fixed_bbox_z0_z1_x0_x1",
        "vgg_preprocessing",
        "style_content_weights",
        "precision",
        "backward_kind",
        "exact_event_time_ad",
        "local_fire_st",
        "remat",
        "active_grid",
        "thermal_time_grid",
        "normalizers",
        "retain_morphology_states",
    )
    checks = {field: left[field] == right[field] for field in shared_fields}
    left_adam = dict(left["Adam"])
    right_adam = dict(right["Adam"])
    left_adam.pop("learning_rate")
    right_adam.pop("learning_rate")
    checks["Adam_except_lr"] = left_adam == right_adam
    left_init = left["controller_initialization"]
    right_init = right["controller_initialization"]
    checks["controller_initialization"] = left_init == right_init
    if not all(checks.values()):
        raise RuntimeError(f"A/B scientific configuration mismatch: {checks}")


def _key_curve_labels(best_update):
    labels = {}
    for update, label in (
        (0, "u0"),
        (1, "u1"),
        (best_update, f"Best u{best_update}"),
        (N_UPDATES, "u5"),
    ):
        labels.setdefault(update, []).append(label)
    return {update: " / ".join(names) for update, names in labels.items()}


def render_power(controls, best_update, path):
    _configure_style()
    tau = controls["tau_visual"]
    curves = controls["P_history"]
    target = controls["target_P_visual"]
    figure, axis = plt.subplots(figsize=(89.0 / 25.4, 62.0 / 25.4))
    axis.plot(tau, target, color=CURVE_COLORS["target"], linewidth=1.5, label="Target")
    labels = _key_curve_labels(best_update)
    for update, label in labels.items():
        if update == 0:
            color, style = CURVE_COLORS["u0"], "--"
        elif update == 1:
            color, style = CURVE_COLORS["u1"], "-"
        elif update == N_UPDATES:
            color, style = CURVE_COLORS["u5"], "-"
        else:
            color, style = CURVE_COLORS["best"], "-"
        axis.plot(
            tau,
            curves[update],
            color=color,
            linestyle=style,
            linewidth=1.35 if "Best" not in label else 1.7,
            label=label,
        )
    ymax = max(700.0, float(np.max(curves)), float(np.max(target)))
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.05 * ymax)
    axis.set_xlabel(r"Normalized time $\tau$")
    axis.set_ylabel(r"$P$ (W)")
    axis.legend(loc="best", ncol=2)
    _style_axis(axis)
    figure.tight_layout(pad=0.6)
    _apply_relative_frame_style(axis)
    _save_png(figure, path)


def render_loss(values, best_update, color, path):
    _configure_style()
    updates = np.arange(N_UPDATES + 1)
    losses = values["L_VGG"]
    figure, axis = plt.subplots(figsize=(82.0 / 25.4, 58.0 / 25.4))
    axis.plot(
        updates,
        losses,
        color=color,
        marker="o",
        linewidth=1.45,
        markersize=2.8,
    )
    axis.scatter(
        [best_update],
        [losses[best_update]],
        color="#111111",
        edgecolor="white",
        linewidth=0.5,
        s=24.0,
        zorder=3,
        label=f"Best u{best_update}",
    )
    axis.set_xlim(0, N_UPDATES)
    axis.set_xticks(np.arange(N_UPDATES + 1))
    axis.set_xlabel("Update")
    axis.set_ylabel(r"$L_{\mathrm{VGG}}$")
    axis.legend(loc="best")
    _style_axis(axis)
    figure.tight_layout(pad=0.6)
    _apply_relative_frame_style(axis)
    _save_png(figure, path)


def render_comparison_loss(runs, path):
    _configure_style()
    updates = np.arange(N_UPDATES + 1)
    figure, axis = plt.subplots(figsize=(89.0 / 25.4, 62.0 / 25.4))
    for case_name, run in runs.items():
        case = CASES[case_name]
        values = run["values"]
        best_update = int(run["summary"]["best_update"])
        axis.plot(
            updates,
            values["L_VGG"],
            color=case["color"],
            marker="o",
            linewidth=1.45,
            markersize=2.7,
            label=case["label"],
        )
        axis.scatter(
            [best_update],
            [values["L_VGG"][best_update]],
            color=case["color"],
            edgecolor="white",
            linewidth=0.5,
            s=26.0,
            zorder=3,
        )
    axis.set_xlim(0, N_UPDATES)
    axis.set_xticks(np.arange(N_UPDATES + 1))
    axis.set_xlabel("Update")
    axis.set_ylabel(r"$L_{\mathrm{VGG}}$")
    axis.legend(loc="best")
    _style_axis(axis)
    figure.tight_layout(pad=0.6)
    _apply_relative_frame_style(axis)
    _save_png(figure, path)


def render_power_stats(runs, path):
    _configure_style()
    updates = np.arange(N_UPDATES + 1)
    panels = (
        ("P_mean", r"Mean $P$ (W)"),
        ("P_std", r"Std $P$ (W)"),
        ("P_peak_to_peak", r"Range $P$ (W)"),
    )
    figure, axes = plt.subplots(
        1,
        3,
        squeeze=False,
        figsize=(183.0 / 25.4, 58.0 / 25.4),
        gridspec_kw={"wspace": 0.34},
    )
    for panel, (field, ylabel) in enumerate(panels):
        axis = axes[0, panel]
        for case_name, run in runs.items():
            case = CASES[case_name]
            axis.plot(
                updates,
                run["values"][field],
                color=case["color"],
                marker="o",
                markersize=2.3,
                linewidth=1.35,
                label=case["label"],
            )
        axis.set_xlim(0, N_UPDATES)
        axis.set_xticks(np.arange(N_UPDATES + 1))
        axis.set_xlabel("Update")
        axis.set_ylabel(ylabel)
        if panel == 0:
            axis.legend(loc="best")
        _style_axis(axis)
    figure.subplots_adjust(
        left=0.075, right=0.995, bottom=0.22, top=0.98, wspace=0.34
    )
    _apply_relative_frame_style(axes[0])
    _save_png(figure, path)


def _case_summary(run):
    values = run["values"]
    best_update = int(run["summary"]["best_update"])
    return {
        "u0_loss": float(values["L_VGG"][0]),
        "u1_loss": float(values["L_VGG"][1]),
        "best_update": best_update,
        "best_loss": float(values["L_VGG"][best_update]),
        "u5_loss": float(values["L_VGG"][5]),
        "u0_P_min_mean_max": [
            float(values[name][0]) for name in ("P_min", "P_mean", "P_max")
        ],
        "u5_P_min_mean_max": [
            float(values[name][5]) for name in ("P_min", "P_mean", "P_max")
        ],
        "u5_P_std": float(values["P_std"][5]),
        "u5_front_minus_back": float(values["P_front_minus_back"][5]),
        "max_gradient_norm_u0_u4": float(np.max(run["gradients"])),
        "u0_raw_negative_bin_count": int(values["raw_negative_bin_count"][0]),
        "u0_P_zero_bin_count": int(values["P_zero_bin_count"][0]),
        "u5_raw_negative_bin_count": int(values["raw_negative_bin_count"][5]),
        "u5_P_zero_bin_count": int(values["P_zero_bin_count"][5]),
    }


def render_all(relu_output, tanh_output, figure_dir):
    loaded = {
        "relu_lr01": _load_run(relu_output, "relu_lr01"),
        "tanh_lr001": _load_run(tanh_output, "tanh_lr001"),
    }
    _validate_matched(loaded["relu_lr01"][1]["configuration"], loaded["tanh_lr001"][1]["configuration"])
    runs = {
        case_name: {
            "output": item[0],
            "summary": item[1],
            "rows": item[2],
            "values": item[3],
            "gradients": item[4],
            "controls": item[5],
        }
        for case_name, item in loaded.items()
    }
    paths = {}
    for case_name, run in runs.items():
        case = CASES[case_name]
        best_update = int(run["summary"]["best_update"])
        power_path = run["output"] / "figures" / "power_over_updates.png"
        loss_path = run["output"] / "figures" / "loss_trajectory.png"
        render_power(run["controls"], best_update, power_path)
        render_loss(run["values"], best_update, case["color"], loss_path)
        paths[f"{case_name}_power"] = power_path
        paths[f"{case_name}_loss"] = loss_path

    comparison = Path(figure_dir).expanduser().resolve()
    comparison_loss = comparison / "relu_vs_tanh_lr001_loss.png"
    comparison_stats = comparison / "relu_vs_tanh_lr001_power_stats.png"
    render_comparison_loss(runs, comparison_loss)
    render_power_stats(runs, comparison_stats)
    paths["comparison_loss"] = comparison_loss
    paths["comparison_power_stats"] = comparison_stats

    report_path = comparison.parent / "reports" / "comparison_summary.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        case_name: _case_summary(run) for case_name, run in runs.items()
    }
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    paths["comparison_summary"] = report_path
    print(json.dumps({name: str(path) for name, path in paths.items()}), flush=True)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--relu-output", required=True, type=Path)
    parser.add_argument("--tanh-output", required=True, type=Path)
    parser.add_argument("--figure-dir", required=True, type=Path)
    arguments = parser.parse_args()
    render_all(arguments.relu_output, arguments.tanh_output, arguments.figure_dir)


if __name__ == "__main__":
    main()
