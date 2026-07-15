"""Analyze a completed VGG phase-field calibration from saved histories."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_RUN_DIR = Path(
    "data/local_results/pf/vgg_soft_experimental_tl1609_noclip_lr0p01_iter300"
)
DEFAULT_COMPARISON_DIR = Path(
    "data/local_results/pf/vgg_soft_experimental_noclip_lr0p01_iter300"
)


def _load_report(run_dir):
    with (run_dir / "reports/calibration.json").open() as stream:
        return json.load(stream)


def _history(report):
    rows = report["history"]
    loss = np.asarray(
        [row.get("objective_vgg_loss", row.get("soft_vgg_loss")) for row in rows],
        dtype=np.float64,
    )
    scales = np.asarray(
        [
            [row["m_g_scale"], row["kappa_g_scale"], row["rate_scale_scale"]]
            for row in rows
        ],
        dtype=np.float64,
    )
    gradient = np.asarray(
        [
            [np.nan, np.nan, np.nan]
            if row["gradient_q"] is None
            else row["gradient_q"]
            for row in rows
        ],
        dtype=np.float64,
    )
    return rows, loss, scales, gradient


def _linear_stats(loss, start, stop):
    iteration = np.arange(start, stop + 1, dtype=np.float64)
    values = loss[start : stop + 1]
    slope, intercept = np.polyfit(iteration, values, 1)
    residual = values - (slope * iteration + intercept)
    return {
        "start": int(start),
        "stop": int(stop),
        "slope_per_iteration": float(slope),
        "fitted_change": float(slope * (stop - start)),
        "residual_std": float(residual.std()),
        "mean_loss": float(values.mean()),
        "minimum_loss": float(values.min()),
        "minimum_iteration": int(start + values.argmin()),
    }


def _centered_mean(values, width):
    kernel = np.ones(width, dtype=np.float64)
    numerator = np.convolve(values, kernel, mode="same")
    denominator = np.convolve(np.ones_like(values), kernel, mode="same")
    return numerator / denominator


def _centered_nanmedian(values, width):
    radius = width // 2
    return np.asarray(
        [
            np.nanmedian(values[max(0, i - radius) : min(len(values), i + radius + 1)])
            for i in range(len(values))
        ]
    )


def _diagnostic_endpoints(rows, key):
    values = np.asarray(
        [np.nan if row.get(key) is None else row[key] for row in rows], dtype=np.float64
    )
    valid = np.flatnonzero(np.isfinite(values))
    initial = values[valid[0]]
    final = values[valid[-1]]
    return {
        "initial": float(initial),
        "final": float(final),
        "relative_change_percent": float(100.0 * (final / initial - 1.0)),
    }


def _seed_summary(report, key):
    initial = np.asarray([row["initial"][key] for row in report["seed_validation"]])
    final = np.asarray([row["final"][key] for row in report["seed_validation"]])
    return {
        "initial_mean": float(initial.mean()),
        "final_mean": float(final.mean()),
        "relative_change_percent": float(100.0 * (final.mean() / initial.mean() - 1.0)),
        "per_seed_initial": initial.tolist(),
        "per_seed_final": final.tolist(),
    }


def _make_analysis(report, comparison_report):
    rows, loss, scales, gradient = _history(report)
    _, comparison_loss, _, _ = _history(comparison_report)
    q_step = np.diff(np.log(scales), axis=0)
    predicted_change = np.einsum("ij,ij->i", gradient[:-1], q_step)
    actual_change = np.diff(loss)
    finite = np.isfinite(predicted_change)
    gradient_abs_mean = np.nanmean(np.abs(gradient[200:300]), axis=0)
    gradient_share = gradient_abs_mean / gradient_abs_mean.sum()
    best_iteration = int(loss.argmin())
    best_row = rows[best_iteration]
    return {
        "summary": {
            "iterations": int(len(loss) - 1),
            "initial_loss": float(loss[0]),
            "final_loss": float(loss[-1]),
            "final_improvement_percent": float(100.0 * (1.0 - loss[-1] / loss[0])),
            "best_loss": float(loss[best_iteration]),
            "best_iteration": best_iteration,
            "best_improvement_percent": float(
                100.0 * (1.0 - loss[best_iteration] / loss[0])
            ),
            "final_minus_best_loss": float(loss[-1] - loss[best_iteration]),
            "best_scales": {
                "m_g": float(best_row["m_g_scale"]),
                "kappa_g": float(best_row["kappa_g_scale"]),
                "rate_scale": float(best_row["rate_scale_scale"]),
            },
            "final_scales": {
                "m_g": float(scales[-1, 0]),
                "kappa_g": float(scales[-1, 1]),
                "rate_scale": float(scales[-1, 2]),
            },
        },
        "loss_windows": [
            _linear_stats(loss, start, stop)
            for start, stop in ((0, 150), (150, 300), (200, 300), (250, 300))
        ],
        "parameter_turning_points": {
            name: {
                "minimum_scale": float(scales[:, index].min()),
                "minimum_iteration": int(scales[:, index].argmin()),
            }
            for index, name in enumerate(("m_g", "kappa_g", "rate_scale"))
        },
        "surrogate_gradient_fidelity": {
            "predicted_descent_fraction": float(np.mean(predicted_change[finite] < 0.0)),
            "actual_descent_fraction": float(np.mean(actual_change[finite] < 0.0)),
            "sign_agreement_fraction": float(
                np.mean(np.sign(predicted_change[finite]) == np.sign(actual_change[finite]))
            ),
            "predicted_actual_correlation": float(
                np.corrcoef(predicted_change[finite], actual_change[finite])[0, 1]
            ),
            "gradient_norm_median_0_100": float(
                np.nanmedian(np.linalg.norm(gradient[0:100], axis=1))
            ),
            "gradient_norm_median_200_300": float(
                np.nanmedian(np.linalg.norm(gradient[200:300], axis=1))
            ),
            "gradient_norm_max": float(np.nanmax(np.linalg.norm(gradient, axis=1))),
            "absolute_gradient_share_200_300": {
                name: float(gradient_share[index])
                for index, name in enumerate(("m_g", "kappa_g", "rate_scale"))
            },
        },
        "diagnostic_change": {
            key: _diagnostic_endpoints(rows, key)
            for key in (
                "soft_boundary_density",
                "hard_boundary_density",
                "soft_experimental_mse",
                "hard_f1",
                "hard_vgg_loss",
                "agi_a",
                "agi_b",
                "hard_nucleus_fraction",
                "soft_nucleus_fraction",
            )
        },
        "seed_validation": {
            key: _seed_summary(report, key)
            for key in (
                "soft_vgg_loss",
                "hard_vgg_loss",
                "soft_experimental_mse",
                "hard_f1",
                "agi_a",
                "agi_b",
            )
        },
        "comparison_to_previous_run": {
            "previous_initial_loss": float(comparison_loss[0]),
            "previous_final_loss": float(comparison_loss[-1]),
            "previous_improvement_percent": float(
                100.0 * (1.0 - comparison_loss[-1] / comparison_loss[0])
            ),
            "current_improvement_percent": float(100.0 * (1.0 - loss[-1] / loss[0])),
            "previous_initial_hard_nucleus_fraction": float(
                comparison_report["history"][0]["hard_nucleus_fraction"]
            ),
            "current_initial_hard_nucleus_fraction": float(
                rows[0]["hard_nucleus_fraction"]
            ),
        },
    }


def _save_figure(path, report, comparison_report, analysis):
    rows, loss, scales, gradient = _history(report)
    comparison_rows, comparison_loss, _, _ = _history(comparison_report)
    iteration = np.arange(len(loss))
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))

    axis = axes[0, 0]
    axis.plot(iteration, loss, color="0.75", linewidth=0.8, label="raw")
    axis.plot(iteration, _centered_mean(loss, 21), color="C0", linewidth=2, label="21-step mean")
    late = analysis["loss_windows"][1]
    x_late = np.arange(late["start"], late["stop"] + 1)
    fit = np.polyfit(x_late, loss[late["start"] : late["stop"] + 1], 1)
    axis.plot(x_late, np.polyval(fit, x_late), "--", color="C3", label="late linear trend")
    best = analysis["summary"]["best_iteration"]
    axis.scatter([best], [loss[best]], color="C2", zorder=3, label=f"best {best}")
    axis.set_title("Current forward loss")
    axis.set_xlabel("iteration")
    axis.set_ylabel("VGG loss")
    axis.legend(fontsize=8)

    axis = axes[0, 1]
    for index, label in enumerate(("m_g", "kappa_g", "rate_scale")):
        axis.plot(iteration, scales[:, index], label=label)
    axis.set_title("Relative physical parameters")
    axis.set_xlabel("iteration")
    axis.set_ylabel("scale")
    axis.legend(fontsize=8)

    axis = axes[0, 2]
    for index, label in enumerate(("|grad m_g|", "|grad kappa_g|", "|grad rate|")):
        axis.plot(
            iteration,
            _centered_nanmedian(np.abs(gradient[:, index]), 11),
            label=label,
        )
    axis.set_yscale("log")
    axis.set_title("Surrogate-gradient magnitude")
    axis.set_xlabel("iteration")
    axis.set_ylabel("11-step median |gradient|")
    axis.legend(fontsize=8)

    axis = axes[1, 0]
    axis.plot(
        iteration,
        _centered_mean(loss / loss[0], 21),
        label="liquidus 1609 K",
    )
    comparison_iteration = np.arange(len(comparison_loss))
    axis.plot(
        comparison_iteration,
        _centered_mean(comparison_loss / comparison_loss[0], 21),
        label="previous run",
    )
    axis.axhline(1.0, color="0.5", linewidth=0.8)
    axis.set_title("Normalized-loss comparison")
    axis.set_xlabel("iteration")
    axis.set_ylabel("loss / initial loss")
    axis.legend(fontsize=8)

    axis = axes[1, 1]
    diagnostic_iteration = np.asarray(
        [row["iteration"] for row in rows if row.get("soft_experimental_mse") is not None]
    )
    for key, label in (
        ("soft_vgg_loss", "soft VGG loss"),
        ("soft_experimental_mse", "pixel MSE"),
        ("agi_a", "AGI_a"),
        ("agi_b", "AGI_b"),
    ):
        values = np.asarray(
            [row[key] for row in rows if row.get("soft_experimental_mse") is not None]
        )
        axis.plot(diagnostic_iteration, values / values[0], marker="o", markersize=3, label=label)
    axis.axhline(1.0, color="0.5", linewidth=0.8)
    axis.set_title("Objective versus physical/pixel metrics")
    axis.set_xlabel("iteration")
    axis.set_ylabel("metric / initial metric")
    axis.legend(fontsize=8)

    axis = axes[1, 2]
    seed_metrics = analysis["seed_validation"]
    labels = ("soft VGG", "hard VGG", "pixel MSE", "hard F1")
    keys = ("soft_vgg_loss", "hard_vgg_loss", "soft_experimental_mse", "hard_f1")
    changes = [seed_metrics[key]["relative_change_percent"] for key in keys]
    colors = ["C2" if value < 0.0 else "C3" for value in changes]
    colors[-1] = "C2" if changes[-1] > 0.0 else "C3"
    axis.bar(labels, changes, color=colors)
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_title("Mean change across validation seeds")
    axis.set_ylabel("change (%)")
    axis.tick_params(axis="x", rotation=20)

    for axis in axes.flat:
        axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--comparison-dir", type=Path, default=DEFAULT_COMPARISON_DIR)
    args = parser.parse_args()
    report = _load_report(args.run_dir)
    comparison_report = _load_report(args.comparison_dir)
    analysis = _make_analysis(report, comparison_report)
    reports_dir = args.run_dir / "reports"
    figures_dir = args.run_dir / "figures"
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "optimization_analysis.json"
    figure_path = figures_dir / "optimization_deep_analysis.png"
    with report_path.open("w") as stream:
        json.dump(analysis, stream, indent=2, sort_keys=True)
    _save_figure(figure_path, report, comparison_report, analysis)
    print(json.dumps(analysis["summary"], indent=2))
    print(f"saved {report_path}")
    print(f"saved {figure_path}")


if __name__ == "__main__":
    main()
