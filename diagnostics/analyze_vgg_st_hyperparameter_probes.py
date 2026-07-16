"""Aggregate VGG ST hyperparameter probes and plot hard/soft alignment."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_INPUT = Path("data/local_results/pf/vgg_st_hyperparameter_probe/reports")
DEFAULT_OUTPUT = Path("data/local_results/pf/vgg_st_hyperparameter_probe")


def _cosine(left, right):
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return float(np.dot(left, right) / denominator) if denominator > 0.0 else None


def _load_reports(path):
    return {
        report_path.stem: json.loads(report_path.read_text())
        for report_path in sorted(path.glob("*.json"))
    }


def run(namespace):
    reports = _load_reports(namespace.input_dir)
    hard_names = ["baseline_tq0p02"] + [
        f"hardfd_seed{seed}_d0p02" for seed in range(1, 5)
    ]
    missing = [name for name in hard_names if name not in reports]
    if missing:
        raise ValueError(f"missing hard-FD reports: {missing}")

    hard = {}
    for mode in ("masked", "unmasked"):
        samples = np.asarray(
            [
                reports[name]["hard_finite_difference"][f"gradient_{mode}"]
                for name in hard_names
            ],
            dtype=np.float64,
        )
        hard[mode] = {
            "samples": samples.tolist(),
            "mean": samples.mean(axis=0).tolist(),
            "std": samples.std(axis=0, ddof=1).tolist(),
            "standard_error": (samples.std(axis=0, ddof=1) / np.sqrt(len(samples))).tolist(),
            "positive_fraction": (samples > 0.0).mean(axis=0).tolist(),
        }

    wide_report = reports["hardfd_seeds0to4_d0p05"]
    wide_hard = {}
    for mode in ("masked", "unmasked"):
        samples = np.asarray(
            [
                row[f"gradient_{mode}"]
                for row in wide_report["hard_finite_difference_by_seed"]
            ],
            dtype=np.float64,
        )
        wide_hard[mode] = {
            "samples": samples.tolist(),
            "mean": samples.mean(axis=0).tolist(),
            "std": samples.std(axis=0, ddof=1).tolist(),
            "standard_error": (samples.std(axis=0, ddof=1) / np.sqrt(len(samples))).tolist(),
            "positive_fraction": (samples > 0.0).mean(axis=0).tolist(),
        }

    rows = []
    for report_name, report in reports.items():
        config = report["config"]
        for objective_name, objective in report.get("objectives", {}).items():
            gradient = np.asarray(objective["gradient_q"], dtype=np.float64)
            mode = "unmasked" if objective_name.endswith("unmasked") else "masked"
            target = np.asarray(hard[mode]["mean"], dtype=np.float64)
            aux = objective["aux"]
            rows.append(
                {
                    "report": report_name,
                    "objective": objective_name,
                    "gradient_q": gradient.tolist(),
                    "gradient_norm": float(np.linalg.norm(gradient)),
                    "cosine_to_five_seed_hard_mean": _cosine(gradient, target),
                    "soft_hard_nucleus_ratio": (
                        aux["soft_nucleus_fraction"] / aux["hard_nucleus_fraction"]
                    ),
                    "soft_hard_boundary_mse": aux["soft_hard_boundary_mse"],
                    "tau_q": config["tau_q"],
                    "tau_temperature": config["tau_temperature"],
                    "hazard_width": config["hazard_width"],
                    "tau_priority": config["tau_priority"],
                    "nucleus_strength": config["nucleus_strength"],
                    "boundary_beta": config["boundary_beta"],
                    "tau_mask": config["tau_mask"],
                }
            )

    finite_rows = [
        row
        for row in rows
        if np.all(np.isfinite(np.asarray(row["gradient_q"], dtype=np.float64)))
    ]
    best = {}
    for objective_name in (
        "single_masked",
        "double_map_masked",
        "double_edge_masked",
    ):
        candidates = [row for row in finite_rows if row["objective"] == objective_name]
        if candidates:
            best[objective_name] = max(
                candidates,
                key=lambda row: row["cosine_to_five_seed_hard_mean"],
            )

    summary = {
        "hard_finite_difference_delta_q": 0.02,
        "hard_finite_difference_seeds": list(range(5)),
        "hard": hard,
        "hard_by_delta": {"0.02": hard, "0.05": wide_hard},
        "rows": rows,
        "best_by_objective": best,
    }
    report_path = namespace.output_dir / "reports" / "probe_summary.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2, sort_keys=True))

    figure, axes = plt.subplots(2, 2, figsize=(13, 9))
    x = np.arange(2)
    labels = ("log m_g", "log kappa_g")
    width = 0.19
    hard_series = (
        ("unmasked d=0.02", hard["unmasked"]),
        ("masked d=0.02", hard["masked"]),
        ("unmasked d=0.05", wide_hard["unmasked"]),
        ("masked d=0.05", wide_hard["masked"]),
    )
    for offset, (label, values) in enumerate(hard_series):
        mean = np.asarray(values["mean"])
        std = np.asarray(values["std"])
        axes[0, 0].bar(
            x + (offset - 1.5) * width,
            mean,
            width,
            yerr=std,
            capsize=4,
            label=label,
        )
    axes[0, 0].axhline(0.0, color="black", linewidth=0.8)
    axes[0, 0].set_xticks(x, labels)
    axes[0, 0].set_title("Hard finite differences change with probe scale")
    axes[0, 0].legend()

    selected_objectives = ("single_masked", "double_map_masked", "double_edge_masked")
    selected_rows = [row for row in finite_rows if row["objective"] in selected_objectives]
    objective_colors = {
        "single_masked": "C0",
        "double_map_masked": "C1",
        "double_edge_masked": "C2",
    }
    for index, row in enumerate(selected_rows):
        axes[0, 1].scatter(
            index,
            row["cosine_to_five_seed_hard_mean"],
            color=objective_colors[row["objective"]],
            label=row["objective"] if index == next(
                i for i, item in enumerate(selected_rows) if item["objective"] == row["objective"]
            ) else None,
        )
    axes[0, 1].axhline(0.0, color="black", linewidth=0.8)
    axes[0, 1].set_ylim(-1.05, 1.05)
    axes[0, 1].set_xticks(
        np.arange(len(selected_rows)),
        [row["report"] for row in selected_rows],
        rotation=50,
        ha="right",
        fontsize=8,
    )
    axes[0, 1].set_title("AD gradient cosine to five-seed hard mean")
    axes[0, 1].legend(fontsize=8)

    target = np.asarray(hard["masked"]["mean"], dtype=np.float64)
    target /= np.linalg.norm(target)
    axes[1, 0].quiver(0, 0, target[0], target[1], angles="xy", scale_units="xy", scale=1, color="black", label="hard mean")
    for objective_name, row in best.items():
        gradient = np.asarray(row["gradient_q"], dtype=np.float64)
        gradient /= np.linalg.norm(gradient)
        axes[1, 0].quiver(
            0,
            0,
            gradient[0],
            gradient[1],
            angles="xy",
            scale_units="xy",
            scale=1,
            color=objective_colors[objective_name],
            label=f"{objective_name}: {row['report']}",
        )
    axes[1, 0].set_xlim(-1.1, 1.1)
    axes[1, 0].set_ylim(-1.1, 1.1)
    axes[1, 0].set_aspect("equal")
    axes[1, 0].set_xlabel("log m_g component")
    axes[1, 0].set_ylabel("log kappa_g component")
    axes[1, 0].set_title("Best normalized directions")
    axes[1, 0].legend(fontsize=7)

    single_rows = [row for row in finite_rows if row["objective"] == "single_masked"]
    axes[1, 1].bar(
        np.arange(len(single_rows)),
        [row["soft_hard_nucleus_ratio"] for row in single_rows],
        color="C0",
    )
    axes[1, 1].axhline(1.0, color="black", linewidth=0.8)
    axes[1, 1].set_xticks(
        np.arange(len(single_rows)),
        [row["report"] for row in single_rows],
        rotation=50,
        ha="right",
        fontsize=8,
    )
    axes[1, 1].set_title("Soft / hard nucleus mass")

    for axis in axes.flat:
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure_path = namespace.output_dir / "figures" / "probe_summary.png"
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(figure_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    direction = reports["hard_direction_probe"]
    direction_names = [name for name in direction["points"] if name != "base"]
    direction_figure, direction_axis = plt.subplots(figsize=(12, 5))
    direction_x = np.arange(len(direction_names))
    direction_width = 0.36
    for offset, mode in enumerate(("unmasked", "masked")):
        changes = [
            direction["points"][name][f"{mode}_change_from_base"]
            for name in direction_names
        ]
        direction_axis.bar(
            direction_x + (offset - 0.5) * direction_width,
            changes,
            direction_width,
            label=mode,
        )
    direction_axis.axhline(0.0, color="black", linewidth=0.8)
    direction_axis.set_xticks(direction_x, direction_names, rotation=35, ha="right")
    direction_axis.set_ylabel("five-seed mean hard-loss change")
    direction_axis.set_title("Actual hard response to candidate Adam steps")
    direction_axis.legend()
    direction_axis.grid(alpha=0.25)
    direction_figure.tight_layout()
    direction_figure_path = namespace.output_dir / "figures" / "hard_direction_probe.png"
    direction_figure.savefig(direction_figure_path, dpi=180, bbox_inches="tight")
    plt.close(direction_figure)
    print(f"saved {report_path}")
    print(f"saved {figure_path}")
    print(f"saved {direction_figure_path}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
