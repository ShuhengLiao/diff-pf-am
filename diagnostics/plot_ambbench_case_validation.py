"""Merge AM-Bench case 0-4 inference and plot the validation montage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt


CASES = (0, 1, 2, 3, 4)


def _trim_white(image: np.ndarray, threshold: int = 250) -> np.ndarray:
    indexed = (image[..., :3] < threshold).any(axis=-1)
    rows = np.flatnonzero(indexed.any(axis=1))
    columns = np.flatnonzero(indexed.any(axis=0))
    if not rows.size or not columns.size:
        return image
    return image[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]


def _load(root: Path):
    reports = sorted((root / "shards").glob("*/reports/*.json"))
    if not reports:
        raise FileNotFoundError(f"no reports under {root / 'shards'}")
    cases = {}
    arrays = {}
    colors = None
    config = None
    shards = []
    for report_path in reports:
        report = json.loads(report_path.read_text())
        if report["status"] != "complete":
            raise RuntimeError(f"incomplete shard {report_path}: {report['status']}")
        if config is None:
            config = report["config"]
        else:
            for key in ("n_steps", "chunk", "seed", "calibrated_scales"):
                if report["config"][key] != config[key]:
                    raise ValueError(f"shard config mismatch for {key}")
        npz_path = report_path.parents[1] / "numpy" / f"{report['name']}.npz"
        with np.load(npz_path) as data:
            shard_colors = np.asarray(data["orientation_colors"], dtype=np.float32)
            if colors is None:
                colors = shard_colors
            elif not np.array_equal(colors, shard_colors):
                raise ValueError("orientation colors differ between shards")
            for case_text, case_report in report["cases"].items():
                case_id = int(case_text)
                if case_id in cases:
                    raise ValueError(f"duplicate case {case_id}")
                cases[case_id] = case_report
                arrays[case_id] = {
                    variant: {
                        suffix: np.asarray(data[f"case{case_id}__{variant}__{suffix}"])
                        for suffix in (
                            "orientation_ids",
                            "order_parameter_q",
                            "melted",
                            "nucleus",
                            "hard_boundary",
                        )
                    }
                    for variant in ("baseline", "calibrated")
                }
                arrays[case_id]["experimental_melt"] = np.asarray(
                    data[f"case{case_id}__experimental_melt"]
                )
        shards.append(str(report_path.relative_to(root)))
    missing = sorted(set(CASES) - cases.keys())
    if missing:
        raise KeyError(f"missing cases: {missing}")
    if colors.max() > 1.0:
        colors = colors / 255.0
    return cases, arrays, colors, config, shards


def _plot_montage(
    path: Path,
    cases: dict,
    arrays: dict,
    colors: np.ndarray,
    calibrated_label: str,
    title: str,
) -> None:
    experiments = {
        case_id: _trim_white(
            np.asarray(Image.open(f"data/ambench/EBSD/{case_id}.tif").convert("RGB"))
        )
        for case_id in CASES
    }
    figure, axes = plt.subplots(3, 5, figsize=(17.5, 9.8))
    row_labels = (
        "AM-Bench\nEBSD",
        "Baseline\n$(1,1,1)$",
        calibrated_label,
    )
    for column, case_id in enumerate(CASES):
        case_report = cases[case_id]
        axes[0, column].imshow(experiments[case_id], origin="upper", aspect="auto")
        axes[0, column].set_title(f"Case #{case_id}", fontsize=13)
        for row, variant in ((1, "baseline"), (2, "calibrated")):
            orientation_ids = arrays[case_id][variant]["orientation_ids"]
            image = np.rot90(colors[orientation_ids], 2)
            axes[row, column].imshow(image, origin="upper", interpolation="nearest")
        for row in range(3):
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
            axes[row, column].set_aspect("auto")
    for row, label in enumerate(row_labels):
        axes[row, 0].set_ylabel(
            label, fontsize=13, rotation=0, ha="right", va="center", labelpad=12
        )
    figure.suptitle(title, fontsize=16)
    figure.tight_layout(rect=(0.03, 0.02, 1.0, 0.95), h_pad=0.5, w_pad=0.35)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _plot_change_metrics(path: Path, cases: dict) -> None:
    case_ids = np.asarray(CASES)
    components_baseline = np.asarray(
        [cases[i]["variants"]["baseline"]["orientation_components"] for i in CASES]
    )
    components_calibrated = np.asarray(
        [cases[i]["variants"]["calibrated"]["orientation_components"] for i in CASES]
    )
    boundary_baseline = np.asarray(
        [cases[i]["variants"]["baseline"]["hard_boundary_density"] for i in CASES]
    )
    boundary_calibrated = np.asarray(
        [cases[i]["variants"]["calibrated"]["hard_boundary_density"] for i in CASES]
    )
    topology_change = np.asarray(
        [
            cases[i]["calibrated_vs_baseline"][
                "orientation_change_fraction_in_melted_union"
            ]
            for i in CASES
        ]
    )
    melt_iou = np.asarray(
        [cases[i]["variants"]["calibrated"]["melted_iou_vs_experiment"] for i in CASES]
    )
    figure, axes = plt.subplots(2, 2, figsize=(10.5, 7.8))
    width = 0.34
    axes[0, 0].bar(case_ids - width / 2, components_baseline, width, label="baseline")
    axes[0, 0].bar(case_ids + width / 2, components_calibrated, width, label="calibrated")
    axes[0, 0].set_ylabel("orientation components")
    axes[0, 0].legend()
    axes[0, 1].bar(case_ids - width / 2, boundary_baseline, width)
    axes[0, 1].bar(case_ids + width / 2, boundary_calibrated, width)
    axes[0, 1].set_ylabel("hard-boundary density")
    axes[1, 0].bar(case_ids, topology_change)
    axes[1, 0].set_ylabel("orientation change vs baseline")
    axes[1, 1].bar(case_ids, melt_iou)
    axes[1, 1].set_ylabel("melted-history IoU vs experiment")
    for axis in axes.flat:
        axis.set_xticks(case_ids, [f"#{case_id}" for case_id in CASES])
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("Cross-case inference diagnostics")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def run(root: Path, calibrated_label: str, title: str) -> None:
    cases, arrays, colors, config, shards = _load(root)
    montage_path = root / "figures" / "ambbench_case0_4_validation_montage.png"
    metrics_path = root / "figures" / "ambbench_case0_4_validation_metrics.png"
    _plot_montage(
        montage_path,
        cases,
        arrays,
        colors,
        calibrated_label=calibrated_label,
        title=title,
    )
    _plot_change_metrics(metrics_path, cases)
    merged = {"orientation_colors": colors}
    for case_id, case_arrays in arrays.items():
        merged[f"case{case_id}__experimental_melt"] = case_arrays["experimental_melt"]
        for variant in ("baseline", "calibrated"):
            for suffix, values in case_arrays[variant].items():
                merged[f"case{case_id}__{variant}__{suffix}"] = values
    numpy_path = root / "numpy" / "ambbench_case0_4_validation.npz"
    numpy_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(numpy_path, **merged)
    report = {
        "status": "complete",
        "config": config,
        "plot": {
            "calibrated_label": calibrated_label,
            "title": title,
        },
        "shards": shards,
        "figures": {
            "montage": str(montage_path.relative_to(root)),
            "metrics": str(metrics_path.relative_to(root)),
        },
        "numpy": str(numpy_path.relative_to(root)),
        "cases": {str(case_id): cases[case_id] for case_id in CASES},
    }
    report_path = root / "reports" / "ambbench_case0_4_validation.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    for path in (montage_path, metrics_path, report_path, numpy_path):
        print(f"saved {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--calibrated-label",
        default="Single-ST + mask\ncalibrated",
    )
    parser.add_argument(
        "--title",
        default="AM-Bench cases 0–4 validation",
    )
    namespace = parser.parse_args()
    run(namespace.root, namespace.calibrated_label, namespace.title)


if __name__ == "__main__":
    main()
