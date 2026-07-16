"""Merge fixed m/k runs and plot quadrant and positive-m/negative-k trends."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


TREND_LABELS = (
    "trend_000",
    "trend_025",
    "q_m_pos_q_k_neg",
    "trend_075",
    "trend_100",
    "trend_125",
)


def _write_json(path: Path, values: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values, indent=2, sort_keys=True) + "\n")


def _load(root: Path):
    reports = sorted((root / "shards").glob("*/reports/*.json"))
    if not reports:
        raise FileNotFoundError(f"no shard reports under {root / 'shards'}")
    points = {}
    arrays = {}
    colors = None
    shards = []
    for report_path in reports:
        report = json.loads(report_path.read_text())
        if report["status"] != "complete":
            raise RuntimeError(f"incomplete shard: {report_path}: {report['status']}")
        npz_path = report_path.parents[1] / "numpy" / f"{report['name']}.npz"
        with np.load(npz_path) as data:
            shard_colors = np.asarray(data["orientation_colors"], dtype=np.float32)
            if colors is None:
                colors = shard_colors
            elif not np.array_equal(colors, shard_colors):
                raise ValueError("orientation colors differ between shards")
            for point in report["points"]:
                label = point["label"]
                if label in points:
                    raise ValueError(f"duplicate point {label}")
                points[label] = dict(point)
                arrays[label] = {
                    suffix: np.asarray(data[f"{label}__{suffix}"])
                    for suffix in (
                        "orientation_ids",
                        "order_parameter_q",
                        "melted",
                        "solid",
                        "nucleus",
                        "hard_boundary",
                        "solid_boundary",
                    )
                }
        shards.append(str(report_path.relative_to(root)))
    required = set(TREND_LABELS)
    missing = sorted(required - points.keys())
    if missing:
        raise KeyError(f"missing points: {missing}")
    if colors.max() > 1.0:
        colors = colors / 255.0
    return points, arrays, colors, shards


def _comparison_metrics(points, arrays):
    baseline = arrays["trend_000"]
    for label, point in points.items():
        values = arrays[label]
        point["finite_order_parameter_fraction"] = float(
            np.isfinite(values["order_parameter_q"]).mean()
        )
        point["numerically_valid"] = bool(
            point["finite_order_parameter_fraction"] == 1.0
        )
        mask = baseline["melted"] | values["melted"]
        denominator = max(int(mask.sum()), 1)
        point["orientation_change_fraction_vs_base"] = float(
            np.sum((values["orientation_ids"] != baseline["orientation_ids"]) & mask)
            / denominator
        )
        point["solid_boundary_change_fraction_vs_base"] = float(
            np.sum((values["solid_boundary"] != baseline["solid_boundary"]) & mask)
            / denominator
        )
        intersection = np.sum(
            (values["solid_boundary"] > 0.5)
            & (baseline["solid_boundary"] > 0.5)
            & mask
        )
        union = np.sum(
            ((values["solid_boundary"] > 0.5) | (baseline["solid_boundary"] > 0.5))
            & mask
        )
        point["solid_boundary_iou_vs_base"] = float(intersection / max(int(union), 1))


def _select_quadrants(points):
    candidates = (
        (
            0.5,
            (
                ("q_m_neg_q_k_pos", "q_m_pos_q_k_pos"),
                ("q_m_neg_q_k_neg", "q_m_pos_q_k_neg"),
            ),
        ),
        (0.2, (("q020_np", "q020_pp"), ("q020_nn", "q020_pn"))),
        (0.1, (("q010_np", "q010_pp"), ("q010_nn", "q010_pn"))),
    )
    for magnitude, labels in candidates:
        flat = [label for row in labels for label in row]
        if all(label in points and points[label]["numerically_valid"] for label in flat):
            return magnitude, labels
    raise RuntimeError("no symmetric four-quadrant magnitude is numerically valid")


def _draw_microstructure(axis, point, values, colors, title_prefix=""):
    if not point["numerically_valid"]:
        axis.set_facecolor("#f7dddd")
        axis.text(
            0.5,
            0.5,
            "NUMERICALLY INVALID\n(non-finite phase field)",
            color="darkred",
            fontsize=12,
            fontweight="bold",
            ha="center",
            va="center",
            transform=axis.transAxes,
        )
        axis.set_xticks([])
        axis.set_yticks([])
        return
    image = np.rot90(colors[values["orientation_ids"]], 2)
    melted = np.rot90(values["melted"], 2)
    axis.imshow(image, interpolation="nearest")
    axis.contour(melted, levels=[0.5], colors="cyan", linewidths=0.8)
    axis.set_title(
        f"{title_prefix}q=({point['q_m']:+.2f}, {point['q_kappa']:+.2f})\n"
        f"scales=({point['m_g_scale']:.2f}, {point['kappa_g_scale']:.2f})\n"
        f"components={point['orientation_components']}, "
        f"GB={point['solid_boundary_density']:.3f}",
        fontsize=10,
    )
    axis.set_xticks([])
    axis.set_yticks([])


def _plot_quadrants(path, points, arrays, colors, quadrant_labels, magnitude):
    figure, axes = plt.subplots(2, 2, figsize=(9.2, 9.5))
    for row_index, row in enumerate(quadrant_labels):
        for col_index, label in enumerate(row):
            _draw_microstructure(axes[row_index, col_index], points[label], arrays[label], colors)
    figure.text(0.28, 0.965, r"$q_m<0$  ($m$ scale $<1$)", ha="center", fontsize=12)
    figure.text(0.73, 0.965, r"$q_m>0$  ($m$ scale $>1$)", ha="center", fontsize=12)
    figure.text(0.01, 0.73, r"$q_k>0$", va="center", rotation=90, fontsize=12)
    figure.text(0.01, 0.28, r"$q_k<0$", va="center", rotation=90, fontsize=12)
    figure.suptitle(
        "Final microstructure cross-section: four log-scale quadrants\n"
        f"symmetric magnitude |q|={magnitude:g}; cyan = melted-history contour",
        y=1.025,
        fontsize=15,
    )
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def _plot_trend(path, points, arrays, colors):
    figure, axes = plt.subplots(2, 3, figsize=(13.2, 8.8))
    for axis, label in zip(axes.flat, TREND_LABELS):
        amplitude = points[label]["q_m"]
        _draw_microstructure(
            axis,
            points[label],
            arrays[label],
            colors,
            title_prefix=f"a={amplitude:.2f}: ",
        )
    figure.suptitle(
        r"Trend along $q_m=a>0$, $q_k=-a<0$ (with baseline $a=0$)" "\n"
        r"$m$ scale $=e^a$, $k$ scale $=e^{-a}$",
        fontsize=15,
    )
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def _plot_metrics(path, points):
    trend = [points[label] for label in TREND_LABELS]
    amplitude = np.asarray([point["q_m"] for point in trend])
    figure, axes = plt.subplots(2, 2, figsize=(10.5, 7.8), sharex=True)
    metrics = (
        ("orientation_components", "orientation components"),
        ("component_area_mean_cells", "mean component area [cells]"),
        ("solid_boundary_density", "solid-boundary density"),
        ("orientation_change_fraction_vs_base", "changed orientations vs baseline"),
    )
    for axis, (key, ylabel) in zip(axes.flat, metrics):
        values = [point[key] for point in trend]
        axis.plot(amplitude, values, marker="o", linewidth=2)
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.3)
    axes[1, 0].set_xlabel(r"$a$ in $(q_m,q_k)=(a,-a)$")
    axes[1, 1].set_xlabel(r"$a$ in $(q_m,q_k)=(a,-a)$")
    figure.suptitle("Quantitative trend in the positive-m / negative-k quadrant")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def run(root: Path) -> None:
    points, arrays, colors, shards = _load(root)
    _comparison_metrics(points, arrays)
    quadrant_magnitude, quadrant_labels = _select_quadrants(points)
    figures = {
        "quadrants": root / "figures" / "mk_quadrants_2x2.png",
        "positive_m_negative_k_trend": root / "figures" / "mk_pos_neg_trend.png",
        "positive_m_negative_k_metrics": root / "figures" / "mk_pos_neg_metrics.png",
    }
    _plot_quadrants(
        figures["quadrants"],
        points,
        arrays,
        colors,
        quadrant_labels,
        quadrant_magnitude,
    )
    _plot_trend(figures["positive_m_negative_k_trend"], points, arrays, colors)
    _plot_metrics(figures["positive_m_negative_k_metrics"], points)
    merged_arrays = {"orientation_colors": colors}
    for label, values in arrays.items():
        for suffix, array in values.items():
            merged_arrays[f"{label}__{suffix}"] = array
    numpy_path = root / "numpy" / "mk_microstructure_sweep.npz"
    numpy_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(numpy_path, **merged_arrays)
    report = {
        "status": "complete",
        "rate_scale": 1e-3,
        "quadrant_q_magnitude": quadrant_magnitude,
        "quadrant_labels": quadrant_labels,
        "trend_definition": "(q_m, q_kappa) = (a, -a)",
        "trend_amplitudes": [points[label]["q_m"] for label in TREND_LABELS],
        "shards": shards,
        "figures": {key: str(value.relative_to(root)) for key, value in figures.items()},
        "numpy": str(numpy_path.relative_to(root)),
        "points": points,
    }
    report_path = root / "reports" / "mk_microstructure_sweep.json"
    _write_json(report_path, report)
    for path in (*figures.values(), report_path, numpy_path):
        print(f"saved {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    namespace = parser.parse_args()
    run(namespace.root)


if __name__ == "__main__":
    main()
