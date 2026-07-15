"""Compare matched soft-image and hard-forward/soft-backward VGG calibrations."""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_ROOT = Path("data/local_results/pf/vgg_image_st_comparison_20260715")
MATCHED_CONFIG_KEYS = (
    "n_iters",
    "n_steps",
    "chunk",
    "lr",
    "seed",
    "diagnostics_interval",
    "boundary_beta",
    "scale_min",
    "scale_max",
    "bbox",
    "image_size",
    "style_layers",
    "content_layers",
    "style_weight",
    "content_weight",
    "use_feature_mask",
    "vgg_model",
    "vgg_weights",
)
COMMON_METRICS = (
    "soft_vgg_loss",
    "hard_vgg_loss",
    "hard_f1",
    "hard_iou",
    "agi_a",
    "agi_b",
    "soft_boundary_density",
    "hard_boundary_density",
)


def _load_run(run_dir):
    report_path = run_dir / "reports" / "calibration.json"
    state_path = run_dir / "numpy" / "final_state_summary.npz"
    if not report_path.exists() or not state_path.exists():
        raise FileNotFoundError(f"missing calibration output under {run_dir}")
    with report_path.open() as stream:
        report = json.load(stream)
    state = dict(np.load(state_path))
    return report, state


def _assert_matched(soft, image_st):
    mismatches = {
        key: (soft["config"].get(key), image_st["config"].get(key))
        for key in MATCHED_CONFIG_KEYS
        if soft["config"].get(key) != image_st["config"].get(key)
    }
    if soft.get("base_parameters") != image_st.get("base_parameters"):
        mismatches["base_parameters"] = (
            soft.get("base_parameters"),
            image_st.get("base_parameters"),
        )
    if soft["config"].get("observation_mode") != "soft_image":
        mismatches["soft_observation_mode"] = soft["config"].get("observation_mode")
    if image_st["config"].get("observation_mode") != "image_st":
        mismatches["image_st_observation_mode"] = image_st["config"].get(
            "observation_mode"
        )
    if mismatches:
        raise ValueError(f"calibration configurations are not matched: {mismatches}")


def _series(report, key):
    points = [
        (row["iteration"], row[key])
        for row in report["history"]
        if row.get(key) is not None and np.isfinite(row[key])
    ]
    if not points:
        return np.empty((0,)), np.empty((0,))
    return np.asarray([point[0] for point in points]), np.asarray(
        [point[1] for point in points]
    )


def _plot_series(axis, report, key, label, **kwargs):
    iterations, values = _series(report, key)
    if len(iterations):
        axis.plot(iterations, values, label=label, **kwargs)


def _save_optimization_figure(path, soft, image_st):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    methods = (
        ("soft image", soft, "tab:blue"),
        ("image ST", image_st, "tab:orange"),
    )
    for label, report, color in methods:
        _plot_series(axes[0, 0], report, "objective_vgg_loss", label, color=color)
        _plot_series(axes[0, 1], report, "hard_vgg_loss", label, color=color)
        _plot_series(axes[1, 1], report, "gradient_q_norm", label, color=color)
        _plot_series(axes[1, 2], report, "agi_a", f"{label} AGI-a", color=color)
        _plot_series(
            axes[1, 2],
            report,
            "agi_b",
            f"{label} AGI-b",
            color=color,
            linestyle="--",
        )
        for parameter, linestyle in (
            ("m_g_scale", "-"),
            ("kappa_g_scale", "--"),
            ("rate_scale_scale", ":"),
        ):
            _plot_series(
                axes[0, 2],
                report,
                parameter,
                f"{label} {parameter}",
                color=color,
                linestyle=linestyle,
            )
        _plot_series(axes[1, 0], report, "hard_f1", f"{label} F1", color=color)
        _plot_series(
            axes[1, 0],
            report,
            "hard_iou",
            f"{label} IoU",
            color=color,
            linestyle="--",
        )
    titles = (
        "optimization objective",
        "common hard-boundary VGG loss",
        "parameter scales",
        "hard-boundary metrics",
        "gradient norm",
        "apparent grain size",
    )
    for axis, title in zip(axes.flat, titles):
        axis.set_title(title)
        axis.set_xlabel("iteration")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _save_boundary_figure(path, soft_state, image_st_state):
    images = (
        soft_state["experimental_roi"],
        soft_state["soft_roi"],
        soft_state["hard_roi"],
        image_st_state["soft_roi"],
        image_st_state["hard_roi"],
        np.abs(image_st_state["hard_roi"] - soft_state["hard_roi"]),
    )
    titles = (
        "experimental boundary",
        "soft-image run: soft",
        "soft-image run: hard",
        "image-ST run: soft",
        "image-ST run: hard",
        "absolute hard-map difference",
    )
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for axis, image, title in zip(axes.flat, images, titles):
        axis.imshow(image, cmap="gray", origin="upper", vmin=0.0, vmax=1.0)
        axis.set_title(title)
        axis.set_xticks([])
        axis.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _seed_summary(report):
    rows = report.get("seed_validation", [])
    summary = {"seeds": [int(row["seed"]) for row in rows]}
    for metric in COMMON_METRICS:
        initial = np.asarray(
            [row["initial"].get(metric, np.nan) for row in rows], dtype=float
        )
        final = np.asarray(
            [row["final"].get(metric, np.nan) for row in rows], dtype=float
        )
        if len(rows) and (np.isfinite(initial).any() or np.isfinite(final).any()):
            summary[metric] = {
                "initial_mean": float(np.nanmean(initial)),
                "final_mean": float(np.nanmean(final)),
                "final_minus_initial_mean": float(np.nanmean(final - initial)),
            }
    return summary


def _method_summary(report):
    diagnostics = report["final"]["diagnostics"]
    return {
        "pass": bool(report["pass"]),
        "optimization_improved": bool(report["optimization_improved"]),
        "initial_objective_vgg_loss": float(report["initial"]["objective_vgg_loss"]),
        "final_objective_vgg_loss": float(report["final"]["objective_vgg_loss"]),
        "final_parameters": {
            key: report["final"][key]
            for key in ("m_g", "kappa_g", "rate_scale", "scales")
        },
        "final_common_metrics": {
            key: diagnostics[key] for key in COMMON_METRICS if key in diagnostics
        },
        "seed_validation": _seed_summary(report),
        "elapsed_seconds": float(report["elapsed_seconds"]),
    }


def run(soft_dir, image_st_dir, out_dir, overwrite=False):
    reports_dir = out_dir / "reports"
    figures_dir = out_dir / "figures"
    numpy_dir = out_dir / "numpy"
    outputs = (
        reports_dir / "comparison.json",
        figures_dir / "optimization_comparison.png",
        figures_dir / "boundary_comparison.png",
        numpy_dir / "comparison_summary.npz",
    )
    existing = [str(path) for path in outputs if path.exists()]
    if existing and not overwrite:
        raise SystemExit(
            "output file(s) already exist; pass --overwrite:\n" + "\n".join(existing)
        )
    soft, soft_state = _load_run(soft_dir)
    image_st, image_st_state = _load_run(image_st_dir)
    _assert_matched(soft, image_st)
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    numpy_dir.mkdir(parents=True, exist_ok=True)
    _save_optimization_figure(outputs[1], soft, image_st)
    _save_boundary_figure(outputs[2], soft_state, image_st_state)
    methods = {
        "soft_image": _method_summary(soft),
        "image_st": _method_summary(image_st),
    }
    soft_metrics = methods["soft_image"]["final_common_metrics"]
    st_metrics = methods["image_st"]["final_common_metrics"]
    common = sorted(set(soft_metrics) & set(st_metrics))
    comparison = {
        "pass": bool(soft["pass"] and image_st["pass"]),
        "matched_config": {
            key: soft["config"].get(key) for key in MATCHED_CONFIG_KEYS
        },
        "base_parameters": soft["base_parameters"],
        "methods": methods,
        "image_st_minus_soft_image": {
            key: float(st_metrics[key] - soft_metrics[key]) for key in common
        },
        "outputs": {
            "optimization_figure": str(outputs[1]),
            "boundary_figure": str(outputs[2]),
            "numpy_summary": str(outputs[3]),
        },
    }
    with outputs[0].open("w") as stream:
        json.dump(comparison, stream, indent=2, sort_keys=True)
    np.savez(
        outputs[3],
        metric_names=np.asarray(common),
        soft_image=np.asarray([soft_metrics[key] for key in common]),
        image_st=np.asarray([st_metrics[key] for key in common]),
        image_st_minus_soft_image=np.asarray(
            [st_metrics[key] - soft_metrics[key] for key in common]
        ),
    )
    print(json.dumps(comparison, indent=2, sort_keys=True), flush=True)
    return comparison


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--soft-dir", type=Path, default=DEFAULT_ROOT / "soft_image")
    parser.add_argument("--image-st-dir", type=Path, default=DEFAULT_ROOT / "image_st")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_ROOT / "comparison")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    namespace = parse_args()
    run(
        namespace.soft_dir,
        namespace.image_st_dir,
        namespace.out_dir,
        namespace.overwrite,
    )


if __name__ == "__main__":
    main()
