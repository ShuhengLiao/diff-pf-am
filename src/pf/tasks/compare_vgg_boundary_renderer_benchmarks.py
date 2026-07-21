"""Aggregate matched two-sided and edge-centered VGG benchmark outputs."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.pf.calibration.boundary import (
    EDGE_CENTERED_RENDERER,
    TWO_SIDED_RENDERER,
)


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--two-sided-dir", type=Path, required=True)
    parser.add_argument("--edge-centered-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _load_run(path, renderer):
    with (path / "reports" / f"{renderer}.json").open() as stream:
        report = json.load(stream)
    with np.load(path / "numpy" / f"{renderer}.npz") as saved:
        arrays = {name: saved[name] for name in saved.files}
    if report["renderer"] != renderer:
        raise ValueError(f"expected renderer {renderer}, got {report['renderer']}")
    return report, arrays


def _relative_delta(new, baseline):
    return float((new - baseline) / max(abs(baseline), 1e-30))


def _gradient_comparison(two_gradients, edge_gradients, betas):
    rows = []
    for beta, two, edge in zip(betas, two_gradients, edge_gradients):
        denominator = max(float(np.linalg.norm(two) * np.linalg.norm(edge)), 1e-30)
        rows.append(
            {
                "boundary_beta": float(beta),
                "cosine_similarity": float(np.dot(two, edge) / denominator),
                "component_sign_match": [
                    bool(np.sign(a) == np.sign(b)) for a, b in zip(two, edge)
                ],
                "two_sided": two.tolist(),
                "edge_centered": edge.tolist(),
                "relative_component_change": [
                    float((b - a) / max(abs(a), 1e-30))
                    for a, b in zip(two, edge)
                ],
            }
        )
    return rows


def _save_boundary_figure(path, experimental, two_sided, edge_centered):
    arrays = (experimental, two_sided, edge_centered)
    titles = ("Experimental", "Two-sided soft", "Edge-centered soft")
    zoom = (slice(30, 100), slice(40, 117))
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 10.2))
    for column, (values, title) in enumerate(zip(arrays, titles)):
        axes[0, column].imshow(values, cmap="gray", vmin=0.0, vmax=1.0)
        axes[0, column].set_title(title, fontsize=20)
        axes[1, column].imshow(
            values[zoom],
            cmap="gray",
            vmin=0.0,
            vmax=1.0,
            interpolation="nearest",
        )
        axes[1, column].set_title("Magnified view", fontsize=18)
        for row in range(2):
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
            for spine in axes[row, column].spines.values():
                spine.set_color("#202020")
                spine.set_linewidth(1.7)
    fig.tight_layout(pad=1.4)
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _save_metric_figure(path, two_report, edge_report, two, edge):
    betas = two["boundary_beta"]
    labels = ("two-sided", "edge-centered")
    colors = ("#315b9a", "#b43b45")
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.5))
    for arrays, label, color in zip((two, edge), labels, colors):
        axes[0, 0].plot(
            betas,
            arrays["objective_vgg_loss"],
            marker="o",
            linewidth=2.2,
            label=label,
            color=color,
        )
        axes[0, 1].plot(
            betas,
            arrays["gradient_q_norm"],
            marker="o",
            linewidth=2.2,
            label=label,
            color=color,
        )
        axes[0, 2].plot(
            betas,
            arrays["soft_boundary_density_native"],
            marker="o",
            linewidth=2.2,
            label=label,
            color=color,
        )
        for component, component_name in enumerate(("m_g", "kappa_g", "rate")):
            axes[1, 0].plot(
                betas,
                np.abs(arrays["gradient_q"][:, component]),
                marker="o",
                linewidth=2.0,
                label=f"{label} {component_name}",
                color=color,
                linestyle=("-", "--", ":")[component],
            )

    max_beta = max(betas)
    two_max = next(
        row for row in two_report["beta_rows"] if row["boundary_beta"] == max_beta
    )
    edge_max = next(
        row for row in edge_report["beta_rows"] if row["boundary_beta"] == max_beta
    )
    runtimes = (
        two_max["timing"]["median_seconds"],
        edge_max["timing"]["median_seconds"],
    )
    temp_memory = (
        two_max["memory_analysis"]["temp_size_in_bytes"] / 2**30,
        edge_max["memory_analysis"]["temp_size_in_bytes"] / 2**30,
    )
    axes[1, 1].bar(labels, runtimes, color=colors)
    axes[1, 2].bar(labels, temp_memory, color=colors)

    axes[0, 0].set_title("VGG loss", fontsize=17)
    axes[0, 1].set_title("Gradient norm", fontsize=17)
    axes[0, 2].set_title("Native soft-boundary density", fontsize=17)
    axes[1, 0].set_title("Absolute gradient components", fontsize=17)
    axes[1, 1].set_title(f"Runtime at beta={max_beta:g}", fontsize=17)
    axes[1, 2].set_title(f"XLA temporary memory at beta={max_beta:g}", fontsize=17)
    axes[1, 1].set_ylabel("seconds", fontsize=13)
    axes[1, 2].set_ylabel("GiB", fontsize=13)
    axes[0, 1].set_yscale("log")
    axes[1, 0].set_yscale("log")
    for axis in axes[0]:
        axis.set_xlabel("boundary beta", fontsize=13)
        axis.legend(fontsize=11)
    axes[1, 0].set_xlabel("boundary beta", fontsize=13)
    axes[1, 0].legend(fontsize=9, ncol=2)
    for axis in axes.ravel():
        axis.tick_params(labelsize=11)
        axis.grid(alpha=0.22)
    fig.tight_layout(pad=1.6)
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    args = _parse_args()
    report_path = args.out_dir / "reports" / "renderer_comparison.json"
    arrays_path = args.out_dir / "numpy" / "renderer_comparison.npz"
    boundary_figure = args.out_dir / "figures" / "renderer_boundary_comparison.png"
    metric_figure = args.out_dir / "figures" / "renderer_performance_comparison.png"
    outputs = (report_path, arrays_path, boundary_figure, metric_figure)
    if not args.overwrite:
        existing = [path for path in outputs if path.exists()]
        if existing:
            raise FileExistsError(f"outputs exist; pass --overwrite: {existing}")

    two_report, two = _load_run(args.two_sided_dir, TWO_SIDED_RENDERER)
    edge_report, edge = _load_run(args.edge_centered_dir, EDGE_CENTERED_RENDERER)
    np.testing.assert_array_equal(two["boundary_beta"], edge["boundary_beta"])
    np.testing.assert_allclose(two["q0"], edge["q0"], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(
        two["experimental_roi"], edge["experimental_roi"], rtol=0.0, atol=0.0
    )
    betas = two["boundary_beta"]
    max_beta = float(max(betas))
    two_max = next(
        row for row in two_report["beta_rows"] if row["boundary_beta"] == max_beta
    )
    edge_max = next(
        row for row in edge_report["beta_rows"] if row["boundary_beta"] == max_beta
    )
    two_runtime = two_max["timing"]["median_seconds"]
    edge_runtime = edge_max["timing"]["median_seconds"]
    two_temp = two_max["memory_analysis"]["temp_size_in_bytes"]
    edge_temp = edge_max["memory_analysis"]["temp_size_in_bytes"]
    gradient_rows = _gradient_comparison(
        two["gradient_q"], edge["gradient_q"], betas
    )

    for name in ("figures", "reports", "numpy"):
        (args.out_dir / name).mkdir(parents=True, exist_ok=True)
    _save_boundary_figure(
        boundary_figure,
        two["experimental_roi"],
        two["soft_roi"],
        edge["soft_roi"],
    )
    _save_metric_figure(metric_figure, two_report, edge_report, two, edge)
    report = {
        "pass": bool(two_report["pass"] and edge_report["pass"]),
        "matched_config": {
            "n_steps": two_report["config"]["n_steps"],
            "chunk": two_report["config"]["chunk"],
            "seed": two_report["config"]["seed"],
            "betas": betas.tolist(),
            "rate_penalty_weight": two_report["config"]["rate_penalty_weight"],
        },
        "gradient_comparison": gradient_rows,
        "loss_comparison": [
            {
                "boundary_beta": float(beta),
                "two_sided": float(a),
                "edge_centered": float(b),
                "relative_change": _relative_delta(float(b), float(a)),
            }
            for beta, a, b in zip(
                betas, two["objective_vgg_loss"], edge["objective_vgg_loss"]
            )
        ],
        "one_step": {
            "two_sided_delta_q": (two["q1"] - two["q0"]).tolist(),
            "edge_centered_delta_q": (edge["q1"] - edge["q0"]).tolist(),
        },
        "penalty": {
            "two_sided_safety_ratio": two_report["penalty_safety_ratio"],
            "edge_centered_safety_ratio": edge_report["penalty_safety_ratio"],
            "two_sided_status": two_report["penalty_margin_status"],
            "edge_centered_status": edge_report["penalty_margin_status"],
        },
        "performance_at_max_beta": {
            "boundary_beta": max_beta,
            "two_sided_compile_seconds": two_max["compile_seconds"],
            "edge_centered_compile_seconds": edge_max["compile_seconds"],
            "compile_time_relative_change": _relative_delta(
                edge_max["compile_seconds"], two_max["compile_seconds"]
            ),
            "two_sided_median_seconds": two_runtime,
            "edge_centered_median_seconds": edge_runtime,
            "runtime_relative_change": _relative_delta(edge_runtime, two_runtime),
            "two_sided_temp_size_in_bytes": two_temp,
            "edge_centered_temp_size_in_bytes": edge_temp,
            "temp_memory_relative_change": _relative_delta(edge_temp, two_temp),
            "two_sided_peak_gpu_memory_mib": two_report["gpu"][
                "peak_memory_used_mib"
            ],
            "edge_centered_peak_gpu_memory_mib": edge_report["gpu"][
                "peak_memory_used_mib"
            ],
            "peak_gpu_memory_relative_change": _relative_delta(
                edge_report["gpu"]["peak_memory_used_mib"],
                two_report["gpu"]["peak_memory_used_mib"],
            ),
            "two_sided_peak_gpu_utilization_percent": two_report["gpu"][
                "peak_utilization_percent"
            ],
            "edge_centered_peak_gpu_utilization_percent": edge_report["gpu"][
                "peak_utilization_percent"
            ],
            "two_sided_peak_power_watts": two_report["gpu"]["peak_power_watts"],
            "edge_centered_peak_power_watts": edge_report["gpu"][
                "peak_power_watts"
            ],
            "two_sided_process_elapsed_seconds": two_report["elapsed_seconds"],
            "edge_centered_process_elapsed_seconds": edge_report[
                "elapsed_seconds"
            ],
            "process_elapsed_relative_change": _relative_delta(
                edge_report["elapsed_seconds"], two_report["elapsed_seconds"]
            ),
        },
        "boundary_only": {
            "two_sided": two_report["boundary_only"],
            "edge_centered": edge_report["boundary_only"],
        },
        "outputs": {
            "boundary_figure": str(boundary_figure),
            "metric_figure": str(metric_figure),
            "arrays": str(arrays_path),
        },
    }
    with report_path.open("w") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
    np.savez(
        arrays_path,
        renderers=np.asarray(
            (TWO_SIDED_RENDERER, EDGE_CENTERED_RENDERER)
        ),
        boundary_native_shapes=np.asarray(
            (
                two.get("boundary_native_shape", two["soft_boundary"].shape),
                edge.get("boundary_native_shape", edge["soft_boundary"].shape),
            ),
            dtype=np.int64,
        ),
        solid_only_boundary=np.asarray(True),
        solid_mask_tau=np.asarray(2.5e-4),
        solid_mask_gradient_detached=np.asarray(False),
        boundary_beta=betas,
        two_sided_loss=two["objective_vgg_loss"],
        edge_centered_loss=edge["objective_vgg_loss"],
        two_sided_gradient_q=two["gradient_q"],
        edge_centered_gradient_q=edge["gradient_q"],
        two_sided_density=two["soft_boundary_density_native"],
        edge_centered_density=edge["soft_boundary_density_native"],
        experimental_roi=two["experimental_roi"],
        two_sided_soft_roi=two["soft_roi"],
        edge_centered_soft_roi=edge["soft_roi"],
    )
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    if not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
