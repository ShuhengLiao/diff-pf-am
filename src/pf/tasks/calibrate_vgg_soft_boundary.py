"""Calibrate AM-Bench phase-field parameters against a VGG soft-boundary loss."""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as np
import matplotlib
import numpy as onp
import optax

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.pf.calibration import data_alignment, vgg_bridge
from src.pf.calibration.vgg_soft_objective import (
    BASE_PARAMETERS,
    MAX_SCALE,
    MIN_SCALE,
    initial_q,
    make_objective,
    parameters_from_q,
    project_q,
    scales_from_q,
)


DEFAULT_OUT_DIR = Path("data/local_results/pf/vgg_soft_boundary_calibration")
DIAGNOSTICS_INTERVAL = 10
GRADIENT_CLIP_NORM = 100.0


def _finite_list(values):
    return [float(value) if onp.isfinite(value) else None for value in onp.asarray(values)]


def _scalar(value):
    return float(onp.asarray(value))


def stable_l2_norm(values):
    """Compute an L2 norm without squaring the original-scale values."""
    values = np.asarray(values)
    scale = np.max(np.abs(values))
    safe_scale = np.where(scale > 0.0, scale, np.asarray(1.0, dtype=values.dtype))
    scaled_norm = np.sqrt(np.sum((values / safe_scale) ** 2))
    return np.where(scale > 0.0, scale * scaled_norm, np.asarray(0.0, dtype=values.dtype))


def clip_by_stable_l2_norm(values, max_norm=GRADIENT_CLIP_NORM):
    """Clip one gradient vector without forming its overflow-prone squared norm."""
    values = np.asarray(values)
    scale = np.max(np.abs(values))
    safe_scale = np.where(scale > 0.0, scale, np.asarray(1.0, dtype=values.dtype))
    scaled = values / safe_scale
    scaled_norm = np.sqrt(np.sum(scaled**2))
    safe_scaled_norm = np.where(
        scaled_norm > 0.0,
        scaled_norm,
        np.asarray(1.0, dtype=values.dtype),
    )
    clipped = scaled * (np.asarray(max_norm, dtype=values.dtype) / safe_scaled_norm)
    return np.where(scale * scaled_norm > max_norm, clipped, values)


def _scalar_diagnostics(diagnostics):
    excluded = {"orientation_ids", "soft_boundary", "hard_boundary", "soft_roi", "hard_roi"}
    return {
        name: _scalar(value)
        for name, value in diagnostics.items()
        if name not in excluded
    }


def _require_overwrite(paths, overwrite):
    existing = [str(path) for path in paths if path.exists()]
    if existing and not overwrite:
        raise SystemExit(
            "Output file(s) already exist; pass --overwrite to replace them:\n"
            + "\n".join(existing)
        )


def _row(iteration, loss, aux, gradient, elapsed, diagnostics=None):
    gradient_values = None if gradient is None else _finite_list(gradient)
    row = {
        "iteration": int(iteration),
        "soft_vgg_loss": float(loss),
        "m_g": _scalar(aux["m_g"]),
        "kappa_g": _scalar(aux["kappa_g"]),
        "rate_scale": _scalar(aux["rate_scale"]),
        "m_g_scale": _scalar(aux["m_g_scale"]),
        "kappa_g_scale": _scalar(aux["kappa_g_scale"]),
        "rate_scale_scale": _scalar(aux["rate_scale_scale"]),
        "soft_boundary_density": _scalar(aux["soft_boundary_density"]),
        "hard_nucleus_fraction": _scalar(aux["hard_nucleus_fraction"]),
        "soft_nucleus_fraction": _scalar(aux["soft_nucleus_fraction"]),
        "melted_fraction": _scalar(aux["melted_fraction"]),
        "gradient_q": gradient_values,
        "grad_q_m": None if gradient_values is None else gradient_values[0],
        "grad_q_kappa": None if gradient_values is None else gradient_values[1],
        "grad_q_rate": None if gradient_values is None else gradient_values[2],
        "gradient_q_norm": None
        if gradient is None
        else float(onp.linalg.norm(onp.asarray(gradient, dtype=onp.float64))),
        "elapsed_seconds": float(elapsed),
    }
    if diagnostics is not None:
        row.update(_scalar_diagnostics(diagnostics))
    return row


def _history_arrays(rows):
    keys = (
        "iteration",
        "soft_vgg_loss",
        "m_g_scale",
        "kappa_g_scale",
        "rate_scale_scale",
        "m_g",
        "kappa_g",
        "rate_scale",
        "gradient_q_norm",
        "grad_q_m",
        "grad_q_kappa",
        "grad_q_rate",
    )
    arrays = {}
    for key in keys:
        arrays[key] = onp.asarray(
            [onp.nan if row[key] is None else row[key] for row in rows], dtype=onp.float64
        )
    gradients = [
        [onp.nan, onp.nan, onp.nan]
        if row["gradient_q"] is None
        else row["gradient_q"]
        for row in rows
    ]
    arrays["gradient_q"] = onp.asarray(gradients, dtype=onp.float64)
    return arrays


def _save_trend(path, rows):
    iterations = onp.asarray([row["iteration"] for row in rows])
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    axes[0, 0].plot(iterations, [row["soft_vgg_loss"] for row in rows], marker="o")
    axes[0, 0].set_title("soft VGG loss")
    axes[0, 1].plot(iterations, [row["m_g_scale"] for row in rows], label="m_g")
    axes[0, 1].plot(iterations, [row["kappa_g_scale"] for row in rows], label="kappa_g")
    axes[0, 1].plot(iterations, [row["rate_scale_scale"] for row in rows], label="rate_scale")
    axes[0, 1].set_title("relative scales")
    axes[0, 1].legend()
    axes[0, 2].plot(iterations, [row["gradient_q_norm"] for row in rows])
    axes[0, 2].set_title("gradient norm")
    axes[1, 0].plot(iterations, [row["soft_boundary_density"] for row in rows], label="soft boundary")
    axes[1, 0].plot(iterations, [row.get("hard_boundary_density", onp.nan) for row in rows], label="hard boundary")
    axes[1, 0].set_title("boundary density")
    axes[1, 0].legend()
    axes[1, 1].plot(iterations, [row["hard_nucleus_fraction"] for row in rows], label="hard nucleus")
    axes[1, 1].plot(iterations, [row["soft_nucleus_fraction"] for row in rows], label="soft nucleus")
    axes[1, 1].set_title("nucleation diagnostics")
    axes[1, 1].legend()
    axes[1, 2].plot(iterations, [row.get("hard_f1", onp.nan) for row in rows], label="F1")
    axes[1, 2].plot(iterations, [row.get("hard_iou", onp.nan) for row in rows], label="IoU")
    axes[1, 2].set_title("hard-boundary metrics")
    axes[1, 2].legend()
    for axis in axes.flat:
        axis.grid(alpha=0.25)
        axis.set_xlabel("iteration")
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _save_boundary_figure(path, target, initial, final, problem):
    real = onp.asarray(target["real_roi_np"])
    initial_soft = onp.asarray(initial["soft_roi"])
    initial_hard = onp.asarray(initial["hard_roi"])
    final_soft = onp.asarray(final["soft_roi"])
    final_hard = onp.asarray(final["hard_roi"])
    ids = onp.asarray(final["orientation_ids"])
    # ``unique_oris_rgb`` stores IPF colors for x/y/z directions; use IPF-z.
    colors = onp.asarray(problem["poly"].unique_oris_rgb)[2]
    if colors.max() > 1.0:
        colors = colors / 255.0
    orientation_rgb = colors[ids]
    images = (real, initial_soft, initial_hard, final_soft, final_hard, orientation_rgb)
    titles = (
        "real boundary",
        "initial soft",
        "initial hard",
        "final soft",
        "final hard",
        "final orientation",
    )
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for axis, title, image in zip(axes.flat, titles, images):
        axis.imshow(image, origin="upper", cmap="gray", vmin=0.0, vmax=1.0)
        axis.set_title(title)
        axis.set_xticks([])
        axis.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _save_consistency_figure(path, initial, final):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for axis, title, image in zip(
        axes,
        ("initial soft-hard", "final soft-hard", "final hard boundary"),
        (
            onp.asarray(initial["soft_boundary"]) - onp.asarray(initial["hard_boundary"]),
            onp.asarray(final["soft_boundary"]) - onp.asarray(final["hard_boundary"]),
            onp.asarray(final["hard_boundary"]),
        ),
    ):
        axis.imshow(image, origin="upper", cmap="coolwarm" if "soft" in title else "gray")
        axis.set_title(title)
        axis.set_xticks([])
        axis.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _save_seed_validation(path, rows):
    seeds = [row["seed"] for row in rows]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    metrics = (
        ("soft_vgg_loss", "soft VGG loss"),
        ("hard_vgg_loss", "hard VGG loss"),
        ("hard_f1", "hard F1"),
        ("agi_a", "AGI_a"),
    )
    x = onp.arange(len(seeds))
    width = 0.36
    for axis, (metric, title) in zip(axes.flat, metrics):
        axis.bar(x - width / 2, [row["initial"][metric] for row in rows], width, label="initial")
        axis.bar(x + width / 2, [row["final"][metric] for row in rows], width, label="final")
        axis.set_xticks(x, seeds)
        axis.set_xlabel("seed")
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _evaluate_seed(diagnostics_fn, q, seed):
    output = diagnostics_fn(q, jax.random.PRNGKey(seed))
    jax.block_until_ready(output)
    return _scalar_diagnostics(output)


def run(namespace):
    from src.pf.calibration.ambbench_case0 import build_case0_problem

    if namespace.n_iters < 1:
        raise ValueError("--n-iters must be positive")
    if namespace.diagnostics_interval < 1:
        raise ValueError("--diagnostics-interval must be positive")
    out_dir = namespace.out_dir
    reports_dir = out_dir / "reports"
    numpy_dir = out_dir / "numpy"
    figures_dir = out_dir / "figures"
    expected_outputs = (
        numpy_dir / "parameter_history.npz",
        numpy_dir / "gradient_history.npz",
        numpy_dir / "final_state_summary.npz",
        reports_dir / "calibration.json",
        reports_dir / "seed_validation.json",
        reports_dir / "final_parameters.json",
        figures_dir / "optimization_trend.png",
        figures_dir / "boundary_comparison.png",
        figures_dir / "soft_hard_consistency.png",
        figures_dir / "seed_validation.png",
    )
    _require_overwrite(expected_outputs, namespace.overwrite)

    vgg_bridge.configure(
        device=namespace.vgg_device,
        bbox=tuple(namespace.bbox),
        image_size=namespace.image_size,
    )
    target = vgg_bridge.target_metadata()
    problem = build_case0_problem(namespace.n_steps, namespace.chunk)
    functions = make_objective(
        problem,
        vgg_bridge,
        target,
        seed=namespace.seed,
        boundary_beta=namespace.boundary_beta,
    )
    value_and_grad = jax.jit(
        jax.value_and_grad(functions["objective_with_aux"], has_aux=True)
    )
    diagnostics_fn = jax.jit(functions["diagnostics"])
    optimizer = optax.adam(namespace.lr)
    q = initial_q()
    optimizer_state = optimizer.init(q)
    rows = []
    initial_diagnostics = None
    start = time.time()

    for iteration in range(namespace.n_iters):
        (loss, aux), gradient = value_and_grad(q)
        jax.block_until_ready((loss, aux, gradient))
        gradient_host = onp.asarray(gradient)
        diagnostics = None
        if iteration % namespace.diagnostics_interval == 0:
            diagnostics = diagnostics_fn(q, jax.random.PRNGKey(namespace.seed))
            jax.block_until_ready(diagnostics)
            if initial_diagnostics is None:
                initial_diagnostics = diagnostics
        row = _row(
            iteration,
            loss,
            aux,
            gradient_host,
            time.time() - start,
            diagnostics,
        )
        rows.append(row)
        print(
            f"iteration={iteration:04d} loss={float(loss):.8e} "
            f"m={row['m_g_scale']:.6g} k={row['kappa_g_scale']:.6g} "
            f"rate={row['rate_scale']:.6g} grad_norm={row['gradient_q_norm']:.6g}",
            flush=True,
        )
        if not onp.isfinite(float(loss)) or not onp.all(onp.isfinite(gradient_host)):
            raise FloatingPointError("non-finite VGG loss or gradient")
        clipped_gradient = clip_by_stable_l2_norm(gradient)
        clipped_gradient_host = onp.asarray(clipped_gradient)
        if not onp.all(onp.isfinite(clipped_gradient_host)):
            raise FloatingPointError("stable gradient clipping produced non-finite values")
        if onp.any(gradient_host != 0.0) and not onp.any(clipped_gradient_host != 0.0):
            raise FloatingPointError("stable gradient clipping produced a zero gradient")
        updates, optimizer_state = optimizer.update(clipped_gradient, optimizer_state, q)
        q_next = project_q(optax.apply_updates(q, updates))
        if iteration == 0 and onp.array_equal(onp.asarray(q_next), onp.asarray(q)):
            raise FloatingPointError("optimizer produced no parameter update at the initial point")
        q = q_next

    (final_loss, final_aux), final_gradient = value_and_grad(q)
    jax.block_until_ready((final_loss, final_aux, final_gradient))
    final_diagnostics = diagnostics_fn(q, jax.random.PRNGKey(namespace.seed))
    jax.block_until_ready(final_diagnostics)
    rows.append(
        _row(
            namespace.n_iters,
            final_loss,
            final_aux,
            None,
            time.time() - start,
            final_diagnostics,
        )
    )
    if initial_diagnostics is None:
        initial_diagnostics = diagnostics_fn(initial_q(), jax.random.PRNGKey(namespace.seed))
        jax.block_until_ready(initial_diagnostics)

    seed_validation = []
    if not namespace.skip_seed_validation:
        for seed in namespace.validation_seeds:
            seed_validation.append(
                {
                    "seed": int(seed),
                    "initial": _evaluate_seed(diagnostics_fn, initial_q(), seed),
                    "final": _evaluate_seed(diagnostics_fn, q, seed),
                }
            )

    history = _history_arrays(rows)
    numpy_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    onp.savez(numpy_dir / "parameter_history.npz", **{key: history[key] for key in history if key != "gradient_q"})
    onp.savez(numpy_dir / "gradient_history.npz", gradient_q=history["gradient_q"], gradient_q_norm=history["gradient_q_norm"])
    onp.savez(
        numpy_dir / "final_state_summary.npz",
        soft_boundary=onp.asarray(final_diagnostics["soft_boundary"]),
        hard_boundary=onp.asarray(final_diagnostics["hard_boundary"]),
        soft_roi=onp.asarray(final_diagnostics["soft_roi"]),
        hard_roi=onp.asarray(final_diagnostics["hard_roi"]),
        orientation_ids=onp.asarray(final_diagnostics["orientation_ids"]),
    )
    _save_trend(figures_dir / "optimization_trend.png", rows)
    _save_boundary_figure(figures_dir / "boundary_comparison.png", target, initial_diagnostics, final_diagnostics, problem)
    _save_consistency_figure(figures_dir / "soft_hard_consistency.png", initial_diagnostics, final_diagnostics)
    if seed_validation:
        _save_seed_validation(figures_dir / "seed_validation.png", seed_validation)

    scales = onp.asarray(scales_from_q(q))
    parameters = parameters_from_q(q)
    initial_loss = rows[0]["soft_vgg_loss"]
    parameter_update_l2 = float(
        onp.linalg.norm(onp.asarray(scales, dtype=onp.float64) - 1.0)
    )
    report = {
        "pass": bool(
            onp.isfinite(float(final_loss))
            and onp.all(onp.isfinite(onp.asarray(final_gradient)))
            and parameter_update_l2 > 0.0
            and float(final_loss) < initial_loss
        ),
        "config": {
            "n_iters": namespace.n_iters,
            "n_steps": namespace.n_steps,
            "chunk": namespace.chunk,
            "lr": namespace.lr,
            "gradient_clip_norm": GRADIENT_CLIP_NORM,
            "seed": namespace.seed,
            "diagnostics_interval": namespace.diagnostics_interval,
            "boundary_beta": namespace.boundary_beta,
            "scale_min": MIN_SCALE,
            "scale_max": MAX_SCALE,
            "bbox": list(namespace.bbox),
            "loss": "vgg_soft_boundary_only",
            "boundary_st": False,
            "rate_scale_scan": False,
            **vgg_bridge.config_metadata(),
        },
        "base_parameters": {
            "m_g": BASE_PARAMETERS.m_g,
            "kappa_g": BASE_PARAMETERS.kappa_g,
            "rate_scale": BASE_PARAMETERS.rate_scale,
        },
        "initial": {
            "scales": [1.0, 1.0, 1.0],
            "rate_scale": BASE_PARAMETERS.rate_scale,
            "soft_vgg_loss": initial_loss,
        },
        "final": {
            "scales": _finite_list(scales),
            "m_g": float(parameters.m_g),
            "kappa_g": float(parameters.kappa_g),
            "rate_scale": float(parameters.rate_scale),
            "parameter_update_l2": parameter_update_l2,
            "soft_vgg_loss": float(final_loss),
            "diagnostics": _scalar_diagnostics(final_diagnostics),
        },
        "history": rows,
        "seed_validation": seed_validation,
        "outputs": {"numpy": str(numpy_dir), "figures": str(figures_dir)},
        "elapsed_seconds": time.time() - start,
    }
    with (reports_dir / "calibration.json").open("w") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
    with (reports_dir / "seed_validation.json").open("w") as stream:
        json.dump(seed_validation, stream, indent=2, sort_keys=True)
    with (reports_dir / "final_parameters.json").open("w") as stream:
        json.dump(
            {
                "m_g": float(parameters.m_g),
                "kappa_g": float(parameters.kappa_g),
                "rate_scale": float(parameters.rate_scale),
                "m_g_scale": float(scales[0]),
                "kappa_g_scale": float(scales[1]),
                "rate_scale_scale": float(scales[2]),
                "anisotropy_epsilon": 1.0,
                "boundary_type": "softmax_probability_tv",
                "boundary_beta": namespace.boundary_beta,
                "calibration_seed": namespace.seed,
            },
            stream,
            indent=2,
            sort_keys=True,
        )
    print(json.dumps(report["final"], indent=2), flush=True)
    print(f"saved {reports_dir / 'calibration.json'}", flush=True)
    if not report["pass"]:
        raise SystemExit(1)
    return report


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-iters", type=int, default=100)
    parser.add_argument("--n-steps", type=int, default=7500)
    parser.add_argument("--chunk", type=int, default=75)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--diagnostics-interval", type=int, default=DIAGNOSTICS_INTERVAL)
    parser.add_argument("--boundary-beta", type=float, default=50.0)
    parser.add_argument("--bbox", type=int, nargs=4, default=data_alignment.DEFAULT_BBOX)
    parser.add_argument("--vgg-device", choices=("cpu", "cuda", "mps", "auto"), default="cpu")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--validation-seeds", type=int, nargs="*", default=(1, 2, 3, 4))
    parser.add_argument("--skip-seed-validation", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
