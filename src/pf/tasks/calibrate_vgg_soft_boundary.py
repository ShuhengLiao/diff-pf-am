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
    FIXED_RATE_SCALE,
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


def _boundary_beta_at_iteration(schedule, iteration):
    beta = schedule[0][1]
    for start, value in schedule[1:]:
        if iteration < start:
            break
        beta = value
    return beta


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


def _row(
    iteration,
    loss,
    aux,
    gradient,
    elapsed,
    observation_mode,
    diagnostics=None,
):
    gradient_values = None if gradient is None else _finite_list(gradient)
    row = {
        "iteration": int(iteration),
        "objective_vgg_loss": float(loss),
        "observation_mode": observation_mode,
        "m_g": _scalar(aux["m_g"]),
        "kappa_g": _scalar(aux["kappa_g"]),
        "rate_scale": _scalar(aux["rate_scale"]),
        "m_g_scale": _scalar(aux["m_g_scale"]),
        "kappa_g_scale": _scalar(aux["kappa_g_scale"]),
        "soft_boundary_density": _scalar(aux["soft_boundary_density"]),
        "objective_boundary_density": _scalar(aux["objective_boundary_density"]),
        "hard_nucleus_fraction": _scalar(aux["hard_nucleus_fraction"]),
        "soft_nucleus_fraction": _scalar(aux["soft_nucleus_fraction"]),
        "melted_fraction": _scalar(aux["melted_fraction"]),
        "nucleus_coverage_of_melted_cells": _scalar(
            aux["nucleus_coverage_of_melted_cells"]
        ),
        "gradient_q": gradient_values,
        "grad_q_m": None if gradient_values is None else gradient_values[0],
        "grad_q_kappa": None if gradient_values is None else gradient_values[1],
        "gradient_q_norm": None
        if gradient is None
        else float(onp.linalg.norm(onp.asarray(gradient, dtype=onp.float64))),
        "elapsed_seconds": float(elapsed),
    }
    if observation_mode == "soft_image":
        row["soft_vgg_loss"] = float(loss)
    else:
        row["image_st_vgg_loss"] = float(loss)
    if diagnostics is not None:
        row.update(_scalar_diagnostics(diagnostics))
    return row


def _history_arrays(rows):
    keys = (
        "iteration",
        "objective_vgg_loss",
        "m_g_scale",
        "kappa_g_scale",
        "m_g",
        "kappa_g",
        "rate_scale",
        "boundary_beta",
        "gradient_q_norm",
        "grad_q_m",
        "grad_q_kappa",
    )
    arrays = {}
    for key in keys:
        arrays[key] = onp.asarray(
            [onp.nan if row[key] is None else row[key] for row in rows], dtype=onp.float64
        )
    gradients = [
        [onp.nan, onp.nan]
        if row["gradient_q"] is None
        else row["gradient_q"]
        for row in rows
    ]
    arrays["gradient_q"] = onp.asarray(gradients, dtype=onp.float64)
    arrays["soft_vgg_loss"] = onp.asarray(
        [row.get("soft_vgg_loss", onp.nan) for row in rows], dtype=onp.float64
    )
    return arrays


def _save_trend(path, rows):
    iterations = onp.asarray([row["iteration"] for row in rows])
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    axes[0, 0].plot(iterations, [row["objective_vgg_loss"] for row in rows], marker="o")
    axes[0, 0].set_title(f"{rows[0]['observation_mode']} VGG objective")
    axes[0, 1].plot(iterations, [row["m_g_scale"] for row in rows], label="m_g")
    axes[0, 1].plot(iterations, [row["kappa_g_scale"] for row in rows], label="kappa_g")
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
    axes[1, 2].plot(
        iterations,
        [row.get("soft_experimental_mse", onp.nan) for row in rows],
    )
    axes[1, 2].set_title("soft-experimental MSE")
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
    orientation_rgb = onp.rot90(colors[ids], 2)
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


def _save_soft_experimental_figure(path, target, initial, final):
    experimental = onp.asarray(target["real_roi_np"])
    initial_soft = onp.asarray(initial["soft_roi"])
    final_soft = onp.asarray(final["soft_roi"])
    images = (
        experimental,
        initial_soft,
        final_soft,
        initial_soft - experimental,
        final_soft - experimental,
        onp.abs(final_soft - experimental),
    )
    titles = (
        "experimental boundary",
        "initial soft boundary",
        "final soft boundary",
        "initial soft - experimental",
        "final soft - experimental",
        "final absolute error",
    )
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for axis, title, image in zip(axes.flat, titles, images):
        axis.imshow(
            image,
            origin="upper",
            cmap="coolwarm" if " - " in title else "gray",
            vmin=-1.0 if " - " in title else 0.0,
            vmax=1.0,
        )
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


def run(
    namespace,
    image_st=False,
    boundary_beta_schedule=None,
    solid_only=False,
    solid_mask_tau=2.5e-4,
    detach_solid_mask_gradient=False,
    hard_forward_solid_only=True,
):
    from src.pf.calibration.ambbench_case0 import build_case0_problem

    if namespace.n_iters < 1:
        raise ValueError("--n-iters must be positive")
    if namespace.diagnostics_interval < 1:
        raise ValueError("--diagnostics-interval must be positive")
    if boundary_beta_schedule is None:
        boundary_beta_schedule = ((0, namespace.boundary_beta),)
    boundary_beta_schedule = tuple(
        (int(start), float(beta)) for start, beta in boundary_beta_schedule
    )
    if not boundary_beta_schedule or boundary_beta_schedule[0][0] != 0:
        raise ValueError("boundary beta schedule must start at iteration 0")
    if any(
        right[0] <= left[0]
        for left, right in zip(boundary_beta_schedule, boundary_beta_schedule[1:])
    ):
        raise ValueError("boundary beta schedule starts must be strictly increasing")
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
        figures_dir / "soft_experimental_alignment.png",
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
    functions = None
    value_and_grad = None
    diagnostics_fn = None
    current_boundary_beta = None
    observation_mode = "image_st" if image_st else "soft_image"
    optimizer = optax.adam(namespace.lr)
    q = initial_q()
    optimizer_state = optimizer.init(q)
    rows = []
    initial_diagnostics = None
    start = time.time()

    for iteration in range(namespace.n_iters):
        boundary_beta = _boundary_beta_at_iteration(
            boundary_beta_schedule, iteration
        )
        if boundary_beta != current_boundary_beta:
            if value_and_grad is not None:
                del value_and_grad, diagnostics_fn, functions
                jax.clear_caches()
            functions = make_objective(
                problem,
                vgg_bridge,
                target,
                seed=namespace.seed,
                boundary_beta=boundary_beta,
                image_st=image_st,
                solid_only=solid_only,
                solid_mask_tau=solid_mask_tau,
                detach_solid_mask_gradient=detach_solid_mask_gradient,
                hard_forward_solid_only=hard_forward_solid_only,
            )
            value_and_grad = jax.jit(
                jax.value_and_grad(
                    functions["objective_with_aux"], has_aux=True
                )
            )
            diagnostics_fn = jax.jit(functions["diagnostics"])
            current_boundary_beta = boundary_beta
            print(
                f"boundary_beta_stage iteration={iteration:04d} "
                f"beta={boundary_beta:g}",
                flush=True,
            )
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
            observation_mode,
            diagnostics,
        )
        row["boundary_beta"] = current_boundary_beta
        rows.append(row)
        print(
            f"iteration={iteration:04d} loss={float(loss):.8e} "
            f"m={row['m_g_scale']:.6g} k={row['kappa_g_scale']:.6g} "
            f"rate={row['rate_scale']:.6g} beta={current_boundary_beta:g} "
            f"grad_norm={row['gradient_q_norm']:.6g}",
            flush=True,
        )
        if not onp.isfinite(float(loss)) or not onp.all(onp.isfinite(gradient_host)):
            raise FloatingPointError("non-finite VGG loss or gradient")
        updates, optimizer_state = optimizer.update(gradient, optimizer_state, q)
        q_next = project_q(optax.apply_updates(q, updates))
        if iteration == 0 and onp.array_equal(onp.asarray(q_next), onp.asarray(q)):
            raise FloatingPointError("optimizer produced no parameter update at the initial point")
        q = q_next

    (final_loss, final_aux), final_gradient = value_and_grad(q)
    jax.block_until_ready((final_loss, final_aux, final_gradient))
    final_diagnostics = diagnostics_fn(q, jax.random.PRNGKey(namespace.seed))
    jax.block_until_ready(final_diagnostics)
    final_row = _row(
        namespace.n_iters,
        final_loss,
        final_aux,
        None,
        time.time() - start,
        observation_mode,
        final_diagnostics,
    )
    final_row["boundary_beta"] = current_boundary_beta
    rows.append(final_row)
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
        experimental_roi=onp.asarray(target["real_roi_np"]),
        soft_experimental_error=(
            onp.asarray(final_diagnostics["soft_roi"])
            - onp.asarray(target["real_roi_np"])
        ),
        orientation_ids=onp.asarray(final_diagnostics["orientation_ids"]),
    )
    _save_trend(figures_dir / "optimization_trend.png", rows)
    _save_boundary_figure(figures_dir / "boundary_comparison.png", target, initial_diagnostics, final_diagnostics, problem)
    _save_soft_experimental_figure(
        figures_dir / "soft_experimental_alignment.png",
        target,
        initial_diagnostics,
        final_diagnostics,
    )
    if seed_validation:
        _save_seed_validation(figures_dir / "seed_validation.png", seed_validation)

    scales = onp.asarray(scales_from_q(q))
    parameters = parameters_from_q(q)
    initial_loss = rows[0]["objective_vgg_loss"]
    parameter_update_l2 = float(
        onp.linalg.norm(onp.asarray(scales, dtype=onp.float64) - 1.0)
    )
    optimization_improved = bool(float(final_loss) < initial_loss)
    beta_changes_during_optimization = len(
        {beta for _, beta in boundary_beta_schedule}
    ) > 1
    operational_pass = bool(
        onp.isfinite(float(final_loss))
        and onp.all(onp.isfinite(onp.asarray(final_gradient)))
        and parameter_update_l2 > 0.0
    )
    report = {
        "pass": bool(
            operational_pass
            and (optimization_improved or image_st or beta_changes_during_optimization)
        ),
        "optimization_improved": optimization_improved,
        "loss_comparable_across_history": not beta_changes_during_optimization,
        "config": {
            "n_iters": namespace.n_iters,
            "n_steps": namespace.n_steps,
            "chunk": namespace.chunk,
            "lr": namespace.lr,
            "gradient_clip_norm": None,
            "seed": namespace.seed,
            "diagnostics_interval": namespace.diagnostics_interval,
            "boundary_beta": current_boundary_beta,
            "boundary_beta_schedule": [
                {"start_iteration": start, "beta": beta}
                for start, beta in boundary_beta_schedule
            ],
            "solid_only_boundary": bool(solid_only),
            "solid_mask_tau": float(solid_mask_tau) if solid_only else None,
            "solid_mask_gradient_detached": bool(
                solid_only and detach_solid_mask_gradient
            ),
            "hard_forward_solid_only": bool(
                image_st and solid_only and hard_forward_solid_only
            ),
            "scale_min": MIN_SCALE,
            "scale_max": MAX_SCALE,
            "bbox": list(namespace.bbox),
            "loss": (
                "vgg_image_st_boundary_vs_experimental"
                if image_st
                else "vgg_soft_boundary_vs_experimental"
            ),
            "observation_mode": observation_mode,
            "boundary_st": bool(image_st),
            "image_st": {
                "forward_boundary": "hard_argmax_solid_only"
                if image_st and solid_only and hard_forward_solid_only
                else "hard_argmax"
                if image_st
                else "softmax_probability_tv",
                "backward_boundary_jacobian": (
                    f"softmax_probability_tv_beta_{current_boundary_beta:g}"
                )
                if image_st
                else "same_as_forward",
            },
            "rate_scale_scan": False,
            "optimized_parameters": ["m_g", "kappa_g"],
            "fixed_parameters": {"rate_scale": FIXED_RATE_SCALE},
            **vgg_bridge.config_metadata(),
        },
        "base_parameters": {
            "m_g": BASE_PARAMETERS.m_g,
            "kappa_g": BASE_PARAMETERS.kappa_g,
            "rate_scale": BASE_PARAMETERS.rate_scale,
        },
        "initial": {
            "scales": [1.0, 1.0],
            "rate_scale": FIXED_RATE_SCALE,
            "objective_vgg_loss": initial_loss,
        },
        "final": {
            "scales": _finite_list(scales),
            "m_g": float(parameters.m_g),
            "kappa_g": float(parameters.kappa_g),
            "rate_scale": float(parameters.rate_scale),
            "parameter_update_l2": parameter_update_l2,
            "objective_vgg_loss": float(final_loss),
            "diagnostics": _scalar_diagnostics(final_diagnostics),
        },
        "history": rows,
        "seed_validation": seed_validation,
        "outputs": {"numpy": str(numpy_dir), "figures": str(figures_dir)},
        "elapsed_seconds": time.time() - start,
    }
    if image_st:
        report["initial"]["image_st_vgg_loss"] = initial_loss
        report["final"]["image_st_vgg_loss"] = float(final_loss)
    else:
        report["initial"]["soft_vgg_loss"] = initial_loss
        report["final"]["soft_vgg_loss"] = float(final_loss)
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
                "rate_scale_optimized": False,
                "anisotropy_epsilon": 1.0,
                "boundary_type": (
                    "hard_argmax_solid_only_forward_softmax_tv_solid_only_backward"
                    if image_st and solid_only and hard_forward_solid_only
                    else "hard_argmax_forward_softmax_tv_solid_only_backward"
                    if image_st and solid_only
                    else "hard_argmax_forward_softmax_tv_backward"
                    if image_st
                    else "softmax_probability_tv_solid_only"
                    if solid_only
                    else "softmax_probability_tv"
                ),
                "boundary_beta": current_boundary_beta,
                "boundary_beta_schedule": [
                    {"start_iteration": start, "beta": beta}
                    for start, beta in boundary_beta_schedule
                ],
                "solid_only_boundary": bool(solid_only),
                "solid_mask_tau": float(solid_mask_tau) if solid_only else None,
                "solid_mask_gradient_detached": bool(
                    solid_only and detach_solid_mask_gradient
                ),
                "hard_forward_solid_only": bool(
                    image_st and solid_only and hard_forward_solid_only
                ),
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


def parse_args(
    default_out_dir=DEFAULT_OUT_DIR,
    description=__doc__,
    include_solid_mask_mode=False,
):
    parser = argparse.ArgumentParser(description=description)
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
    parser.add_argument("--out-dir", type=Path, default=default_out_dir)
    parser.add_argument("--overwrite", action="store_true")
    if include_solid_mask_mode:
        parser.add_argument(
            "--solid-mask-mode",
            choices=("solid", "none"),
            default="solid",
            help="use the solid-only boundary mask or the original unmasked boundary",
        )
    return parser.parse_args()


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
