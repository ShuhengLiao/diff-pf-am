"""Shared runner for isolated three-parameter single-ST VGG experiments."""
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
from src.pf.calibration.vgg_rate_objective import (
    MAX_SCALE,
    MIN_SCALE,
    SOLID_MASK_TAU,
    base_parameters,
    initial_q,
    make_objective,
    parameters_from_q,
    project_q,
    scales_from_q,
)
from src.pf.tasks.calibrate_vgg_soft_boundary import (
    _boundary_beta_at_iteration,
    _evaluate_seed,
    _finite_list,
    _require_overwrite,
    _save_boundary_figure,
    _save_seed_validation,
    _save_soft_experimental_figure,
    _scalar,
    _scalar_diagnostics,
)


BETA_SCHEDULE = ((0, 10.0), (50, 20.0), (100, 50.0), (150, 100.0))
DIAGNOSTICS_INTERVAL = 10


def clip_by_stable_l2_norm(values, max_norm):
    """Clip a vector by global L2 norm without overflow-prone squaring."""
    values = np.asarray(values)
    scale = np.max(np.abs(values))
    safe_scale = np.where(scale > 0.0, scale, np.asarray(1.0, values.dtype))
    scaled = values / safe_scale
    scaled_norm = np.sqrt(np.sum(scaled**2))
    safe_scaled_norm = np.where(
        scaled_norm > 0.0,
        scaled_norm,
        np.asarray(1.0, values.dtype),
    )
    clipped = scaled * (np.asarray(max_norm, values.dtype) / safe_scaled_norm)
    return np.where(scale * scaled_norm > max_norm, clipped, values)


def _host_l2_norm(values):
    if values is None:
        return None
    return float(onp.linalg.norm(onp.asarray(values, dtype=onp.float64)))


def _row(
    iteration,
    aux,
    raw_gradient,
    applied_gradient,
    elapsed,
    boundary_beta,
    diagnostics=None,
):
    raw_values = None if raw_gradient is None else _finite_list(raw_gradient)
    applied_values = (
        None if applied_gradient is None else _finite_list(applied_gradient)
    )
    row = {
        "iteration": int(iteration),
        "observation_mode": "soft_image",
        "total_loss": _scalar(aux["total_loss"]),
        "objective_vgg_loss": _scalar(aux["objective_vgg_loss"]),
        "soft_vgg_loss": _scalar(aux["objective_vgg_loss"]),
        "rate_penalty_loss": _scalar(aux["rate_penalty_loss"]),
        "m_g": _scalar(aux["m_g"]),
        "kappa_g": _scalar(aux["kappa_g"]),
        "rate_scale": _scalar(aux["rate_scale"]),
        "m_g_scale": _scalar(aux["m_g_scale"]),
        "kappa_g_scale": _scalar(aux["kappa_g_scale"]),
        "rate_scale_scale": _scalar(aux["rate_scale_scale"]),
        "soft_boundary_density": _scalar(aux["soft_boundary_density"]),
        "objective_boundary_density": _scalar(aux["objective_boundary_density"]),
        "hard_nucleus_fraction": _scalar(aux["hard_nucleus_fraction"]),
        "soft_nucleus_fraction": _scalar(aux["soft_nucleus_fraction"]),
        "melted_fraction": _scalar(aux["melted_fraction"]),
        "nucleus_coverage_of_melted_cells": _scalar(
            aux["nucleus_coverage_of_melted_cells"]
        ),
        "raw_gradient_q": raw_values,
        "applied_gradient_q": applied_values,
        "raw_grad_q_m": None if raw_values is None else raw_values[0],
        "raw_grad_q_kappa": None if raw_values is None else raw_values[1],
        "raw_grad_q_rate": None if raw_values is None else raw_values[2],
        "applied_grad_q_m": None if applied_values is None else applied_values[0],
        "applied_grad_q_kappa": None
        if applied_values is None
        else applied_values[1],
        "applied_grad_q_rate": None
        if applied_values is None
        else applied_values[2],
        "raw_gradient_q_norm": _host_l2_norm(raw_gradient),
        "applied_gradient_q_norm": _host_l2_norm(applied_gradient),
        "boundary_beta": float(boundary_beta),
        "elapsed_seconds": float(elapsed),
    }
    if diagnostics is not None:
        row.update(_scalar_diagnostics(diagnostics))
    return row


def _history_arrays(rows):
    scalar_keys = (
        "iteration",
        "total_loss",
        "objective_vgg_loss",
        "rate_penalty_loss",
        "m_g_scale",
        "kappa_g_scale",
        "rate_scale_scale",
        "m_g",
        "kappa_g",
        "rate_scale",
        "boundary_beta",
        "raw_gradient_q_norm",
        "applied_gradient_q_norm",
        "raw_grad_q_m",
        "raw_grad_q_kappa",
        "raw_grad_q_rate",
        "applied_grad_q_m",
        "applied_grad_q_kappa",
        "applied_grad_q_rate",
    )
    arrays = {
        key: onp.asarray(
            [onp.nan if row[key] is None else row[key] for row in rows],
            dtype=onp.float64,
        )
        for key in scalar_keys
    }
    for key in ("raw_gradient_q", "applied_gradient_q"):
        arrays[key] = onp.asarray(
            [
                [onp.nan, onp.nan, onp.nan]
                if row[key] is None
                else row[key]
                for row in rows
            ],
            dtype=onp.float64,
        )
    return arrays


def _save_trend(path, rows):
    iterations = onp.asarray([row["iteration"] for row in rows])
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    axes[0, 0].plot(
        iterations,
        [row["total_loss"] for row in rows],
        marker="o",
        label="total",
    )
    axes[0, 0].plot(
        iterations,
        [row["objective_vgg_loss"] for row in rows],
        label="VGG",
    )
    axes[0, 0].plot(
        iterations,
        [row["rate_penalty_loss"] for row in rows],
        label="rate penalty",
    )
    axes[0, 0].set_title("loss decomposition")
    axes[0, 0].legend()

    axes[0, 1].plot(iterations, [row["m_g_scale"] for row in rows], label="m_g")
    axes[0, 1].plot(
        iterations,
        [row["kappa_g_scale"] for row in rows],
        label="kappa_g",
    )
    axes[0, 1].plot(
        iterations,
        [row["rate_scale_scale"] for row in rows],
        label="rate_scale",
    )
    axes[0, 1].set_title("relative scales")
    axes[0, 1].legend()

    axes[0, 2].plot(
        iterations,
        [row["raw_gradient_q_norm"] for row in rows],
        label="raw",
    )
    axes[0, 2].plot(
        iterations,
        [row["applied_gradient_q_norm"] for row in rows],
        label="applied",
    )
    axes[0, 2].set_yscale("log")
    axes[0, 2].set_title("gradient norm")
    axes[0, 2].legend()

    axes[1, 0].plot(
        iterations,
        [row["soft_boundary_density"] for row in rows],
        label="soft boundary",
    )
    axes[1, 0].plot(
        iterations,
        [row.get("hard_boundary_density", onp.nan) for row in rows],
        label="hard boundary",
    )
    axes[1, 0].set_title("boundary density")
    axes[1, 0].legend()

    axes[1, 1].plot(
        iterations,
        [row["hard_nucleus_fraction"] for row in rows],
        label="hard nucleus",
    )
    axes[1, 1].plot(
        iterations,
        [row["soft_nucleus_fraction"] for row in rows],
        label="soft nucleus",
    )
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


def parse_args(
    default_out_dir,
    description,
    include_rate_penalty_weight=False,
):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--n-iters", type=int, default=300)
    parser.add_argument("--n-steps", type=int, default=7500)
    parser.add_argument("--chunk", type=int, default=75)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--diagnostics-interval",
        type=int,
        default=DIAGNOSTICS_INTERVAL,
    )
    parser.add_argument(
        "--bbox",
        type=int,
        nargs=4,
        default=data_alignment.DEFAULT_BBOX,
    )
    parser.add_argument(
        "--vgg-device",
        choices=("cpu", "cuda", "mps", "auto"),
        default="cpu",
    )
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument(
        "--validation-seeds",
        type=int,
        nargs="*",
        default=(1, 2, 3, 4),
    )
    parser.add_argument("--skip-seed-validation", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=default_out_dir)
    parser.add_argument("--overwrite", action="store_true")
    if include_rate_penalty_weight:
        parser.add_argument("--rate-penalty-weight", type=float, default=100.0)
    return parser.parse_args()


def run(
    namespace,
    initial_rate_scale,
    gradient_clip_norm=None,
    rate_penalty_weight=0.0,
):
    from src.pf.calibration.ambbench_case0 import build_case0_problem

    if namespace.n_iters < 1:
        raise ValueError("--n-iters must be positive")
    if namespace.diagnostics_interval < 1:
        raise ValueError("--diagnostics-interval must be positive")
    if initial_rate_scale <= 0.0:
        raise ValueError("initial_rate_scale must be positive")
    if gradient_clip_norm is not None and gradient_clip_norm <= 0.0:
        raise ValueError("gradient_clip_norm must be positive")
    if rate_penalty_weight < 0.0:
        raise ValueError("--rate-penalty-weight must be nonnegative")
    if gradient_clip_norm is not None and rate_penalty_weight != 0.0:
        raise ValueError("gradient clipping and rate penalty are separate experiments")

    strategy = (
        "global_l2_clip" if gradient_clip_norm is not None else "rate_penalty"
    )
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
    optimizer = optax.adam(namespace.lr)
    q = initial_q()
    optimizer_state = optimizer.init(q)
    functions = None
    value_and_grad = None
    diagnostics_fn = None
    current_boundary_beta = None
    rows = []
    initial_diagnostics = None
    start = time.time()

    for iteration in range(namespace.n_iters):
        boundary_beta = _boundary_beta_at_iteration(BETA_SCHEDULE, iteration)
        if boundary_beta != current_boundary_beta:
            if value_and_grad is not None:
                del value_and_grad, diagnostics_fn, functions
                jax.clear_caches()
            functions = make_objective(
                problem,
                vgg_bridge,
                target,
                initial_rate_scale=initial_rate_scale,
                rate_penalty_weight=rate_penalty_weight,
                seed=namespace.seed,
                boundary_beta=boundary_beta,
            )
            value_and_grad = jax.jit(
                jax.value_and_grad(functions["objective_with_aux"], has_aux=True)
            )
            diagnostics_fn = jax.jit(functions["diagnostics"])
            current_boundary_beta = boundary_beta
            print(
                f"boundary_beta_stage iteration={iteration:04d} "
                f"beta={boundary_beta:g}",
                flush=True,
            )

        (_, aux), raw_gradient = value_and_grad(q)
        jax.block_until_ready((aux, raw_gradient))
        if gradient_clip_norm is None:
            applied_gradient = raw_gradient
        else:
            applied_gradient = clip_by_stable_l2_norm(
                raw_gradient,
                gradient_clip_norm,
            )
        jax.block_until_ready(applied_gradient)
        raw_gradient_host = onp.asarray(raw_gradient)
        applied_gradient_host = onp.asarray(applied_gradient)

        diagnostics = None
        if iteration % namespace.diagnostics_interval == 0:
            diagnostics = diagnostics_fn(q, jax.random.PRNGKey(namespace.seed))
            jax.block_until_ready(diagnostics)
            if initial_diagnostics is None:
                initial_diagnostics = diagnostics
        row = _row(
            iteration,
            aux,
            raw_gradient_host,
            applied_gradient_host,
            time.time() - start,
            current_boundary_beta,
            diagnostics,
        )
        rows.append(row)
        print(
            f"iteration={iteration:04d} total={row['total_loss']:.8e} "
            f"vgg={row['objective_vgg_loss']:.8e} "
            f"penalty={row['rate_penalty_loss']:.8e} "
            f"m={row['m_g_scale']:.6g} k={row['kappa_g_scale']:.6g} "
            f"rate={row['rate_scale']:.6g} beta={current_boundary_beta:g} "
            f"raw_grad_norm={row['raw_gradient_q_norm']:.6g} "
            f"applied_grad_norm={row['applied_gradient_q_norm']:.6g}",
            flush=True,
        )
        if not onp.isfinite(row["total_loss"]) or not onp.all(
            onp.isfinite(raw_gradient_host)
        ):
            raise FloatingPointError("non-finite total loss or raw gradient")
        if not onp.all(onp.isfinite(applied_gradient_host)):
            raise FloatingPointError("non-finite applied gradient")
        if onp.any(raw_gradient_host != 0.0) and not onp.any(
            applied_gradient_host != 0.0
        ):
            raise FloatingPointError("gradient transform produced a zero gradient")

        updates, optimizer_state = optimizer.update(
            applied_gradient,
            optimizer_state,
            q,
        )
        q_next = project_q(optax.apply_updates(q, updates))
        if iteration == 0 and onp.array_equal(onp.asarray(q_next), onp.asarray(q)):
            raise FloatingPointError("optimizer produced no initial parameter update")
        q = q_next

    (_, final_aux), final_gradient = value_and_grad(q)
    jax.block_until_ready((final_aux, final_gradient))
    final_diagnostics = diagnostics_fn(q, jax.random.PRNGKey(namespace.seed))
    jax.block_until_ready(final_diagnostics)
    rows.append(
        _row(
            namespace.n_iters,
            final_aux,
            None,
            None,
            time.time() - start,
            current_boundary_beta,
            final_diagnostics,
        )
    )
    if initial_diagnostics is None:
        initial_diagnostics = diagnostics_fn(
            initial_q(),
            jax.random.PRNGKey(namespace.seed),
        )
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
    onp.savez(
        numpy_dir / "parameter_history.npz",
        **{
            key: value
            for key, value in history.items()
            if key not in ("raw_gradient_q", "applied_gradient_q")
        },
    )
    onp.savez(
        numpy_dir / "gradient_history.npz",
        raw_gradient_q=history["raw_gradient_q"],
        applied_gradient_q=history["applied_gradient_q"],
        raw_gradient_q_norm=history["raw_gradient_q_norm"],
        applied_gradient_q_norm=history["applied_gradient_q_norm"],
    )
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
    _save_boundary_figure(
        figures_dir / "boundary_comparison.png",
        target,
        initial_diagnostics,
        final_diagnostics,
        problem,
    )
    _save_soft_experimental_figure(
        figures_dir / "soft_experimental_alignment.png",
        target,
        initial_diagnostics,
        final_diagnostics,
    )
    if seed_validation:
        _save_seed_validation(figures_dir / "seed_validation.png", seed_validation)

    scales = onp.asarray(scales_from_q(q))
    parameters = parameters_from_q(q, initial_rate_scale)
    initial_total_loss = rows[0]["total_loss"]
    initial_vgg_loss = rows[0]["objective_vgg_loss"]
    parameter_update_l2 = float(
        onp.linalg.norm(onp.asarray(scales, dtype=onp.float64) - 1.0)
    )
    rate_history = onp.asarray([row["rate_scale"] for row in rows])
    operational_pass = bool(
        onp.isfinite(rows[-1]["total_loss"])
        and onp.all(onp.isfinite(onp.asarray(final_gradient)))
        and parameter_update_l2 > 0.0
    )
    base = base_parameters(initial_rate_scale)
    report = {
        "pass": operational_pass,
        "total_loss_improved": bool(rows[-1]["total_loss"] < initial_total_loss),
        "vgg_loss_improved": bool(
            rows[-1]["objective_vgg_loss"] < initial_vgg_loss
        ),
        "loss_comparable_across_history": False,
        "rate_decreased_from_initial": bool(
            parameters.rate_scale < initial_rate_scale
        ),
        "rate_monotonic_nonincreasing": bool(
            onp.all(onp.diff(rate_history) <= 0.0)
        ),
        "config": {
            "experiment_strategy": strategy,
            "n_iters": namespace.n_iters,
            "n_steps": namespace.n_steps,
            "chunk": namespace.chunk,
            "lr": namespace.lr,
            "gradient_clip_norm": gradient_clip_norm,
            "rate_penalty_weight": float(rate_penalty_weight),
            "rate_penalty_formula": (
                "weight * (rate_scale / initial_rate_scale)^2"
                if rate_penalty_weight != 0.0
                else None
            ),
            "rate_decrease_is_soft_only": bool(rate_penalty_weight != 0.0),
            "seed": namespace.seed,
            "diagnostics_interval": namespace.diagnostics_interval,
            "boundary_beta": current_boundary_beta,
            "boundary_beta_schedule": [
                {"start_iteration": start_iteration, "beta": beta}
                for start_iteration, beta in BETA_SCHEDULE
            ],
            "solid_only_boundary": True,
            "solid_mask_tau": SOLID_MASK_TAU,
            "solid_mask_gradient_detached": False,
            "scale_min": MIN_SCALE,
            "scale_max": MAX_SCALE,
            "bbox": list(namespace.bbox),
            "loss": "vgg_soft_boundary_plus_optional_rate_penalty",
            "observation_mode": "soft_image",
            "boundary_st": False,
            "nucleation_st": True,
            "optimized_parameters": ["m_g", "kappa_g", "rate_scale"],
            "fixed_parameters": {},
            **vgg_bridge.config_metadata(),
        },
        "base_parameters": {
            "m_g": base.m_g,
            "kappa_g": base.kappa_g,
            "rate_scale": base.rate_scale,
        },
        "initial": {
            "scales": [1.0, 1.0, 1.0],
            "rate_scale": float(initial_rate_scale),
            "total_loss": initial_total_loss,
            "objective_vgg_loss": initial_vgg_loss,
            "rate_penalty_loss": rows[0]["rate_penalty_loss"],
        },
        "final": {
            "scales": _finite_list(scales),
            "m_g": float(parameters.m_g),
            "kappa_g": float(parameters.kappa_g),
            "rate_scale": float(parameters.rate_scale),
            "parameter_update_l2": parameter_update_l2,
            "total_loss": rows[-1]["total_loss"],
            "objective_vgg_loss": rows[-1]["objective_vgg_loss"],
            "rate_penalty_loss": rows[-1]["rate_penalty_loss"],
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
                "rate_scale_optimized": True,
                "initial_rate_scale": float(initial_rate_scale),
                "experiment_strategy": strategy,
                "gradient_clip_norm": gradient_clip_norm,
                "rate_penalty_weight": float(rate_penalty_weight),
                "anisotropy_epsilon": 1.0,
                "boundary_type": "softmax_probability_tv_solid_only",
                "boundary_beta": current_boundary_beta,
                "boundary_beta_schedule": [
                    {"start_iteration": start_iteration, "beta": beta}
                    for start_iteration, beta in BETA_SCHEDULE
                ],
                "solid_only_boundary": True,
                "solid_mask_tau": SOLID_MASK_TAU,
                "solid_mask_gradient_detached": False,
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
