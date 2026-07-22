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

from src.pf.calibration import boundary, data_alignment, vgg_bridge
from src.pf.calibration.vgg_rate_anisotropy_objective import (
    ANISOTROPY_EPSILON_INITIAL,
    ANISOTROPY_EPSILON_MAX,
    ANISOTROPY_EPSILON_MIN,
    initial_q as anisotropy_initial_q,
    make_objective as make_anisotropy_objective,
    parameters_from_q as anisotropy_parameters_from_q,
    project_q as project_anisotropy_q,
    scales_from_q as anisotropy_scales_from_q,
)
from src.pf.calibration.vgg_rate_objective import (
    MAX_SCALE,
    MIN_SCALE,
    OBSERVED_MAX_VGG_RATE_GRADIENT,
    RATE_INITIAL,
    RATE_LOWER_BOUND,
    RATE_UPPER_BOUND,
    SOLID_MASK_TAU,
    base_parameters,
    calibrated_penalty_weight,
    initial_q,
    interval_initial_q,
    interval_parameters_from_q,
    interval_scales_from_q,
    make_objective,
    make_interval_objective,
    parameters_from_q,
    project_interval_q,
    project_q,
    scales_from_q,
)
from src.pf.calibration.vgg_soft_objective import align_boundary
from src.pf.tasks.analyze_vgg_boundary_statistics import analyze_and_save
from src.pf.tasks.calibrate_vgg_soft_boundary import (
    _boundary_beta_at_iteration,
    _evaluate_seed,
    _finite_list,
    _require_overwrite,
    _save_seed_validation,
    _scalar,
    _scalar_diagnostics,
)


BETA_SCHEDULE = ((0, 10.0), (50, 20.0), (100, 50.0), (150, 100.0))
DIAGNOSTICS_INTERVAL = 10
PENALTY_PROBE_RELATIVES = (0.0, 0.25, 0.5, 0.75, 1.0)
PENALTY_SAFETY_FACTOR = 10.0
CONVERGENCE_TAIL_LENGTH = 100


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
        "anisotropy_epsilon": _scalar(
            aux.get("anisotropy_epsilon", onp.nan)
        ),
        "m_g_scale": _scalar(aux["m_g_scale"]),
        "kappa_g_scale": _scalar(aux["kappa_g_scale"]),
        "rate_scale_scale": _scalar(aux["rate_scale_scale"]),
        "anisotropy_epsilon_scale": _scalar(
            aux.get("anisotropy_epsilon_scale", onp.nan)
        ),
        "rate_relative": _scalar(aux.get("rate_relative", onp.nan)),
        "constraint_violation": _scalar(
            aux.get("constraint_violation", 0.0)
        ),
        "lower_constraint_violation": _scalar(
            aux.get("lower_constraint_violation", 0.0)
        ),
        "upper_constraint_violation": _scalar(
            aux.get("upper_constraint_violation", 0.0)
        ),
        "rate_penalty_weight": _scalar(
            aux.get("rate_penalty_weight", 0.0)
        ),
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
        "raw_grad_q_epsilon": (
            None if raw_values is None or len(raw_values) < 4 else raw_values[3]
        ),
        "applied_grad_q_m": None if applied_values is None else applied_values[0],
        "applied_grad_q_kappa": None
        if applied_values is None
        else applied_values[1],
        "applied_grad_q_rate": None
        if applied_values is None
        else applied_values[2],
        "applied_grad_q_epsilon": (
            None
            if applied_values is None or len(applied_values) < 4
            else applied_values[3]
        ),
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
        "anisotropy_epsilon_scale",
        "rate_relative",
        "constraint_violation",
        "lower_constraint_violation",
        "upper_constraint_violation",
        "rate_penalty_weight",
        "m_g",
        "kappa_g",
        "rate_scale",
        "anisotropy_epsilon",
        "boundary_beta",
        "raw_gradient_q_norm",
        "applied_gradient_q_norm",
        "raw_grad_q_m",
        "raw_grad_q_kappa",
        "raw_grad_q_rate",
        "raw_grad_q_epsilon",
        "applied_grad_q_m",
        "applied_grad_q_kappa",
        "applied_grad_q_rate",
        "applied_grad_q_epsilon",
    )
    arrays = {
        key: onp.asarray(
            [onp.nan if row[key] is None else row[key] for row in rows],
            dtype=onp.float64,
        )
        for key in scalar_keys
    }
    for key in ("raw_gradient_q", "applied_gradient_q"):
        gradient_size = max(
            len(row[key]) for row in rows if row[key] is not None
        )
        arrays[key] = onp.asarray(
            [
                [onp.nan] * gradient_size
                if row[key] is None
                else row[key]
                for row in rows
            ],
            dtype=onp.float64,
        )
    return arrays


def _save_trend(path, rows):
    iterations = onp.asarray([row["iteration"] for row in rows])
    iteration_start = int(iterations[0])
    iteration_end = int(iterations[-1])
    iteration_ticks = onp.unique(
        onp.rint(
            onp.linspace(
                iteration_start,
                iteration_end,
                min(5, iteration_end - iteration_start + 1),
            )
        ).astype(onp.int64)
    )
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    total_line = axes[0].plot(
        iterations,
        [row["total_loss"] for row in rows],
        marker="o",
        label="total",
    )[0]
    vgg_line = axes[0].plot(
        iterations,
        [row["objective_vgg_loss"] for row in rows],
        label="VGG",
    )[0]
    penalty_axis = axes[0].twinx()
    penalty_line = penalty_axis.plot(
        iterations,
        [row["rate_penalty_loss"] for row in rows],
        color="tab:green",
        label="rate penalty",
    )[0]
    axes[0].set_title("loss decomposition")
    axes[0].set_ylabel("total / VGG loss")
    penalty_axis.set_ylabel("rate penalty loss", color="tab:green")
    penalty_axis.tick_params(axis="y", colors="tab:green")
    axes[0].legend(
        [total_line, vgg_line, penalty_line],
        ["total", "VGG", "rate penalty"],
    )

    axes[1].plot(iterations, [row["m_g_scale"] for row in rows], label="m_g")
    axes[1].plot(
        iterations,
        [row["kappa_g_scale"] for row in rows],
        label="kappa_g",
    )
    axes[1].plot(
        iterations,
        [row["rate_scale_scale"] for row in rows],
        label="rate_scale",
    )
    epsilon_scales = onp.asarray(
        [row["anisotropy_epsilon_scale"] for row in rows]
    )
    if onp.isfinite(epsilon_scales).any():
        axes[1].plot(
            iterations,
            epsilon_scales,
            label="anisotropy_epsilon",
        )
    axes[1].set_title("relative scales")
    axes[1].legend()

    axes[2].plot(
        iterations,
        [row["raw_gradient_q_norm"] for row in rows],
        label="raw",
    )
    axes[2].plot(
        iterations,
        [row["applied_gradient_q_norm"] for row in rows],
        label="applied",
    )
    axes[2].set_yscale("log")
    axes[2].set_title("gradient norm")
    axes[2].legend()

    for axis in axes:
        axis.grid(alpha=0.25)
        axis.set_xlabel("iteration")
        axis.set_xlim(iteration_start, iteration_end)
        axis.set_xticks(iteration_ticks)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _save_boundary_figure(
    path,
    target,
    state,
    problem,
    state_label,
    solid_only_boundary=True,
    boundary_renderer=boundary.TWO_SIDED_RENDERER,
):
    experimental_boundary = onp.asarray(target["real_roi_np"])
    soft_boundary = onp.asarray(state["soft_roi"])
    orientation_ids = onp.asarray(state["orientation_ids"])
    hard_boundary_unmasked = align_boundary(
        boundary.hard_boundary_from_ids(
            orientation_ids,
            boundary_renderer=boundary_renderer,
        ),
        target,
        "nearest",
    )

    # ``unique_oris_rgb`` stores IPF colors for x/y/z directions; use IPF-z.
    colors = onp.asarray(problem["poly"].unique_oris_rgb)[2]
    if colors.max() > 1.0:
        colors = colors / 255.0
    ebsd = onp.rot90(colors[orientation_ids], 2)

    images = (
        experimental_boundary,
        soft_boundary,
        onp.asarray(hard_boundary_unmasked),
        ebsd,
    )
    titles = (
        "experimental boundary",
        (
            f"{state_label} soft (solid mask, {boundary_renderer})"
            if solid_only_boundary
            else f"{state_label} soft (no solid mask, {boundary_renderer})"
        ),
        f"{state_label} hard (no solid mask, {boundary_renderer})",
        f"{state_label} EBSD (IPF-z)",
    )
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for axis, title, image in zip(axes, titles, images):
        axis.imshow(image, origin="upper", cmap="gray", vmin=0.0, vmax=1.0)
        axis.set_title(title, fontsize=14)
        axis.set_xticks([])
        axis.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _calibrate_interval_penalty(
    problem,
    bridge,
    target,
    seed,
    solid_only_boundary=True,
    boundary_renderer=boundary.TWO_SIDED_RENDERER,
):
    """Probe VGG-only rate gradients and return one fixed ReLU wall slope."""
    probe_rows = []
    rate_gradients = []
    for _, boundary_beta in BETA_SCHEDULE:
        functions = make_interval_objective(
            problem,
            bridge,
            target,
            rate_penalty_weight=0.0,
            seed=seed,
            boundary_beta=boundary_beta,
            solid_only=solid_only_boundary,
            boundary_renderer=boundary_renderer,
        )
        value_and_grad = jax.jit(
            jax.value_and_grad(functions["objective_with_aux"], has_aux=True)
        )
        for rate_relative in PENALTY_PROBE_RELATIVES:
            q = interval_initial_q().at[2].set(rate_relative)
            (_, aux), gradient = value_and_grad(q)
            jax.block_until_ready((aux, gradient))
            row = {
                "boundary_beta": float(boundary_beta),
                "rate_relative": float(rate_relative),
                "rate_scale": _scalar(aux["rate_scale"]),
                "vgg_loss": _scalar(aux["objective_vgg_loss"]),
                "vgg_gradient_rate_relative": _scalar(gradient[2]),
            }
            probe_rows.append(row)
            rate_gradients.append(row["vgg_gradient_rate_relative"])
            print(
                "penalty_probe "
                f"beta={boundary_beta:g} rho={rate_relative:.2f} "
                f"rate={row['rate_scale']:.6g} "
                f"vgg={row['vgg_loss']:.8e} "
                f"grad_rho={row['vgg_gradient_rate_relative']:.8e}",
                flush=True,
            )
        del value_and_grad, functions
        jax.clear_caches()
    weight = float(
        calibrated_penalty_weight(
            np.asarray(rate_gradients),
            PENALTY_SAFETY_FACTOR,
        )
    )
    print(
        f"calibrated_rate_penalty_weight={weight:.8e} "
        f"safety_factor={PENALTY_SAFETY_FACTOR:g}",
        flush=True,
    )
    return weight, probe_rows


def _linear_summary(iterations, values):
    iterations = onp.asarray(iterations, dtype=onp.float64)
    values = onp.asarray(values, dtype=onp.float64)
    slope, intercept = onp.polyfit(iterations, values, 1)
    return {
        "slope_per_iteration": float(slope),
        "intercept": float(intercept),
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "span": float(values.max() - values.min()),
        "first": float(values[0]),
        "final": float(values[-1]),
    }


def _convergence_diagnostics(rows, tail_length=CONVERGENCE_TAIL_LENGTH):
    tail = rows[-min(len(rows), tail_length) :]
    iterations = [row["iteration"] for row in tail]
    vgg_values = onp.asarray([row["objective_vgg_loss"] for row in rows])
    total_values = onp.asarray([row["total_loss"] for row in rows])
    relative_values = onp.asarray([row["rate_relative"] for row in rows])
    violation_values = onp.asarray(
        [row["constraint_violation"] for row in rows]
    )
    tail_m_log = onp.log([row["m_g_scale"] for row in tail])
    tail_k_log = onp.log([row["kappa_g_scale"] for row in tail])
    tail_relative = onp.asarray([row["rate_relative"] for row in tail])
    tail_epsilon = onp.asarray(
        [row["anisotropy_epsilon"] for row in tail],
        dtype=onp.float64,
    )
    parameter_spans = {
        "log_m_g_scale": float(tail_m_log.max() - tail_m_log.min()),
        "log_kappa_g_scale": float(tail_k_log.max() - tail_k_log.min()),
        "rate_relative": float(tail_relative.max() - tail_relative.min()),
    }
    if onp.isfinite(tail_epsilon).all():
        tail_epsilon_log = onp.log(tail_epsilon)
        parameter_spans["log_anisotropy_epsilon"] = float(
            tail_epsilon_log.max() - tail_epsilon_log.min()
        )
    best_vgg_index = int(vgg_values.argmin())
    best_total_index = int(total_values.argmin())
    return {
        "tail_length": len(tail),
        "tail_start_iteration": int(iterations[0]),
        "tail_end_iteration": int(iterations[-1]),
        "tail_vgg_loss": _linear_summary(
            iterations,
            [row["objective_vgg_loss"] for row in tail],
        ),
        "tail_total_loss": _linear_summary(
            iterations,
            [row["total_loss"] for row in tail],
        ),
        "tail_parameter_spans": parameter_spans,
        "best_vgg": {
            "iteration": int(rows[best_vgg_index]["iteration"]),
            "loss": float(vgg_values[best_vgg_index]),
            "final_minus_best": float(vgg_values[-1] - vgg_values[best_vgg_index]),
        },
        "best_total": {
            "iteration": int(rows[best_total_index]["iteration"]),
            "loss": float(total_values[best_total_index]),
            "final_minus_best": float(
                total_values[-1] - total_values[best_total_index]
            ),
        },
        "constraint": {
            "violating_evaluations": int(onp.count_nonzero(violation_values > 0.0)),
            "maximum_relative_violation": float(violation_values.max()),
            "minimum_rate_relative": float(relative_values.min()),
            "maximum_rate_relative": float(relative_values.max()),
            "minimum_rate_scale": float(
                min(row["rate_scale"] for row in rows)
            ),
            "maximum_rate_scale": float(
                max(row["rate_scale"] for row in rows)
            ),
        },
    }


def parse_args(
    default_out_dir,
    description,
    include_rate_penalty_weight=False,
    default_n_iters=300,
):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--n-iters", type=int, default=default_n_iters)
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
    interval_penalty=False,
    fixed_interval_penalty_weight=None,
    solid_only_boundary=True,
    optimize_anisotropy_epsilon=False,
    boundary_renderer=boundary.TWO_SIDED_RENDERER,
):
    from src.pf.calibration.ambbench_case0 import build_case0_problem

    if namespace.n_iters < 1:
        raise ValueError("--n-iters must be positive")
    if namespace.diagnostics_interval < 1:
        raise ValueError("--diagnostics-interval must be positive")
    if boundary_renderer not in boundary.BOUNDARY_RENDERERS:
        raise ValueError(
            f"unknown boundary renderer {boundary_renderer!r}; expected one of "
            f"{boundary.BOUNDARY_RENDERERS}"
        )
    if initial_rate_scale <= 0.0:
        raise ValueError("initial_rate_scale must be positive")
    if gradient_clip_norm is not None and gradient_clip_norm <= 0.0:
        raise ValueError("gradient_clip_norm must be positive")
    if rate_penalty_weight < 0.0:
        raise ValueError("--rate-penalty-weight must be nonnegative")
    if gradient_clip_norm is not None and rate_penalty_weight != 0.0:
        raise ValueError("gradient clipping and rate penalty are separate experiments")
    if interval_penalty and gradient_clip_norm is not None:
        raise ValueError("interval penalty does not use gradient clipping")
    if interval_penalty and rate_penalty_weight != 0.0:
        raise ValueError("interval penalty weight is calibrated automatically")
    if fixed_interval_penalty_weight is not None:
        if not interval_penalty:
            raise ValueError("fixed interval penalty weight requires interval penalty")
        if fixed_interval_penalty_weight <= 0.0:
            raise ValueError("fixed interval penalty weight must be positive")
    if interval_penalty and initial_rate_scale != RATE_INITIAL:
        raise ValueError(f"interval penalty requires initial_rate_scale={RATE_INITIAL}")
    if optimize_anisotropy_epsilon and not interval_penalty:
        raise ValueError("anisotropy optimization requires the interval penalty")
    if optimize_anisotropy_epsilon and fixed_interval_penalty_weight is None:
        raise ValueError("anisotropy optimization requires a fixed interval penalty")

    if optimize_anisotropy_epsilon:
        strategy = "interval_relu_penalty_with_anisotropy"
    elif interval_penalty:
        strategy = "interval_relu_penalty"
    elif gradient_clip_norm is not None:
        strategy = "global_l2_clip"
    else:
        strategy = "normalized_square_rate_penalty"
    out_dir = namespace.out_dir
    reports_dir = out_dir / "reports"
    numpy_dir = out_dir / "numpy"
    figures_dir = out_dir / "figures"
    expected_outputs = (
        numpy_dir / "parameter_history.npz",
        numpy_dir / "gradient_history.npz",
        numpy_dir / "best_state_summary.npz",
        numpy_dir / "final_state_summary.npz",
        numpy_dir / "boundary_statistics_best_final.npz",
        numpy_dir / "penalty_probe.npz",
        reports_dir / "calibration.json",
        reports_dir / "seed_validation.json",
        reports_dir / "final_parameters.json",
        reports_dir / "boundary_statistics_best_final.json",
        figures_dir / "optimization_trend.png",
        figures_dir / "boundary_comparison_best.png",
        figures_dir / "boundary_comparison_final.png",
        figures_dir / "boundary_cld_best_final.png",
        figures_dir / "boundary_agi_best_final.png",
        figures_dir / "mean_softmax_agi_best_final.png",
        figures_dir / "boundary_orientation_best_final.png",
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
    penalty_probe = []
    if interval_penalty:
        if fixed_interval_penalty_weight is None:
            rate_penalty_weight, penalty_probe = _calibrate_interval_penalty(
                problem,
                vgg_bridge,
                target,
                namespace.seed,
                solid_only_boundary=solid_only_boundary,
                boundary_renderer=boundary_renderer,
            )
        else:
            rate_penalty_weight = float(fixed_interval_penalty_weight)
            print(
                f"fixed_rate_penalty_weight={rate_penalty_weight:.8e} "
                f"observed_max_abs_vgg_grad_rho="
                f"{OBSERVED_MAX_VGG_RATE_GRADIENT:.8e}",
                flush=True,
            )
    optimizer = optax.adam(namespace.lr)
    if optimize_anisotropy_epsilon:
        q_initializer = anisotropy_initial_q
        parameterize = anisotropy_parameters_from_q
        scale_values = anisotropy_scales_from_q
        project_values = project_anisotropy_q
        objective_builder = make_anisotropy_objective
    else:
        q_initializer = interval_initial_q if interval_penalty else initial_q
        parameterize = (
            interval_parameters_from_q
            if interval_penalty
            else lambda values: parameters_from_q(values, initial_rate_scale)
        )
        scale_values = interval_scales_from_q if interval_penalty else scales_from_q
        project_values = project_interval_q if interval_penalty else project_q
        objective_builder = (
            make_interval_objective if interval_penalty else make_objective
        )
    q = q_initializer()
    optimizer_state = optimizer.init(q)
    functions = None
    value_and_grad = None
    diagnostics_fn = None
    current_boundary_beta = None
    rows = []
    initial_diagnostics = None
    best_q = None
    best_iteration = None
    best_boundary_beta = None
    best_total_loss = onp.inf
    start = time.time()

    for iteration in range(namespace.n_iters):
        boundary_beta = _boundary_beta_at_iteration(BETA_SCHEDULE, iteration)
        if boundary_beta != current_boundary_beta:
            if value_and_grad is not None:
                del value_and_grad, diagnostics_fn, functions
                jax.clear_caches()
            objective_kwargs = {
                "rate_penalty_weight": rate_penalty_weight,
                "seed": namespace.seed,
                "boundary_beta": boundary_beta,
                "solid_only": solid_only_boundary,
                "boundary_renderer": boundary_renderer,
            }
            if not interval_penalty:
                objective_kwargs["initial_rate_scale"] = initial_rate_scale
            functions = objective_builder(
                problem,
                vgg_bridge,
                target,
                **objective_kwargs,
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
        epsilon_text = (
            f"epsilon={row['anisotropy_epsilon']:.6g} "
            if onp.isfinite(row["anisotropy_epsilon"])
            else ""
        )
        print(
            f"iteration={iteration:04d} total={row['total_loss']:.8e} "
            f"vgg={row['objective_vgg_loss']:.8e} "
            f"penalty={row['rate_penalty_loss']:.8e} "
            f"m={row['m_g_scale']:.6g} k={row['kappa_g_scale']:.6g} "
            f"rate={row['rate_scale']:.6g} "
            f"rho={row['rate_relative']:.6g} "
            f"{epsilon_text}"
            f"violation={row['constraint_violation']:.6g} "
            f"beta={current_boundary_beta:g} "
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
        if row["total_loss"] < best_total_loss:
            best_q = onp.asarray(q).copy()
            best_iteration = iteration
            best_boundary_beta = current_boundary_beta
            best_total_loss = row["total_loss"]

        updates, optimizer_state = optimizer.update(
            applied_gradient,
            optimizer_state,
            q,
        )
        q_next = project_values(optax.apply_updates(q, updates))
        if iteration == 0 and onp.array_equal(onp.asarray(q_next), onp.asarray(q)):
            raise FloatingPointError("optimizer produced no initial parameter update")
        q = q_next

    (_, final_aux), final_gradient = value_and_grad(q)
    jax.block_until_ready((final_aux, final_gradient))
    final_diagnostics = diagnostics_fn(q, jax.random.PRNGKey(namespace.seed))
    jax.block_until_ready(final_diagnostics)
    final_row = _row(
        namespace.n_iters,
        final_aux,
        None,
        None,
        time.time() - start,
        current_boundary_beta,
        final_diagnostics,
    )
    rows.append(final_row)
    if final_row["total_loss"] < best_total_loss:
        best_q = onp.asarray(q).copy()
        best_iteration = namespace.n_iters
        best_boundary_beta = current_boundary_beta
        best_total_loss = final_row["total_loss"]

    best_objective_kwargs = {
        "rate_penalty_weight": rate_penalty_weight,
        "seed": namespace.seed,
        "boundary_beta": best_boundary_beta,
        "solid_only": solid_only_boundary,
        "boundary_renderer": boundary_renderer,
    }
    if not interval_penalty:
        best_objective_kwargs["initial_rate_scale"] = initial_rate_scale
    best_functions = objective_builder(
        problem,
        vgg_bridge,
        target,
        **best_objective_kwargs,
    )
    best_diagnostics_fn = jax.jit(best_functions["diagnostics"])
    best_diagnostics = best_diagnostics_fn(
        np.asarray(best_q),
        jax.random.PRNGKey(namespace.seed),
    )
    jax.block_until_ready(best_diagnostics)
    if initial_diagnostics is None:
        initial_diagnostics = diagnostics_fn(
            q_initializer(),
            jax.random.PRNGKey(namespace.seed),
        )
        jax.block_until_ready(initial_diagnostics)

    seed_validation = []
    if not namespace.skip_seed_validation:
        for seed in namespace.validation_seeds:
            seed_validation.append(
                {
                    "seed": int(seed),
                    "initial": _evaluate_seed(diagnostics_fn, q_initializer(), seed),
                    "final": _evaluate_seed(diagnostics_fn, q, seed),
                }
            )

    history = _history_arrays(rows)
    npz_metadata = {
        "boundary_renderer": onp.asarray(boundary_renderer),
        "boundary_native_shape": onp.asarray(
            onp.asarray(best_diagnostics["soft_boundary"]).shape,
            dtype=onp.int64,
        ),
        "solid_only_boundary": onp.asarray(solid_only_boundary),
        "solid_mask_tau": onp.asarray(
            SOLID_MASK_TAU if solid_only_boundary else onp.nan
        ),
        "solid_mask_gradient_detached": onp.asarray(False),
    }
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
        **npz_metadata,
    )
    onp.savez(
        numpy_dir / "gradient_history.npz",
        raw_gradient_q=history["raw_gradient_q"],
        applied_gradient_q=history["applied_gradient_q"],
        raw_gradient_q_norm=history["raw_gradient_q_norm"],
        applied_gradient_q_norm=history["applied_gradient_q_norm"],
        **npz_metadata,
    )
    onp.savez(
        numpy_dir / "best_state_summary.npz",
        selection_iteration=onp.asarray(best_iteration),
        selection_total_loss=onp.asarray(best_total_loss),
        boundary_beta=onp.asarray(best_boundary_beta),
        **npz_metadata,
        agi_a=onp.asarray(best_diagnostics["agi_a"]),
        agi_b=onp.asarray(best_diagnostics["agi_b"]),
        soft_boundary=onp.asarray(best_diagnostics["soft_boundary"]),
        hard_boundary=onp.asarray(best_diagnostics["hard_boundary"]),
        soft_roi=onp.asarray(best_diagnostics["soft_roi"]),
        hard_roi=onp.asarray(best_diagnostics["hard_roi"]),
        experimental_roi=onp.asarray(target["real_roi_np"]),
        soft_experimental_error=(
            onp.asarray(best_diagnostics["soft_roi"])
            - onp.asarray(target["real_roi_np"])
        ),
        orientation_ids=onp.asarray(best_diagnostics["orientation_ids"]),
    )
    onp.savez(
        numpy_dir / "final_state_summary.npz",
        selection_iteration=onp.asarray(namespace.n_iters),
        selection_total_loss=onp.asarray(final_row["total_loss"]),
        boundary_beta=onp.asarray(current_boundary_beta),
        **npz_metadata,
        agi_a=onp.asarray(final_diagnostics["agi_a"]),
        agi_b=onp.asarray(final_diagnostics["agi_b"]),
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
    analyze_and_save(
        out_dir,
        best_state_path=numpy_dir / "best_state_summary.npz",
        final_state_path=numpy_dir / "final_state_summary.npz",
        bbox=tuple(namespace.bbox),
        overwrite=namespace.overwrite,
    )
    if penalty_probe:
        onp.savez(
            numpy_dir / "penalty_probe.npz",
            boundary_beta=onp.asarray(
                [row["boundary_beta"] for row in penalty_probe]
            ),
            rate_relative=onp.asarray(
                [row["rate_relative"] for row in penalty_probe]
            ),
            **npz_metadata,
            rate_scale=onp.asarray(
                [row["rate_scale"] for row in penalty_probe]
            ),
            vgg_loss=onp.asarray([row["vgg_loss"] for row in penalty_probe]),
            vgg_gradient_rate_relative=onp.asarray(
                [row["vgg_gradient_rate_relative"] for row in penalty_probe]
            ),
            calibrated_penalty_weight=onp.asarray(rate_penalty_weight),
            safety_factor=onp.asarray(PENALTY_SAFETY_FACTOR),
        )
    _save_trend(figures_dir / "optimization_trend.png", rows)
    _save_boundary_figure(
        figures_dir / "boundary_comparison_best.png",
        target,
        best_diagnostics,
        problem,
        f"best (iter {best_iteration})",
        solid_only_boundary=solid_only_boundary,
        boundary_renderer=boundary_renderer,
    )
    _save_boundary_figure(
        figures_dir / "boundary_comparison_final.png",
        target,
        final_diagnostics,
        problem,
        f"final (iter {namespace.n_iters})",
        solid_only_boundary=solid_only_boundary,
        boundary_renderer=boundary_renderer,
    )
    if seed_validation:
        _save_seed_validation(figures_dir / "seed_validation.png", seed_validation)

    best_q_array = np.asarray(best_q)
    best_scales = onp.asarray(scale_values(best_q_array))
    best_parameters = parameterize(best_q_array)
    best_row = rows[best_iteration]
    scales = onp.asarray(scale_values(q))
    parameters = parameterize(q)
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
    base_epsilon = float(problem["config"].anisotropy_epsilon)

    def epsilon_value(values):
        epsilon = values.anisotropy_epsilon
        return base_epsilon if epsilon is None else float(epsilon)

    convergence = _convergence_diagnostics(rows) if interval_penalty else None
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
                "weight * (relu(-rate_relative) + relu(rate_relative - 1))"
                if interval_penalty
                else "weight * (rate_scale / initial_rate_scale)^2"
                if rate_penalty_weight != 0.0
                else None
            ),
            "rate_penalty_weight_calibration": (
                {
                    "mode": (
                        "runtime_probe"
                        if penalty_probe
                        else "fixed_from_prior_full_model_probe"
                    ),
                    "relative_samples": list(PENALTY_PROBE_RELATIVES),
                    "boundary_beta_samples": [beta for _, beta in BETA_SCHEDULE],
                    "safety_factor": PENALTY_SAFETY_FACTOR,
                    "minimum_weight": 1.0,
                    "observed_max_abs_vgg_gradient_rate_relative": (
                        max(
                            abs(row["vgg_gradient_rate_relative"])
                            for row in penalty_probe
                        )
                        if penalty_probe
                        else OBSERVED_MAX_VGG_RATE_GRADIENT
                    ),
                    "unrounded_safety_weight": (
                        PENALTY_SAFETY_FACTOR
                        * (
                            max(
                                abs(row["vgg_gradient_rate_relative"])
                                for row in penalty_probe
                            )
                            if penalty_probe
                            else OBSERVED_MAX_VGG_RATE_GRADIENT
                        )
                    ),
                    "selected_weight": float(rate_penalty_weight),
                    "rounding": (
                        None if penalty_probe else "rounded_up_to_next_hundred"
                    ),
                }
                if interval_penalty
                else None
            ),
            "rate_decrease_is_soft_only": bool(
                rate_penalty_weight != 0.0 and not interval_penalty
            ),
            "seed": namespace.seed,
            "diagnostics_interval": namespace.diagnostics_interval,
            "boundary_beta": current_boundary_beta,
            "boundary_beta_schedule": [
                {"start_iteration": start_iteration, "beta": beta}
                for start_iteration, beta in BETA_SCHEDULE
            ],
            "solid_only_boundary": bool(solid_only_boundary),
            "boundary_renderer": boundary_renderer,
            "boundary_native_shape": list(
                onp.asarray(best_diagnostics["soft_boundary"]).shape
            ),
            "solid_mask_tau": SOLID_MASK_TAU if solid_only_boundary else None,
            "solid_mask_gradient_detached": False,
            "scale_min": MIN_SCALE,
            "scale_max": MAX_SCALE,
            "rate_lower_bound": RATE_LOWER_BOUND if interval_penalty else None,
            "rate_upper_bound": RATE_UPPER_BOUND if interval_penalty else None,
            "rate_parameterization": (
                "rate_scale = 1e-4 * 100 ** rate_relative"
                if interval_penalty
                else "rate_scale = initial_rate_scale * exp(q_rate)"
            ),
            "rate_relative_projected": False if interval_penalty else None,
            "anisotropy_epsilon_optimized": bool(optimize_anisotropy_epsilon),
            "anisotropy_epsilon_parameterization": (
                "epsilon = exp(q_epsilon)"
                if optimize_anisotropy_epsilon
                else None
            ),
            "anisotropy_epsilon_lower_bound": (
                ANISOTROPY_EPSILON_MIN if optimize_anisotropy_epsilon else None
            ),
            "anisotropy_epsilon_upper_bound": (
                ANISOTROPY_EPSILON_MAX if optimize_anisotropy_epsilon else None
            ),
            "bbox": list(namespace.bbox),
            "loss": (
                "vgg_soft_boundary_plus_interval_relu_rate_penalty"
                if interval_penalty
                else "vgg_soft_boundary_plus_optional_rate_penalty"
            ),
            "observation_mode": "soft_image",
            "boundary_st": False,
            "nucleation_st": True,
            "optimized_parameters": (
                ["m_g", "kappa_g", "rate_scale", "anisotropy_epsilon"]
                if optimize_anisotropy_epsilon
                else ["m_g", "kappa_g", "rate_scale"]
            ),
            "fixed_parameters": {},
            **vgg_bridge.config_metadata(),
        },
        "base_parameters": {
            "m_g": base.m_g,
            "kappa_g": base.kappa_g,
            "rate_scale": base.rate_scale,
            "anisotropy_epsilon": base_epsilon,
        },
        "initial": {
            "scales": _finite_list(scale_values(q_initializer())),
            "rate_scale": float(initial_rate_scale),
            "anisotropy_epsilon": ANISOTROPY_EPSILON_INITIAL,
            "rate_relative": rows[0]["rate_relative"],
            "total_loss": initial_total_loss,
            "objective_vgg_loss": initial_vgg_loss,
            "rate_penalty_loss": rows[0]["rate_penalty_loss"],
        },
        "best": {
            "selection": "minimum_total_loss_over_recorded_history",
            "iteration": int(best_iteration),
            "boundary_beta": float(best_boundary_beta),
            "scales": _finite_list(best_scales),
            "m_g": float(best_parameters.m_g),
            "kappa_g": float(best_parameters.kappa_g),
            "rate_scale": float(best_parameters.rate_scale),
            "anisotropy_epsilon": epsilon_value(best_parameters),
            "rate_relative": best_row["rate_relative"],
            "constraint_violation": best_row["constraint_violation"],
            "total_loss": best_row["total_loss"],
            "objective_vgg_loss": best_row["objective_vgg_loss"],
            "rate_penalty_loss": best_row["rate_penalty_loss"],
            "diagnostics": _scalar_diagnostics(best_diagnostics),
        },
        "final": {
            "iteration": int(namespace.n_iters),
            "scales": _finite_list(scales),
            "m_g": float(parameters.m_g),
            "kappa_g": float(parameters.kappa_g),
            "rate_scale": float(parameters.rate_scale),
            "anisotropy_epsilon": epsilon_value(parameters),
            "rate_relative": rows[-1]["rate_relative"],
            "constraint_violation": rows[-1]["constraint_violation"],
            "parameter_update_l2": parameter_update_l2,
            "total_loss": rows[-1]["total_loss"],
            "objective_vgg_loss": rows[-1]["objective_vgg_loss"],
            "rate_penalty_loss": rows[-1]["rate_penalty_loss"],
            "diagnostics": _scalar_diagnostics(final_diagnostics),
        },
        "penalty_probe": penalty_probe,
        "convergence_diagnostics": convergence,
        "boundary_statistics": {
            "report": str(reports_dir / "boundary_statistics_best_final.json"),
            "figures": [
                str(figures_dir / "boundary_cld_best_final.png"),
                str(figures_dir / "boundary_agi_best_final.png"),
                str(figures_dir / "mean_softmax_agi_best_final.png"),
                str(figures_dir / "boundary_orientation_best_final.png"),
            ],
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
                "rate_relative": rows[-1]["rate_relative"],
                "constraint_violation": rows[-1]["constraint_violation"],
                "m_g_scale": float(scales[0]),
                "kappa_g_scale": float(scales[1]),
                "rate_scale_scale": float(scales[2]),
                "anisotropy_epsilon_scale": (
                    float(scales[3]) if optimize_anisotropy_epsilon else 1.0
                ),
                "anisotropy_epsilon_optimized": bool(
                    optimize_anisotropy_epsilon
                ),
                "rate_scale_optimized": True,
                "initial_rate_scale": float(initial_rate_scale),
                "experiment_strategy": strategy,
                "gradient_clip_norm": gradient_clip_norm,
                "rate_penalty_weight": float(rate_penalty_weight),
                "rate_lower_bound": (
                    RATE_LOWER_BOUND if interval_penalty else None
                ),
                "rate_upper_bound": (
                    RATE_UPPER_BOUND if interval_penalty else None
                ),
                "anisotropy_epsilon": epsilon_value(parameters),
                "anisotropy_epsilon_lower_bound": (
                    ANISOTROPY_EPSILON_MIN
                    if optimize_anisotropy_epsilon
                    else None
                ),
                "anisotropy_epsilon_upper_bound": (
                    ANISOTROPY_EPSILON_MAX
                    if optimize_anisotropy_epsilon
                    else None
                ),
                "boundary_type": (
                    f"softmax_probability_tv_solid_only_{boundary_renderer}"
                    if solid_only_boundary
                    else f"softmax_probability_tv_{boundary_renderer}"
                ),
                "boundary_renderer": boundary_renderer,
                "boundary_native_shape": list(
                    onp.asarray(final_diagnostics["soft_boundary"]).shape
                ),
                "boundary_beta": current_boundary_beta,
                "boundary_beta_schedule": [
                    {"start_iteration": start_iteration, "beta": beta}
                    for start_iteration, beta in BETA_SCHEDULE
                ],
                "solid_only_boundary": bool(solid_only_boundary),
                "solid_mask_tau": (
                    SOLID_MASK_TAU if solid_only_boundary else None
                ),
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
