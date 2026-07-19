"""Calibrate the current single-ST model with one-section softmax AGI."""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
import optax

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.pf.calibration import boundary, data_alignment, vgg_bridge
from src.pf.calibration.agi_single_section_objective import make_objective
from src.pf.calibration.ambbench_case0 import build_case0_problem
from src.pf.calibration.vgg_rate_objective import (
    FIXED_INTERVAL_PENALTY_WEIGHT,
    RATE_INITIAL,
    interval_initial_q,
    interval_parameters_from_q,
    interval_scales_from_q,
    project_interval_q,
)
from src.pf.calibration.vgg_soft_objective import align_boundary
from src.pf.tasks.analyze_vgg_boundary_statistics import analyze_and_save
from src.pf.tasks.calibrate_vgg_soft_boundary import (
    _boundary_beta_at_iteration,
    _finite_list,
    _require_overwrite,
    _scalar,
    _scalar_diagnostics,
)
from src.pf.tasks.vgg_single_st_solid_rate_common import BETA_SCHEDULE


DEFAULT_OUT_DIR = Path("data/local_results/pf/agi_single_section_relu_i500")
DEFAULT_VGG_BASELINE_DIR = Path(
    "data/local_results/pf/20260717_152146_single_st_solid_relu_i500/"
    "01_cuhk100_gpu1_fixed_lambda400"
)
BEST_START_ITERATION = 150
TARGET_AGI_A = 9.17
TARGET_AGI_B = 8.94
RUNTIME_ENV_KEYS = (
    "CUDA_VISIBLE_DEVICES",
    "XLA_PYTHON_CLIENT_PREALLOCATE",
    "XLA_PYTHON_CLIENT_MEM_FRACTION",
    "TF_GPU_ALLOCATOR",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-iters", type=int, default=500)
    parser.add_argument("--n-steps", type=int, default=7500)
    parser.add_argument("--chunk", type=int, default=75)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=0)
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
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--vgg-baseline-dir",
        type=Path,
        default=DEFAULT_VGG_BASELINE_DIR,
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _host_norm(values):
    if values is None:
        return np.nan
    return float(np.linalg.norm(np.asarray(values, dtype=np.float64)))


def _row(iteration, beta, aux, gradient, elapsed):
    gradient_values = None if gradient is None else _finite_list(gradient)
    return {
        "iteration": int(iteration),
        "boundary_beta": float(beta),
        "total_loss": _scalar(aux["total_loss"]),
        "objective_agi_loss": _scalar(aux["objective_agi_loss"]),
        "rate_penalty_loss": _scalar(aux["rate_penalty_loss"]),
        "agi_a": _scalar(aux["agi_a"]),
        "agi_b": _scalar(aux["agi_b"]),
        "agi_a_error": _scalar(aux["agi_a_error"]),
        "agi_b_error": _scalar(aux["agi_b_error"]),
        "m_g": _scalar(aux["m_g"]),
        "kappa_g": _scalar(aux["kappa_g"]),
        "rate_scale": _scalar(aux["rate_scale"]),
        "m_g_scale": _scalar(aux["m_g_scale"]),
        "kappa_g_scale": _scalar(aux["kappa_g_scale"]),
        "rate_scale_scale": _scalar(aux["rate_scale_scale"]),
        "rate_relative": _scalar(aux["rate_relative"]),
        "constraint_violation": _scalar(aux["constraint_violation"]),
        "lower_constraint_violation": _scalar(aux["lower_constraint_violation"]),
        "upper_constraint_violation": _scalar(aux["upper_constraint_violation"]),
        "rate_penalty_weight": _scalar(aux["rate_penalty_weight"]),
        "hard_nucleus_fraction": _scalar(aux["hard_nucleus_fraction"]),
        "soft_nucleus_fraction": _scalar(aux["soft_nucleus_fraction"]),
        "melted_fraction": _scalar(aux["melted_fraction"]),
        "gradient_q": gradient_values,
        "gradient_q_norm": _host_norm(gradient),
        "elapsed_seconds": float(elapsed),
    }


def _history_arrays(rows):
    scalar_keys = tuple(key for key in rows[0] if key != "gradient_q")
    arrays = {
        key: np.asarray([row[key] for row in rows], dtype=np.float64)
        for key in scalar_keys
    }
    arrays["gradient_q"] = np.asarray(
        [
            [np.nan, np.nan, np.nan]
            if row["gradient_q"] is None
            else row["gradient_q"]
            for row in rows
        ],
        dtype=np.float64,
    )
    return arrays


def _linear_slope(rows, key):
    x = np.asarray([row["iteration"] for row in rows], dtype=np.float64)
    y = np.asarray([row[key] for row in rows], dtype=np.float64)
    if x.size < 2:
        return 0.0
    return float(np.polyfit(x, y, 1)[0])


def _span(rows, key):
    values = np.asarray([row[key] for row in rows], dtype=np.float64)
    return float(values.max() - values.min())


def _save_trend(path, rows):
    iterations = np.asarray([row["iteration"] for row in rows])
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    total_line = axes[0].plot(
        iterations,
        [row["total_loss"] for row in rows],
        label="total",
    )[0]
    agi_line = axes[0].plot(
        iterations,
        [row["objective_agi_loss"] for row in rows],
        label="AGI",
    )[0]
    penalty_axis = axes[0].twinx()
    penalty_line = penalty_axis.plot(
        iterations,
        [row["rate_penalty_loss"] for row in rows],
        color="tab:green",
        label="rate penalty",
    )[0]
    axes[0].set_ylabel("total / AGI loss")
    penalty_axis.set_ylabel("rate penalty loss", color="tab:green")
    penalty_axis.tick_params(axis="y", colors="tab:green")
    axes[0].set_title("loss decomposition")
    axes[0].legend(
        [total_line, agi_line, penalty_line],
        ["total", "AGI", "rate penalty"],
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
    axes[1].set_title("relative scales")
    axes[1].legend()

    axes[2].plot(
        iterations,
        [row["gradient_q_norm"] for row in rows],
        label="raw = applied",
    )
    axes[2].set_yscale("log")
    axes[2].set_title("gradient norm (no clipping)")
    axes[2].legend()
    for axis in axes:
        for start, _ in BETA_SCHEDULE[1:]:
            axis.axvline(start, color="0.7", linestyle="--", linewidth=0.8)
        axis.grid(alpha=0.25)
        axis.set_xlabel("iteration")
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _state_images(state, target, problem):
    orientation_ids = np.asarray(state["orientation_ids"])
    hard_roi = np.asarray(
        align_boundary(
            boundary.hard_boundary_from_ids(jnp.asarray(orientation_ids)),
            target,
            "nearest",
        )
    )
    colors = np.asarray(problem["poly"].unique_oris_rgb)[2]
    if colors.max() > 1.0:
        colors = colors / 255.0
    return (
        np.asarray(target["real_roi_np"]),
        np.asarray(state["soft_roi"]),
        hard_roi,
        np.rot90(colors[orientation_ids], 2),
    )


def _save_boundary_figure(path, state, target, problem, label):
    titles = (
        "experimental boundary",
        f"{label} soft (no solid mask)",
        f"{label} hard (no solid mask)",
        f"{label} EBSD (IPF-z)",
    )
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for axis, title, image in zip(axes, titles, _state_images(state, target, problem)):
        axis.imshow(image, origin="upper", cmap="gray", vmin=0.0, vmax=1.0)
        axis.set_title(title, fontsize=14)
        axis.set_xticks([])
        axis.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _save_vgg_comparison(path, baseline_state, agi_state, target, problem):
    rows = (
        _state_images(baseline_state, target, problem),
        _state_images(agi_state, target, problem),
    )
    titles = (
        "experimental boundary",
        "final soft",
        "final hard",
        "final EBSD (IPF-z)",
    )
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    row_labels = ("VGG (solid mask)", "AGI (no solid mask)")
    for row_index, (row_label, images) in enumerate(zip(row_labels, rows)):
        for axis, title, image in zip(axes[row_index], titles, images):
            axis.imshow(image, origin="upper", cmap="gray", vmin=0.0, vmax=1.0)
            axis.set_title(title if row_index == 0 else "", fontsize=14)
            axis.set_xticks([])
            axis.set_yticks([])
        axes[row_index, 0].set_ylabel(row_label, fontsize=15)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _save_state(path, diagnostics, q, row, beta):
    np.savez(
        path,
        selection_iteration=np.asarray(row["iteration"]),
        selection_total_loss=np.asarray(row["total_loss"]),
        selection_objective_agi_loss=np.asarray(row["objective_agi_loss"]),
        selection_rate_penalty_loss=np.asarray(row["rate_penalty_loss"]),
        rate_relative=np.asarray(row["rate_relative"]),
        constraint_violation=np.asarray(row["constraint_violation"]),
        boundary_beta=np.asarray(beta),
        q=np.asarray(q),
        agi_scope=np.asarray("single_section"),
        agi_a=np.asarray(diagnostics["agi_a"]),
        agi_b=np.asarray(diagnostics["agi_b"]),
        soft_boundary=np.asarray(diagnostics["soft_boundary"]),
        hard_boundary=np.asarray(diagnostics["hard_boundary"]),
        soft_roi=np.asarray(diagnostics["soft_roi"]),
        hard_roi=np.asarray(diagnostics["hard_roi"]),
        orientation_ids=np.asarray(diagnostics["orientation_ids"]),
    )


def _load_json(path):
    with Path(path).open() as stream:
        return json.load(stream)


def _comparison_report(baseline_dir, agi_report, agi_statistics):
    baseline_report = _load_json(baseline_dir / "reports" / "calibration.json")
    baseline_statistics_path = (
        baseline_dir / "reports" / "boundary_statistics_best_final.json"
    )
    baseline_statistics = (
        _load_json(baseline_statistics_path)
        if baseline_statistics_path.exists()
        else None
    )
    return {
        "caution": (
            "The comparison changes both the observation loss and removal of the "
            "dynamic solid-mask observation; it is not a loss-only ablation."
        ),
        "vgg_baseline_dir": str(baseline_dir),
        "vgg_final": baseline_report["final"],
        "vgg_final_boundary_statistics": (
            None
            if baseline_statistics is None
            else baseline_statistics["methods"]["final"]
        ),
        "agi_final": agi_report["final"],
        "agi_final_boundary_statistics": agi_statistics["methods"]["final"],
    }


def run(args):
    if args.n_iters < BEST_START_ITERATION:
        raise ValueError(f"--n-iters must be at least {BEST_START_ITERATION}")
    if args.n_steps < 1 or args.n_steps % args.chunk != 0:
        raise ValueError("--n-steps must be positive and divisible by --chunk")
    if args.lr <= 0.0:
        raise ValueError("--lr must be positive")

    out_dir = args.out_dir
    numpy_dir = out_dir / "numpy"
    figures_dir = out_dir / "figures"
    reports_dir = out_dir / "reports"
    outputs = (
        numpy_dir / "parameter_history.npz",
        numpy_dir / "best_state_summary.npz",
        numpy_dir / "final_state_summary.npz",
        reports_dir / "calibration.json",
        reports_dir / "vgg_vs_agi_comparison.json",
        figures_dir / "optimization_trend.png",
        figures_dir / "boundary_comparison_best.png",
        figures_dir / "boundary_comparison_final.png",
        figures_dir / "vgg_vs_agi_final.png",
    )
    _require_overwrite(outputs, args.overwrite)
    for directory in (numpy_dir, figures_dir, reports_dir):
        directory.mkdir(parents=True, exist_ok=True)

    runtime_environment = {key: os.environ.get(key) for key in RUNTIME_ENV_KEYS}
    print(
        json.dumps({"runtime_environment": runtime_environment}, sort_keys=True),
        flush=True,
    )

    vgg_bridge.configure(
        device=args.vgg_device,
        bbox=tuple(args.bbox),
        image_size=args.image_size,
    )
    target = vgg_bridge.target_metadata()
    problem = build_case0_problem(args.n_steps, args.chunk)
    optimizer = optax.adam(args.lr)
    q = interval_initial_q()
    optimizer_state = optimizer.init(q)
    rows = []
    best_q = None
    best_iteration = None
    best_row = None
    best_total_loss = np.inf
    current_beta = None
    functions = None
    value_and_grad = None
    start_time = time.time()

    for iteration in range(args.n_iters):
        beta = _boundary_beta_at_iteration(BETA_SCHEDULE, iteration)
        if beta != current_beta:
            if value_and_grad is not None:
                del value_and_grad, functions
                jax.clear_caches()
            functions = make_objective(
                problem,
                vgg_bridge,
                target,
                rate_penalty_weight=FIXED_INTERVAL_PENALTY_WEIGHT,
                seed=args.seed,
                beta=beta,
            )
            value_and_grad = jax.jit(
                jax.value_and_grad(functions["objective_with_aux"], has_aux=True)
            )
            current_beta = beta
            print(
                f"agi_beta_stage iteration={iteration:04d} beta={beta:g}",
                flush=True,
            )

        (_, aux), gradient = value_and_grad(q)
        jax.block_until_ready((aux, gradient))
        gradient_host = np.asarray(gradient)
        row = _row(
            iteration,
            current_beta,
            aux,
            gradient_host,
            time.time() - start_time,
        )
        rows.append(row)
        print(
            f"iteration={iteration:04d} total={row['total_loss']:.8e} "
            f"agi={row['objective_agi_loss']:.8e} "
            f"penalty={row['rate_penalty_loss']:.8e} "
            f"agi_b={row['agi_b']:.6g} agi_a={row['agi_a']:.6g} "
            f"m={row['m_g_scale']:.6g} k={row['kappa_g_scale']:.6g} "
            f"rate={row['rate_scale']:.6g} rho={row['rate_relative']:.6g} "
            f"violation={row['constraint_violation']:.6g} "
            f"beta={current_beta:g} grad_norm={row['gradient_q_norm']:.6g}",
            flush=True,
        )
        if not np.isfinite(row["total_loss"]) or not np.all(np.isfinite(gradient_host)):
            raise FloatingPointError("non-finite AGI loss or gradient")
        if iteration >= BEST_START_ITERATION and row["total_loss"] < best_total_loss:
            best_q = np.asarray(q).copy()
            best_iteration = iteration
            best_row = row.copy()
            best_total_loss = row["total_loss"]

        updates, optimizer_state = optimizer.update(gradient, optimizer_state, q)
        q = project_interval_q(optax.apply_updates(q, updates))

    final_beta = _boundary_beta_at_iteration(BETA_SCHEDULE, args.n_iters)
    if final_beta != current_beta:
        del value_and_grad, functions
        jax.clear_caches()
        functions = make_objective(
            problem,
            vgg_bridge,
            target,
            rate_penalty_weight=FIXED_INTERVAL_PENALTY_WEIGHT,
            seed=args.seed,
            beta=final_beta,
        )
        value_and_grad = jax.jit(
            jax.value_and_grad(functions["objective_with_aux"], has_aux=True)
        )
    (_, final_aux), _ = value_and_grad(q)
    jax.block_until_ready(final_aux)
    final_row = _row(
        args.n_iters,
        final_beta,
        final_aux,
        None,
        time.time() - start_time,
    )
    rows.append(final_row)
    if final_row["total_loss"] < best_total_loss:
        best_q = np.asarray(q).copy()
        best_iteration = args.n_iters
        best_row = final_row.copy()
        best_total_loss = final_row["total_loss"]

    final_functions = make_objective(
        problem,
        vgg_bridge,
        target,
        rate_penalty_weight=FIXED_INTERVAL_PENALTY_WEIGHT,
        seed=args.seed,
        beta=100.0,
    )
    diagnostics_fn = jax.jit(final_functions["diagnostics"])
    best_diagnostics = diagnostics_fn(jnp.asarray(best_q), jax.random.PRNGKey(args.seed))
    final_diagnostics = diagnostics_fn(q, jax.random.PRNGKey(args.seed))
    jax.block_until_ready((best_diagnostics, final_diagnostics))

    history = _history_arrays(rows)
    np.savez(numpy_dir / "parameter_history.npz", **history)
    _save_state(
        numpy_dir / "best_state_summary.npz",
        best_diagnostics,
        best_q,
        best_row,
        100.0,
    )
    _save_state(
        numpy_dir / "final_state_summary.npz",
        final_diagnostics,
        np.asarray(q),
        final_row,
        100.0,
    )
    _save_trend(figures_dir / "optimization_trend.png", rows)
    _save_boundary_figure(
        figures_dir / "boundary_comparison_best.png",
        best_diagnostics,
        target,
        problem,
        f"best i{best_iteration}",
    )
    _save_boundary_figure(
        figures_dir / "boundary_comparison_final.png",
        final_diagnostics,
        target,
        problem,
        f"final i{args.n_iters}",
    )

    violation = np.asarray([row["constraint_violation"] for row in rows])
    tail = rows[-100:]
    report = {
        "config": {
            "loss": "single_section_softmax_agi_plus_interval_relu_rate_penalty",
            "n_iters": args.n_iters,
            "n_steps": args.n_steps,
            "chunk": args.chunk,
            "lr": args.lr,
            "seed": args.seed,
            "x_slice": 50,
            "beta_schedule": [
                {"start_iteration": start, "beta": beta}
                for start, beta in BETA_SCHEDULE
            ],
            "best_start_iteration": BEST_START_ITERATION,
            "target_agi_b_width_um": TARGET_AGI_B,
            "target_agi_a_depth_um": TARGET_AGI_A,
            "dynamic_solid_mask": False,
            "melt_pool_mask": "static original exp0 mask",
            "optimized_parameters": ["m_g", "kappa_g", "rate_scale"],
            "rate_penalty_weight": FIXED_INTERVAL_PENALTY_WEIGHT,
            "gradient_clipping": False,
            "early_stopping": False,
            "vgg_device": args.vgg_device,
            "runtime_environment": runtime_environment,
        },
        "best": {
            "iteration": int(best_iteration),
            "total_loss": float(best_total_loss),
            "objective_agi_loss": best_row["objective_agi_loss"],
            "rate_penalty_loss": best_row["rate_penalty_loss"],
            "rate_relative": best_row["rate_relative"],
            "constraint_violation": best_row["constraint_violation"],
            "parameters": {
                "m_g": float(interval_parameters_from_q(jnp.asarray(best_q)).m_g),
                "kappa_g": float(
                    interval_parameters_from_q(jnp.asarray(best_q)).kappa_g
                ),
                "rate_scale": float(
                    interval_parameters_from_q(jnp.asarray(best_q)).rate_scale
                ),
                "scales": np.asarray(
                    interval_scales_from_q(jnp.asarray(best_q))
                ).tolist(),
            },
            "diagnostics": _scalar_diagnostics(best_diagnostics),
        },
        "final": {
            "iteration": args.n_iters,
            "total_loss": final_row["total_loss"],
            "objective_agi_loss": final_row["objective_agi_loss"],
            "rate_penalty_loss": final_row["rate_penalty_loss"],
            "rate_relative": final_row["rate_relative"],
            "constraint_violation": final_row["constraint_violation"],
            "parameters": {
                "m_g": final_row["m_g"],
                "kappa_g": final_row["kappa_g"],
                "rate_scale": final_row["rate_scale"],
                "scales": [
                    final_row["m_g_scale"],
                    final_row["kappa_g_scale"],
                    final_row["rate_scale_scale"],
                ],
            },
            "diagnostics": _scalar_diagnostics(final_diagnostics),
        },
        "constraint": {
            "violating_evaluations": int(np.count_nonzero(violation > 0.0)),
            "maximum_relative_violation": float(violation.max()),
            "minimum_rate_relative": float(
                min(row["rate_relative"] for row in rows)
            ),
            "maximum_rate_relative": float(
                max(row["rate_relative"] for row in rows)
            ),
        },
        "tail_100": {
            "total_loss_slope_per_iteration": _linear_slope(tail, "total_loss"),
            "agi_loss_slope_per_iteration": _linear_slope(
                tail, "objective_agi_loss"
            ),
            "agi_loss_span": float(
                max(row["objective_agi_loss"] for row in tail)
                - min(row["objective_agi_loss"] for row in tail)
            ),
            "final_minus_best_agi_loss": float(
                final_row["objective_agi_loss"]
                - min(row["objective_agi_loss"] for row in rows[BEST_START_ITERATION:])
            ),
            "m_g_scale_span": _span(tail, "m_g_scale"),
            "kappa_g_scale_span": _span(tail, "kappa_g_scale"),
            "rate_scale_span": _span(tail, "rate_scale"),
            "rate_relative_span": _span(tail, "rate_relative"),
            "agi_b_span_um": _span(tail, "agi_b"),
            "agi_a_span_um": _span(tail, "agi_a"),
        },
        "history": rows,
        "elapsed_seconds": time.time() - start_time,
    }
    calibration_path = reports_dir / "calibration.json"
    with calibration_path.open("w") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)

    statistics = analyze_and_save(
        out_dir,
        best_state_path=numpy_dir / "best_state_summary.npz",
        final_state_path=numpy_dir / "final_state_summary.npz",
        bbox=tuple(args.bbox),
        overwrite=args.overwrite,
        softmax_agi_scope="single_section",
    )

    baseline_state_path = args.vgg_baseline_dir / "numpy" / "final_state_summary.npz"
    if not baseline_state_path.exists():
        raise FileNotFoundError(f"missing VGG baseline state {baseline_state_path}")
    with np.load(baseline_state_path) as saved:
        baseline_state = {key: saved[key] for key in saved.files}
    _save_vgg_comparison(
        figures_dir / "vgg_vs_agi_final.png",
        baseline_state,
        final_diagnostics,
        target,
        problem,
    )
    comparison = _comparison_report(args.vgg_baseline_dir, report, statistics)
    with (reports_dir / "vgg_vs_agi_comparison.json").open("w") as stream:
        json.dump(comparison, stream, indent=2, sort_keys=True)
    print(json.dumps(report["final"], indent=2, sort_keys=True), flush=True)


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
