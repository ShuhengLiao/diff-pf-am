"""Prepare the seed-1 750-to-250 W Target and seed-2 normalizers."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


HIGH_POWER_W = 750.0
LOW_POWER_W = 250.0
TARGET_SEED = 1
REFERENCE_SEED = 2
REFERENCE_POWER_W = 190.0


def build_target_power():
    """Return the production half-time step on active and visual grids."""
    import jax.numpy as jnp

    from src.pf.tasks.stochastic_gradient.swiglu_time_control_2um import (
        ACTIVE_GRID_SIZE,
        VISUAL_GRID_SIZE,
        high_low_target_power,
        normalized_time_grid,
    )

    tau_active = normalized_time_grid(ACTIVE_GRID_SIZE, midpoint=True)
    tau_visual = normalized_time_grid(VISUAL_GRID_SIZE, midpoint=False)
    target_P_active = np.asarray(
        high_low_target_power(
            jnp.asarray(tau_active), HIGH_POWER_W, LOW_POWER_W
        ),
        dtype=np.float32,
    )
    target_P_visual = np.asarray(
        high_low_target_power(
            jnp.asarray(tau_visual), HIGH_POWER_W, LOW_POWER_W
        ),
        dtype=np.float32,
    )
    if not (
        np.array_equal(
            target_P_active[:67],
            np.full(67, HIGH_POWER_W, dtype=np.float32),
        )
        and np.array_equal(
            target_P_active[67:],
            np.full(67, LOW_POWER_W, dtype=np.float32),
        )
    ):
        raise RuntimeError("symmetric High-to-Low active power changed")
    return tau_active, tau_visual, target_P_active, target_P_visual


def prepare(initial_tesr, output_dir, source_commit):
    from src.pf.tasks.stochastic_gradient.run_hard_v2_mlp_time_control_50step_2um import (
        BOUNDARY_BETA,
        CAPACITY,
        FIXED_OBSERVATION_BBOX,
        INITIAL_PROCESS,
        N_STEPS,
        _atomic_json,
        _prepare_output,
        _run_compiled,
        configure_global_fp32,
    )

    configure_global_fp32()

    import jax
    import jax.numpy as jnp

    from src.pf.gaussian_nucleation.hard_v2.solver import make_hard_v2_forward
    from src.pf.orientations import build_orientation_bank
    from src.pf.ss316l_design.roi_vgg_design import (
        configure_vgg_target,
        make_differentiable_temperature,
    )
    from src.pf.tasks.stochastic_gradient.hard_v2_real_target_vgg_induction_long import (
        _hard_maximum_xz,
        xz_melt_metrics,
    )
    from src.pf.tasks.stochastic_gradient.mlp_time_control_2um import _atomic_savez
    from src.pf.tasks.stochastic_gradient.run_hard_v2_backward_comparison_5um import (
        MEAN_UNDERCOOLING_K,
        Q_OCC_MAX,
        STD_UNDERCOOLING_K,
    )
    from src.pf.tasks.stochastic_gradient.run_hard_v2_fixed_bbox_different_init_50step_2um import (
        build_different_init_problems,
    )
    from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
        _boundary_image,
        _boundary_mse,
        fixed_rectangle_observation,
    )
    from src.pf.tasks.stochastic_gradient.swiglu_time_control_2um import (
        ACTIVE_GRID_SIZE,
        FIXED_VELOCITY_MM_PER_S,
    )
    from src.pf.vgg_design import vgg_bridge

    output, paths = _prepare_output(output_dir)
    source_commit = str(source_commit).strip()
    if not source_commit:
        raise ValueError("source commit cannot be empty")

    candidate_problem, target_problem, source_metadata = (
        build_different_init_problems(initial_tesr)
    )
    candidate_problem = dict(candidate_problem)
    target_problem = dict(target_problem)
    shape = tuple(int(value) for value in candidate_problem["shape_zyx"])
    target_shape = tuple(int(value) for value in target_problem["shape_zyx"])
    spacing_mm = tuple(
        float(value) for value in candidate_problem["config"].spacing
    )
    spacing_um = tuple(1000.0 * value for value in spacing_mm)
    if (
        shape != (50, 100, 260)
        or target_shape != shape
        or not np.allclose(
            spacing_um, (2.0, 2.0, 2.0), rtol=0.0, atol=1.0e-9
        )
    ):
        raise RuntimeError("symmetric Target requires the frozen 2 um domain")

    for problem in (candidate_problem, target_problem):
        problem["temperature_for_process"] = make_differentiable_temperature(
            problem["centroids"],
            ACTIVE_GRID_SIZE,
            kernel=problem.get("thermal_kernel", "dense"),
            shape_zyx=shape,
            fixed_velocity_mm_per_s=FIXED_VELOCITY_MM_PER_S,
        )
    candidate_parameters = candidate_problem["parameters"]._replace(
        mean_undercooling_K=MEAN_UNDERCOOLING_K,
        std_undercooling_K=STD_UNDERCOOLING_K,
    )
    target_parameters = target_problem["parameters"]._replace(
        mean_undercooling_K=MEAN_UNDERCOOLING_K,
        std_undercooling_K=STD_UNDERCOOLING_K,
    )

    tau_active, tau_visual, target_P_active, target_P_visual = (
        build_target_power()
    )
    target_forward = make_hard_v2_forward(
        target_problem, n_steps=N_STEPS, capacity=CAPACITY, q_occ_max=Q_OCC_MAX
    )
    reference_forward = make_hard_v2_forward(
        candidate_problem,
        n_steps=N_STEPS,
        capacity=CAPACITY,
        q_occ_max=Q_OCC_MAX,
    )
    target_compiled = jax.jit(
        lambda power: target_forward(power, target_parameters)
    ).lower(jnp.asarray(target_P_active, dtype=jnp.float32)).compile()
    reference_compiled = jax.jit(
        lambda process: reference_forward(process, candidate_parameters)
    ).lower(jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)).compile()
    target_device, target_seconds = _run_compiled(
        target_compiled, jnp.asarray(target_P_active, dtype=jnp.float32)
    )
    reference_device, reference_seconds = _run_compiled(
        reference_compiled,
        jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32),
    )
    target = jax.device_get(target_device)
    reference = jax.device_get(reference_device)

    target_eta = np.asarray(target["eta"])
    target_maximum_temperature = np.asarray(target["maximum_temperature"])
    reference_eta = np.asarray(reference["eta"])
    reference_maximum_temperature = np.asarray(
        reference["maximum_temperature"]
    )
    fields_finite = bool(
        np.asarray(target["finite"])
        and np.asarray(reference["finite"])
        and np.all(np.isfinite(target_eta))
        and np.all(np.isfinite(target_maximum_temperature))
        and np.all(np.isfinite(reference_eta))
        and np.all(np.isfinite(reference_maximum_temperature))
    )
    if not fields_finite:
        raise RuntimeError("Target or scalar reference produced non-finite fields")

    fixed_roi, bounding_box, _ = fixed_rectangle_observation(
        shape, FIXED_OBSERVATION_BBOX, spacing_um
    )
    target_boundary = _boundary_image(
        target_eta,
        shape,
        fixed_roi,
        bounding_box,
        boundary_beta=BOUNDARY_BETA,
    )
    reference_boundary = _boundary_image(
        reference_eta,
        shape,
        fixed_roi,
        bounding_box,
        boundary_beta=BOUNDARY_BETA,
    )
    if target_boundary.shape != (101, 499):
        raise RuntimeError("fixed ROI boundary shape changed")
    configure_vgg_target(target_boundary, device="cpu", vertical_flip=True)
    reference_components = vgg_bridge.components_np(
        reference_boundary[None, ...]
    )
    S0 = float(reference_components["style"])
    C0 = float(reference_components["content"])
    B0 = float(_boundary_mse(reference_boundary, target_boundary))
    if not np.all(np.isfinite((S0, C0, B0))) or min(S0, C0, B0) <= 0.0:
        raise RuntimeError("new Target normalizers must be finite and positive")

    target_maximum_xz = _hard_maximum_xz(target, shape)
    reference_maximum_xz = _hard_maximum_xz(reference, shape)
    liquidus = float(
        target_problem["config"].nucleation.liquidus_temperature
    )
    target_melt = xz_melt_metrics(
        target_maximum_xz, spacing_um, liquidus
    )
    reference_melt = xz_melt_metrics(
        reference_maximum_xz, spacing_um, liquidus
    )
    target_melted_cell_count = int(
        np.count_nonzero(target_maximum_temperature >= liquidus)
    )
    if target_melted_cell_count == 0:
        raise RuntimeError("symmetric High-to-Low Target has no melt region")
    target_fired = int(np.count_nonzero(target["state"].fired))
    target_blocked = int(np.count_nonzero(target["blocked"]))
    reference_fired = int(np.count_nonzero(reference["state"].fired))
    reference_blocked = int(np.count_nonzero(reference["blocked"]))
    xz_index = int(target_problem["xz_index"])

    target_path = paths["numpy"] / "high_low_target.npz"
    reference_path = paths["numpy"] / "scalar_reference_190_700.npz"
    _atomic_savez(
        target_path,
        target_eta=target_eta,
        target_maximum_temperature=target_maximum_temperature,
        target_boundary=np.asarray(target_boundary, dtype=np.float32),
        tau_active=tau_active,
        tau_visual=tau_visual,
        target_P_active=target_P_active,
        target_P_visual=target_P_visual,
        fixed_velocity_mm_per_s=np.asarray(
            FIXED_VELOCITY_MM_PER_S, dtype=np.float32
        ),
        S0=np.asarray(S0, dtype=np.float64),
        C0=np.asarray(C0, dtype=np.float64),
        high_power_W=np.asarray(HIGH_POWER_W, dtype=np.float32),
        low_power_W=np.asarray(LOW_POWER_W, dtype=np.float32),
        target_seed=np.asarray(TARGET_SEED, dtype=np.int32),
        fixed_observation_bbox=np.asarray(
            FIXED_OBSERVATION_BBOX, dtype=np.int32
        ),
        source_commit=np.asarray(source_commit),
        fired=np.asarray(target_fired, dtype=np.int32),
        blocked=np.asarray(target_blocked, dtype=np.int32),
        shape_zyx=np.asarray(shape, dtype=np.int32),
        spacing_mm=np.asarray(spacing_mm, dtype=np.float64),
        xz_index=np.asarray(xz_index, dtype=np.int32),
        liquidus_temperature=np.asarray(liquidus, dtype=np.float64),
        melted_cell_count=np.asarray(target_melted_cell_count, dtype=np.int64),
        melt_x_extent_um=np.asarray(
            target_melt["melt_x_extent_um"], dtype=np.float64
        ),
        melt_depth_um=np.asarray(
            target_melt["melt_depth_um"], dtype=np.float64
        ),
        melt_cell_count_xz=np.asarray(
            target_melt["melt_cell_count_xz"], dtype=np.int64
        ),
        touches_x_boundary=np.asarray(
            target_melt["touches_x_boundary"], dtype=bool
        ),
        touches_bottom=np.asarray(target_melt["touches_bottom"], dtype=bool),
    )
    _atomic_savez(
        reference_path,
        reference_boundary=np.asarray(reference_boundary, dtype=np.float32),
        reference_maximum_xz=np.asarray(
            reference_maximum_xz, dtype=np.float32
        ),
        shape_zyx=np.asarray(shape, dtype=np.int32),
        fixed_observation_bbox=np.asarray(
            FIXED_OBSERVATION_BBOX, dtype=np.int32
        ),
        reference_seed=np.asarray(REFERENCE_SEED, dtype=np.int32),
        reference_power_W=np.asarray(REFERENCE_POWER_W, dtype=np.float32),
        fixed_velocity_mm_per_s=np.asarray(
            FIXED_VELOCITY_MM_PER_S, dtype=np.float32
        ),
        S0=np.asarray(S0, dtype=np.float64),
        C0=np.asarray(C0, dtype=np.float64),
        B0=np.asarray(B0, dtype=np.float64),
        forward_seconds=np.asarray(reference_seconds, dtype=np.float64),
        source_commit=np.asarray(source_commit),
    )

    summary = {
        "complete": True,
        "source_commit": source_commit,
        "target_archive": target_path,
        "scalar_reference_archive": reference_path,
        "target": {
            "seed": TARGET_SEED,
            "high_power_W": HIGH_POWER_W,
            "low_power_W": LOW_POWER_W,
            "active_high_bins": 67,
            "active_low_bins": 67,
            "velocity_mm_per_s": FIXED_VELOCITY_MM_PER_S,
            "fired": target_fired,
            "blocked": target_blocked,
            "melted_cell_count": target_melted_cell_count,
            "melt_monitors": target_melt,
            "forward_seconds": target_seconds,
        },
        "scalar_reference": {
            "seed": REFERENCE_SEED,
            "power_W": REFERENCE_POWER_W,
            "velocity_mm_per_s": FIXED_VELOCITY_MM_PER_S,
            "raw_style": S0,
            "raw_content": C0,
            "boundary_mse": B0,
            "fired": reference_fired,
            "blocked": reference_blocked,
            "melt_monitors": reference_melt,
            "forward_seconds": reference_seconds,
        },
        "normalizers": {"S0": S0, "C0": C0},
        "shape_zyx": shape,
        "spacing_um": spacing_um,
        "fixed_observation_bbox": FIXED_OBSERVATION_BBOX,
        "fields_finite": fields_finite,
        "source_metadata": source_metadata,
        "orientation_count": int(
            build_orientation_bank(
                int(target_problem["config"].num_orientations), seed=1
            ).ipf_z_colors.shape[0]
        ),
    }
    _atomic_json(paths["reports"] / "target_summary.json", summary)
    print(f"target={target_path}", flush=True)
    print(f"scalar_reference={reference_path}", flush=True)
    print(f"S0={S0:.10g} C0={C0:.10g}", flush=True)
    print(
        "P_active=67x750W_then_67x250W "
        f"velocity={FIXED_VELOCITY_MM_PER_S:g}mm/s target_seed=1",
        flush=True,
    )
    print(
        f"target_fired={target_fired} target_blocked={target_blocked}",
        flush=True,
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-tesr", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    arguments = parser.parse_args()
    prepare(arguments.initial_tesr, arguments.output_dir, arguments.source_commit)


if __name__ == "__main__":
    main()
