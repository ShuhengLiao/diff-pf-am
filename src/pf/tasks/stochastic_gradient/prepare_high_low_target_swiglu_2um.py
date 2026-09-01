"""Prepare the frozen High-to-Low target from the completed forward screen."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def prepare(screening_artifact, initial_tesr, output_dir):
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
    from src.pf.ss316l_design.roi_vgg_design import (
        configure_vgg_target,
        make_differentiable_temperature,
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
        VISUAL_GRID_SIZE,
        high_low_target_power,
        normalized_time_grid,
    )
    from src.pf.vgg_design import vgg_bridge

    screening_artifact = Path(screening_artifact).expanduser().resolve()
    with np.load(screening_artifact, allow_pickle=False) as archive:
        profile_index = int(archive["profile_index"])
        profile_slug = str(archive["profile_slug"])
        profile_name = str(archive["profile_name"])
        tau_active = np.asarray(archive["tau_active"], dtype=np.float32)
        tau_visual = np.asarray(archive["tau_visual"], dtype=np.float32)
        target_P_active = np.asarray(archive["P_active"], dtype=np.float32)
        target_P_visual = np.asarray(archive["P_visual"], dtype=np.float32)
        target_eta = np.asarray(archive["eta"])
        target_maximum_temperature = np.asarray(
            archive["maximum_temperature"]
        )
        target_boundary = np.asarray(archive["roi_boundary"], dtype=np.float32)
        shape = tuple(int(value) for value in archive["shape_zyx"])
        screening_bbox = tuple(
            int(value) for value in archive["fixed_observation_bbox"]
        )
        liquidus = float(archive["liquidus_temperature"])

    expected_tau_active = normalized_time_grid(ACTIVE_GRID_SIZE, midpoint=True)
    expected_tau_visual = normalized_time_grid(VISUAL_GRID_SIZE, midpoint=False)
    expected_P_active = np.asarray(
        high_low_target_power(jnp.asarray(expected_tau_active)), dtype=np.float32
    )
    expected_P_visual = np.asarray(
        high_low_target_power(jnp.asarray(expected_tau_visual)), dtype=np.float32
    )
    expected_cells = int(np.prod(shape))
    screening_checks = {
        "profile": profile_index == 6
        and profile_slug == "high_to_low"
        and profile_name == "High to Low",
        "shape": shape == (50, 100, 260),
        "bbox": screening_bbox == FIXED_OBSERVATION_BBOX,
        "active_grid": np.array_equal(tau_active, expected_tau_active),
        "visual_grid": np.array_equal(tau_visual, expected_tau_visual),
        "active_power": np.array_equal(target_P_active, expected_P_active),
        "visual_power": np.array_equal(target_P_visual, expected_P_visual),
        "eta": target_eta.shape[0] == expected_cells
        and np.all(np.isfinite(target_eta)),
        "maximum_temperature": target_maximum_temperature.shape
        == (expected_cells,)
        and np.all(np.isfinite(target_maximum_temperature)),
        "boundary": np.all(np.isfinite(target_boundary)),
    }
    if not all(screening_checks.values()):
        raise RuntimeError(f"invalid High-to-Low screening artifact: {screening_checks}")

    output, paths = _prepare_output(output_dir)
    problem, _, source_metadata = build_different_init_problems(initial_tesr)
    candidate_shape = tuple(int(value) for value in problem["shape_zyx"])
    spacing_um = tuple(
        1000.0 * float(value) for value in problem["config"].spacing
    )
    if candidate_shape != shape:
        raise RuntimeError("candidate and frozen Target domains differ")
    problem = dict(problem)
    problem["temperature_for_process"] = make_differentiable_temperature(
        problem["centroids"],
        ACTIVE_GRID_SIZE,
        kernel=problem.get("thermal_kernel", "dense"),
        shape_zyx=shape,
        fixed_velocity_mm_per_s=FIXED_VELOCITY_MM_PER_S,
    )
    parameters = problem["parameters"]._replace(
        mean_undercooling_K=MEAN_UNDERCOOLING_K,
        std_undercooling_K=STD_UNDERCOOLING_K,
    )
    reference_forward = make_hard_v2_forward(
        problem, n_steps=N_STEPS, capacity=CAPACITY, q_occ_max=Q_OCC_MAX
    )
    reference_compiled = jax.jit(
        lambda process: reference_forward(process, parameters)
    ).lower(jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)).compile()
    reference_device, reference_seconds = _run_compiled(
        reference_compiled, jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)
    )
    reference = jax.device_get(reference_device)
    fixed_roi, bounding_box, _ = fixed_rectangle_observation(
        shape, FIXED_OBSERVATION_BBOX, spacing_um
    )
    reference_boundary = _boundary_image(
        reference["eta"],
        shape,
        fixed_roi,
        bounding_box,
        boundary_beta=BOUNDARY_BETA,
    )
    if reference_boundary.shape != target_boundary.shape:
        raise RuntimeError("reference and Target ROI boundary shapes differ")
    configure_vgg_target(target_boundary, device="cpu", vertical_flip=True)
    reference_components = vgg_bridge.components_np(reference_boundary[None, ...])
    S0 = float(reference_components["style"])
    C0 = float(reference_components["content"])
    B0 = float(_boundary_mse(reference_boundary, target_boundary))
    if not np.all(np.isfinite((S0, C0, B0))) or min(S0, C0, B0) <= 0.0:
        raise RuntimeError("High-to-Low normalizers must be finite and positive")

    target_path = paths["numpy"] / "high_low_target.npz"
    _atomic_savez(
        target_path,
        target_eta=target_eta,
        target_maximum_temperature=target_maximum_temperature,
        target_boundary=target_boundary,
        tau_active=tau_active,
        tau_visual=tau_visual,
        target_P_active=target_P_active,
        target_P_visual=target_P_visual,
        fixed_velocity_mm_per_s=np.asarray(
            FIXED_VELOCITY_MM_PER_S, dtype=np.float32
        ),
        S0=np.asarray(S0, dtype=np.float64),
        C0=np.asarray(C0, dtype=np.float64),
    )
    summary = {
        "complete": True,
        "target": "High to Low",
        "target_initial_structure": "neper_seed_1",
        "candidate_initial_structure": "neper_seed_2",
        "screening_checks": screening_checks,
        "normalizers": {"S0": S0, "C0": C0, "B0": B0},
        "fixed_velocity_mm_per_s": FIXED_VELOCITY_MM_PER_S,
        "target_power": {
            "minimum_W": float(np.min(target_P_active)),
            "mean_W": float(np.mean(target_P_active)),
            "maximum_W": float(np.max(target_P_active)),
        },
        "target_melted_cell_count": int(
            np.count_nonzero(target_maximum_temperature >= liquidus)
        ),
        "reference_forward_seconds": reference_seconds,
        "source_metadata": source_metadata,
        "target_file": target_path,
    }
    _atomic_json(paths["reports"] / "target_summary.json", summary)
    print(f"target={target_path}", flush=True)
    print(f"S0={S0:.10g} C0={C0:.10g} B0={B0:.10g}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screening-artifact", required=True, type=Path)
    parser.add_argument("--initial-tesr", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    arguments = parser.parse_args()
    prepare(
        arguments.screening_artifact,
        arguments.initial_tesr,
        arguments.output_dir,
    )


if __name__ == "__main__":
    main()
