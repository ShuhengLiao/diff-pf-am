"""Generate the frozen seed-1 cosine target for the 2 um power-MLP A/B."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def generate(initial_tesr, output_dir):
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
    from src.pf.tasks.stochastic_gradient.mlp_time_control_2um import (
        ACTIVE_GRID_SIZE,
        FIXED_VELOCITY_MM_PER_S,
        VISUAL_GRID_SIZE,
        _atomic_savez,
        cosine_target_power,
        normalized_time_grid,
    )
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
    from src.pf.vgg_design import vgg_bridge

    output, paths = _prepare_output(output_dir)
    problem, target_problem, source_metadata = build_different_init_problems(
        initial_tesr
    )
    shape = tuple(int(value) for value in problem["shape_zyx"])
    spacing_um = tuple(
        1000.0 * float(value) for value in problem["config"].spacing
    )
    if shape != (50, 100, 260) or not np.allclose(
        spacing_um, (2.0, 2.0, 2.0), rtol=0.0, atol=1.0e-9
    ):
        raise RuntimeError("cosine target requires the frozen 2 um reduced domain")

    problem = dict(problem)
    target_problem = dict(target_problem)
    for current in (problem, target_problem):
        current["temperature_for_process"] = make_differentiable_temperature(
            current["centroids"],
            ACTIVE_GRID_SIZE,
            kernel=current.get("thermal_kernel", "dense"),
            shape_zyx=shape,
            fixed_velocity_mm_per_s=FIXED_VELOCITY_MM_PER_S,
        )

    parameters = problem["parameters"]._replace(
        mean_undercooling_K=MEAN_UNDERCOOLING_K,
        std_undercooling_K=STD_UNDERCOOLING_K,
    )
    target_parameters = target_problem["parameters"]._replace(
        mean_undercooling_K=MEAN_UNDERCOOLING_K,
        std_undercooling_K=STD_UNDERCOOLING_K,
    )
    tau_active = normalized_time_grid(ACTIVE_GRID_SIZE, midpoint=True)
    tau_visual = normalized_time_grid(VISUAL_GRID_SIZE, midpoint=False)
    target_P_active = np.asarray(
        cosine_target_power(jnp.asarray(tau_active)), dtype=np.float32
    )
    target_P_visual = np.asarray(
        cosine_target_power(jnp.asarray(tau_visual)), dtype=np.float32
    )

    reference_forward = make_hard_v2_forward(
        problem, n_steps=N_STEPS, capacity=CAPACITY, q_occ_max=Q_OCC_MAX
    )
    target_forward = make_hard_v2_forward(
        target_problem, n_steps=N_STEPS, capacity=CAPACITY, q_occ_max=Q_OCC_MAX
    )
    reference_compiled = jax.jit(
        lambda process: reference_forward(process, parameters)
    ).lower(jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)).compile()
    target_compiled = jax.jit(
        lambda power: target_forward(power, target_parameters)
    ).lower(jnp.asarray(target_P_active)).compile()
    reference_device, reference_seconds = _run_compiled(
        reference_compiled, jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)
    )
    target_device, target_seconds = _run_compiled(
        target_compiled, jnp.asarray(target_P_active)
    )
    reference = jax.device_get(reference_device)
    target = jax.device_get(target_device)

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
    target_boundary = _boundary_image(
        target["eta"],
        shape,
        fixed_roi,
        bounding_box,
        boundary_beta=BOUNDARY_BETA,
    )
    configure_vgg_target(target_boundary, device="cpu", vertical_flip=True)
    reference_components = vgg_bridge.components_np(reference_boundary[None, ...])
    S0 = float(reference_components["style"])
    C0 = float(reference_components["content"])
    B0 = float(_boundary_mse(reference_boundary, target_boundary))

    eta = np.asarray(target["eta"])
    maximum_temperature = np.asarray(target["maximum_temperature"])
    liquidus = float(target_problem["config"].nucleation.liquidus_temperature)
    melted_count = int(np.count_nonzero(maximum_temperature >= liquidus))
    checks = {
        "power_finite": bool(np.all(np.isfinite(target_P_active))),
        "power_in_design_range": bool(
            np.min(target_P_active) >= 200.0
            and np.max(target_P_active) <= 400.0
        ),
        "target_fields_finite": bool(
            np.all(np.isfinite(eta))
            and np.all(np.isfinite(maximum_temperature))
        ),
        "target_melt_nonempty": bool(melted_count > 0),
        "normalizers_positive": bool(S0 > 0.0 and C0 > 0.0),
    }
    if not all(checks.values()):
        raise RuntimeError(f"cosine target forward failed: {checks}")

    target_path = paths["numpy"] / "cosine_target.npz"
    _atomic_savez(
        target_path,
        target_eta=eta,
        target_maximum_temperature=maximum_temperature,
        target_boundary=np.asarray(target_boundary),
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
        "passed": True,
        "checks": checks,
        "target_process": "P(tau)=300+100*cos(2*pi*tau) W",
        "fixed_velocity_mm_per_s": FIXED_VELOCITY_MM_PER_S,
        "target_power": {
            "minimum_W": float(np.min(target_P_active)),
            "mean_W": float(np.mean(target_P_active)),
            "maximum_W": float(np.max(target_P_active)),
        },
        "normalizers": {"S0": S0, "C0": C0},
        "boundary_monitor_B0": B0,
        "melted_cell_count": melted_count,
        "source_metadata": source_metadata,
        "timing": {
            "reference_forward_seconds": reference_seconds,
            "target_forward_seconds": target_seconds,
        },
        "target_file": target_path,
    }
    _atomic_json(paths["reports"] / "target_summary.json", summary)
    print(f"target={target_path}", flush=True)
    print(f"S0={S0:.9g} C0={C0:.9g}", flush=True)
    print(
        "P_min_mean_max="
        f"{np.min(target_P_active):.6f},"
        f"{np.mean(target_P_active):.6f},"
        f"{np.max(target_P_active):.6f}",
        flush=True,
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-tesr", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    arguments = parser.parse_args()
    generate(arguments.initial_tesr, arguments.output_dir)


if __name__ == "__main__":
    main()
