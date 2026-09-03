"""Run one seed-2 Mozaffar alpha-0.25, 0-to-700 W hard forward."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


ALPHA = 0.25
CONTROLLER_SEED = 1
CANDIDATE_SEED = 2
POWER_SCALE_W = 350.0
EXPECTED_TARGET_COMMIT = "b44fea3f89eb4ffb80374c403a2dd03d2f31bc48"


def controller_curves():
    """Return the exact scaled-repo raw and 0-to-700 W control curves."""
    import jax.numpy as jnp

    from src.pf.tasks.stochastic_gradient import (
        analyze_controller_function_space_ablation_2um as controller,
    )
    from src.pf.tasks.stochastic_gradient.analyze_mozaffar_initialization_strength_2um import (
        initialize_scaled_mozaffar_parameters,
    )
    from src.pf.tasks.stochastic_gradient.swiglu_time_control_2um import (
        ACTIVE_GRID_SIZE,
        VISUAL_GRID_SIZE,
        normalized_time_grid,
    )

    parameters = initialize_scaled_mozaffar_parameters(CONTROLLER_SEED, ALPHA)
    tau_active = normalized_time_grid(ACTIVE_GRID_SIZE, midpoint=True)
    tau_visual = normalized_time_grid(VISUAL_GRID_SIZE, midpoint=False)

    def evaluate(tau):
        raw = controller.apply_mozaffar_repo(
            parameters, jnp.asarray(tau, dtype=jnp.float32)
        )["preactivation"]
        power = jnp.asarray(POWER_SCALE_W, dtype=raw.dtype) * (
            jnp.asarray(1.0, dtype=raw.dtype) + jnp.tanh(raw)
        )
        return np.asarray(raw, dtype=np.float32), np.asarray(
            power, dtype=np.float32
        )

    raw_active, power_active = evaluate(tau_active)
    raw_visual, power_visual = evaluate(tau_visual)
    if power_active.shape != (ACTIVE_GRID_SIZE,) or not np.all(
        np.isfinite(power_active)
    ):
        raise RuntimeError("Mozaffar active power curve is invalid")
    if np.min(power_active) <= 0.0 or np.max(power_active) >= 700.0:
        raise RuntimeError("Mozaffar active power unexpectedly reached a bound")
    return {
        "tau_active": np.asarray(tau_active, dtype=np.float32),
        "tau_visual": np.asarray(tau_visual, dtype=np.float32),
        "raw_active": raw_active,
        "raw_visual": raw_visual,
        "P_active": power_active,
        "P_visual": power_visual,
    }


def power_statistics(raw, power):
    raw = np.asarray(raw, dtype=np.float32)
    power = np.asarray(power, dtype=np.float32)
    if raw.shape != (134,) or power.shape != (134,):
        raise ValueError("controller statistics require 134 active bins")
    front = float(np.mean(power[:67]))
    back = float(np.mean(power[67:]))
    return {
        "raw_min": float(np.min(raw)),
        "raw_mean": float(np.mean(raw)),
        "raw_max": float(np.max(raw)),
        "P_min_W": float(np.min(power)),
        "P_mean_W": float(np.mean(power)),
        "P_max_W": float(np.max(power)),
        "P_std_W": float(np.std(power)),
        "P_peak_to_peak_W": float(np.ptp(power)),
        "P_front_mean_W": front,
        "P_back_mean_W": back,
        "P_front_minus_back_W": front - back,
    }


def load_target_contract(path):
    """Load and validate the retained seed-1 500-to-100 W Target contract."""
    from src.pf.tasks.stochastic_gradient.run_hard_v2_mlp_time_control_50step_2um import (
        FIXED_OBSERVATION_BBOX,
    )
    from src.pf.tasks.stochastic_gradient.swiglu_time_control_2um import (
        ACTIVE_GRID_SIZE,
        FIXED_VELOCITY_MM_PER_S,
    )

    required = (
        "target_eta",
        "target_maximum_temperature",
        "target_P_active",
        "target_P_visual",
        "tau_visual",
        "fixed_velocity_mm_per_s",
        "target_seed",
        "shape_zyx",
        "spacing_mm",
        "xz_index",
        "liquidus_temperature",
        "fixed_observation_bbox",
        "source_commit",
        "fired",
        "blocked",
        "melt_x_extent_um",
        "melt_depth_um",
        "melt_cell_count_xz",
        "touches_x_boundary",
        "touches_bottom",
    )
    target_path = Path(path).expanduser().resolve()
    with np.load(target_path, allow_pickle=False) as archive:
        missing = [name for name in required if name not in archive.files]
        if missing:
            raise RuntimeError(f"Target archive is missing {missing}")
        target = {name: np.asarray(archive[name]) for name in required}

    shape = tuple(int(value) for value in target["shape_zyx"])
    spacing_mm = tuple(float(value) for value in target["spacing_mm"])
    power = np.asarray(target["target_P_active"], dtype=np.float32)
    cells = int(np.prod(shape))
    checks = {
        "seed_1": int(target["target_seed"]) == 1,
        "front_500_W": np.array_equal(
            power[:67], np.full(67, 500.0, dtype=np.float32)
        ),
        "back_100_W": np.array_equal(
            power[67:], np.full(67, 100.0, dtype=np.float32)
        ),
        "velocity_700": float(target["fixed_velocity_mm_per_s"])
        == FIXED_VELOCITY_MM_PER_S,
        "shape": shape == (50, 100, 260),
        "spacing_2um": np.allclose(
            spacing_mm, (0.002, 0.002, 0.002), rtol=0.0, atol=1.0e-12
        ),
        "bbox": tuple(int(value) for value in target["fixed_observation_bbox"])
        == FIXED_OBSERVATION_BBOX,
        "source": str(target["source_commit"].item())
        == EXPECTED_TARGET_COMMIT,
        "eta_shape": target["target_eta"].shape[0] == cells,
        "temperature_shape": target["target_maximum_temperature"].shape
        == (cells,),
        "visual_shape": target["target_P_visual"].shape
        == target["tau_visual"].shape
        == (257,),
        "finite": bool(
            np.all(np.isfinite(target["target_eta"]))
            and np.all(np.isfinite(target["target_maximum_temperature"]))
        ),
    }
    if power.shape != (ACTIVE_GRID_SIZE,) or not all(checks.values()):
        raise RuntimeError(f"invalid retained 500-to-100 W Target: {checks}")
    target.update(
        {
            "path": target_path,
            "shape_zyx": shape,
            "spacing_mm": spacing_mm,
            "xz_index": int(target["xz_index"]),
            "liquidus_temperature": float(target["liquidus_temperature"]),
            "fixed_observation_bbox": tuple(
                int(value) for value in target["fixed_observation_bbox"]
            ),
        }
    )
    return target


def run(initial_tesr, target_archive, output_dir, source_commit):
    from src.pf.tasks.stochastic_gradient.run_hard_v2_mlp_time_control_50step_2um import (
        CAPACITY,
        FIXED_OBSERVATION_BBOX,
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
    from src.pf.ss316l_design.roi_vgg_design import make_differentiable_temperature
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
    from src.pf.tasks.stochastic_gradient.swiglu_time_control_2um import (
        ACTIVE_GRID_SIZE,
        FIXED_VELOCITY_MM_PER_S,
    )

    _, paths = _prepare_output(output_dir)
    target = load_target_contract(target_archive)
    curves = controller_curves()
    statistics = power_statistics(curves["raw_active"], curves["P_active"])

    problem, _, _ = build_different_init_problems(initial_tesr)
    problem = dict(problem)
    shape = tuple(int(value) for value in problem["shape_zyx"])
    spacing_mm = tuple(float(value) for value in problem["config"].spacing)
    spacing_um = tuple(1000.0 * value for value in spacing_mm)
    xz_index = int(problem["xz_index"])
    liquidus = float(problem["config"].nucleation.liquidus_temperature)
    checks = {
        "shape": shape == target["shape_zyx"],
        "spacing": spacing_mm == target["spacing_mm"],
        "xz_index": xz_index == target["xz_index"],
        "liquidus": liquidus == target["liquidus_temperature"],
        "bbox": target["fixed_observation_bbox"] == FIXED_OBSERVATION_BBOX,
        "active_bins": curves["P_active"].shape == (ACTIVE_GRID_SIZE,),
    }
    if not all(checks.values()):
        raise RuntimeError(f"Init and retained Target contracts differ: {checks}")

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
    hard_forward = make_hard_v2_forward(
        problem, n_steps=N_STEPS, capacity=CAPACITY, q_occ_max=Q_OCC_MAX
    )
    power_device = jnp.asarray(curves["P_active"], dtype=jnp.float32)
    compiled = jax.jit(lambda power: hard_forward(power, parameters)).lower(
        power_device
    ).compile()
    result_device, forward_seconds = _run_compiled(compiled, power_device)
    result = jax.device_get(result_device)

    eta = np.asarray(result["eta"])
    maximum_temperature = np.asarray(result["maximum_temperature"])
    fields_finite = bool(
        np.asarray(result["finite"])
        and np.all(np.isfinite(eta))
        and np.all(np.isfinite(maximum_temperature))
    )
    if not fields_finite:
        raise RuntimeError("Mozaffar alpha-0.25 Init forward produced nonfinite fields")

    maximum_xz = _hard_maximum_xz(result, shape)
    melt = xz_melt_metrics(maximum_xz, spacing_um, liquidus)
    fired = int(np.count_nonzero(result["state"].fired))
    blocked = int(np.count_nonzero(result["blocked"]))
    melted_cell_count = int(np.count_nonzero(maximum_temperature >= liquidus))
    colors = np.asarray(
        build_orientation_bank(
            int(problem["config"].num_orientations), seed=1
        ).ipf_z_colors,
        dtype=np.float32,
    )
    state_path = paths["numpy"] / "mozaffar025_0700_init_forward_state.npz"
    _atomic_savez(
        state_path,
        eta=eta,
        maximum_temperature=maximum_temperature,
        colors=colors,
        tau_active=curves["tau_active"],
        tau_visual=curves["tau_visual"],
        raw_active=curves["raw_active"],
        raw_visual=curves["raw_visual"],
        P_active=curves["P_active"],
        P_visual=curves["P_visual"],
        controller_alpha=np.asarray(ALPHA, dtype=np.float32),
        controller_seed=np.asarray(CONTROLLER_SEED, dtype=np.int32),
        power_scale_W=np.asarray(POWER_SCALE_W, dtype=np.float32),
        fixed_velocity_mm_per_s=np.asarray(
            FIXED_VELOCITY_MM_PER_S, dtype=np.float32
        ),
        candidate_seed=np.asarray(CANDIDATE_SEED, dtype=np.int32),
        target_seed=np.asarray(1, dtype=np.int32),
        shape_zyx=np.asarray(shape, dtype=np.int32),
        spacing_mm=np.asarray(spacing_mm, dtype=np.float64),
        xz_index=np.asarray(xz_index, dtype=np.int32),
        liquidus_temperature=np.asarray(liquidus, dtype=np.float64),
        fixed_observation_bbox=np.asarray(FIXED_OBSERVATION_BBOX, dtype=np.int32),
        source_commit=np.asarray(str(source_commit)),
    )
    summary = {
        "complete": True,
        "kind": "seed-2 Mozaffar alpha-0.25 0-to-700 W pure hard forward",
        "controller": {
            "architecture": "3-50-50-1",
            "activation": "tanh-tanh-tanh",
            "repository_initialization": True,
            "seed": CONTROLLER_SEED,
            "alpha": ALPHA,
            "physical_mapping": "P=350*(1+tanh(raw))",
            "power_bounds_W": [0.0, 700.0],
            "statistics": statistics,
        },
        "candidate_seed": CANDIDATE_SEED,
        "target_seed": 1,
        "fixed_velocity_mm_per_s": FIXED_VELOCITY_MM_PER_S,
        "fixed_observation_bbox": FIXED_OBSERVATION_BBOX,
        "shape_zyx": shape,
        "spacing_um": spacing_um,
        "fields_finite": fields_finite,
        "fired": fired,
        "blocked": blocked,
        "melted_cell_count": melted_cell_count,
        "melt_monitors": melt,
        "forward_seconds": forward_seconds,
        "forward_state": state_path,
        "target_archive": target["path"],
        "target": {
            "source_commit": EXPECTED_TARGET_COMMIT,
            "fired": int(target["fired"]),
            "blocked": int(target["blocked"]),
            "melt_monitors": {
                "melt_x_extent_um": float(target["melt_x_extent_um"]),
                "melt_depth_um": float(target["melt_depth_um"]),
                "melt_cell_count_xz": int(target["melt_cell_count_xz"]),
                "touches_x_boundary": bool(target["touches_x_boundary"]),
                "touches_bottom": bool(target["touches_bottom"]),
            },
        },
        "source_commit": str(source_commit),
    }
    summary_path = paths["reports"] / "summary.json"
    _atomic_json(summary_path, summary)
    print(
        "controller="
        + " ".join(f"{key}={value:.9g}" for key, value in statistics.items()),
        flush=True,
    )
    print(f"state={state_path}", flush=True)
    print(f"target={target['path']}", flush=True)
    print(f"fired={fired} blocked={blocked}", flush=True)
    print(
        "melt_extent_depth_cells_xz="
        f"{melt['melt_x_extent_um']:.1f},"
        f"{melt['melt_depth_um']:.1f},"
        f"{melt['melt_cell_count_xz']}",
        flush=True,
    )
    print(f"summary={summary_path}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-tesr", required=True, type=Path)
    parser.add_argument("--target-archive", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    arguments = parser.parse_args()
    run(
        arguments.initial_tesr,
        arguments.target_archive,
        arguments.output_dir,
        arguments.source_commit,
    )


if __name__ == "__main__":
    main()
