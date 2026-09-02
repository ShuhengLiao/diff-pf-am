"""Evaluate seed-2 under the seed-1 750-to-250 W true control."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def compose_true_control_loss(style_raw, content_raw, S0, C0):
    values = np.asarray((style_raw, content_raw, S0, C0), dtype=np.float64)
    if not np.all(np.isfinite(values)) or S0 <= 0.0 or C0 <= 0.0:
        raise ValueError("true-control components and normalizers must be valid")
    weighted_style = 0.5 * float(style_raw) / float(S0)
    weighted_content = 1.5 * float(content_raw) / float(C0)
    return weighted_style, weighted_content, weighted_style + weighted_content


def evaluate(initial_tesr, target_archive, output_dir, source_commit):
    from src.pf.tasks.stochastic_gradient.run_hard_v2_mlp_time_control_50step_2um import (
        BOUNDARY_BETA,
        CAPACITY,
        FIXED_OBSERVATION_BBOX,
        N_STEPS,
        _atomic_json,
        _load_frozen_target,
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
        fixed_rectangle_observation,
    )
    from src.pf.tasks.stochastic_gradient.swiglu_time_control_2um import (
        ACTIVE_GRID_SIZE,
        FIXED_VELOCITY_MM_PER_S,
    )
    from src.pf.vgg_design import vgg_bridge

    output, paths = _prepare_output(output_dir)
    target_path = Path(target_archive).expanduser().resolve()
    target = _load_frozen_target(target_path)
    with np.load(target_path, allow_pickle=False) as archive:
        target_seed = int(archive["target_seed"])
        high_power_W = float(archive["high_power_W"])
        low_power_W = float(archive["low_power_W"])
        target_shape = tuple(int(value) for value in archive["shape_zyx"])
        target_bbox = tuple(
            int(value) for value in archive["fixed_observation_bbox"]
        )
        target_xz_index = int(archive["xz_index"])
        target_liquidus = float(archive["liquidus_temperature"])
        target_spacing_mm = tuple(float(value) for value in archive["spacing_mm"])
    checks = {
        "target_seed": target_seed == 1,
        "high_power": high_power_W == 750.0,
        "low_power": low_power_W == 250.0,
        "front_bins": np.array_equal(
            target["P_active"][:67], np.full(67, 750.0, dtype=np.float32)
        ),
        "back_bins": np.array_equal(
            target["P_active"][67:], np.full(67, 250.0, dtype=np.float32)
        ),
        "velocity": target["fixed_velocity_mm_per_s"] == 700.0,
        "normalizers": bool(
            np.all(np.isfinite((target["S0"], target["C0"])))
            and min(target["S0"], target["C0"]) > 0.0
        ),
        "bbox": target_bbox == FIXED_OBSERVATION_BBOX,
    }
    if not all(checks.values()):
        raise RuntimeError(f"invalid symmetric Target archive: {checks}")

    candidate_problem, _, source_metadata = build_different_init_problems(
        initial_tesr
    )
    candidate_problem = dict(candidate_problem)
    shape = tuple(int(value) for value in candidate_problem["shape_zyx"])
    spacing_mm = tuple(
        float(value) for value in candidate_problem["config"].spacing
    )
    spacing_um = tuple(1000.0 * value for value in spacing_mm)
    if (
        shape != target_shape
        or spacing_mm != target_spacing_mm
        or int(candidate_problem["xz_index"]) != target_xz_index
    ):
        raise RuntimeError("true-control candidate and Target domains differ")
    candidate_problem["temperature_for_process"] = make_differentiable_temperature(
        candidate_problem["centroids"],
        ACTIVE_GRID_SIZE,
        kernel=candidate_problem.get("thermal_kernel", "dense"),
        shape_zyx=shape,
        fixed_velocity_mm_per_s=FIXED_VELOCITY_MM_PER_S,
    )
    parameters = candidate_problem["parameters"]._replace(
        mean_undercooling_K=MEAN_UNDERCOOLING_K,
        std_undercooling_K=STD_UNDERCOOLING_K,
    )
    forward = make_hard_v2_forward(
        candidate_problem,
        n_steps=N_STEPS,
        capacity=CAPACITY,
        q_occ_max=Q_OCC_MAX,
    )
    compiled = jax.jit(
        lambda power: forward(power, parameters)
    ).lower(jnp.asarray(target["P_active"], dtype=jnp.float32)).compile()
    result_device, forward_seconds = _run_compiled(
        compiled, jnp.asarray(target["P_active"], dtype=jnp.float32)
    )
    result = jax.device_get(result_device)
    eta = np.asarray(result["eta"])
    maximum_temperature = np.asarray(result["maximum_temperature"])
    fields_finite = bool(
        np.asarray(result["finite"])
        and np.all(np.isfinite(eta))
        and np.all(np.isfinite(maximum_temperature))
    )
    if not fields_finite:
        raise RuntimeError("true-control forward produced non-finite fields")

    fixed_roi, bounding_box, _ = fixed_rectangle_observation(
        shape, FIXED_OBSERVATION_BBOX, spacing_um
    )
    candidate_boundary = _boundary_image(
        eta,
        shape,
        fixed_roi,
        bounding_box,
        boundary_beta=BOUNDARY_BETA,
    )
    configure_vgg_target(target["boundary"], device="cpu", vertical_flip=True)
    components = vgg_bridge.components_np(candidate_boundary[None, ...])
    style_raw = float(components["style"])
    content_raw = float(components["content"])
    weighted_style, weighted_content, total = compose_true_control_loss(
        style_raw, content_raw, target["S0"], target["C0"]
    )
    if not np.all(
        np.isfinite(
            (style_raw, content_raw, weighted_style, weighted_content, total)
        )
    ):
        raise RuntimeError("true-control VGG components are non-finite")

    maximum_xz = _hard_maximum_xz(result, shape)
    melt = xz_melt_metrics(maximum_xz, spacing_um, target_liquidus)
    fired = int(np.count_nonzero(result["state"].fired))
    blocked = int(np.count_nonzero(result["blocked"]))
    state_path = paths["numpy"] / "true_control_forward_state.npz"
    _atomic_savez(
        state_path,
        eta=eta,
        maximum_temperature=maximum_temperature,
        shape_zyx=np.asarray(shape, dtype=np.int32),
        spacing_mm=np.asarray(spacing_mm, dtype=np.float64),
        xz_index=np.asarray(target_xz_index, dtype=np.int32),
        liquidus_temperature=np.asarray(target_liquidus, dtype=np.float64),
        fixed_observation_bbox=np.asarray(
            FIXED_OBSERVATION_BBOX, dtype=np.int32
        ),
        candidate_seed=np.asarray(2, dtype=np.int32),
        target_seed=np.asarray(1, dtype=np.int32),
        P_active=np.asarray(target["P_active"], dtype=np.float32),
        fixed_velocity_mm_per_s=np.asarray(
            FIXED_VELOCITY_MM_PER_S, dtype=np.float32
        ),
        source_commit=np.asarray(str(source_commit)),
    )
    summary = {
        "complete": True,
        "reference_kind": "cross-seed true-control reference",
        "candidate_seed": 2,
        "target_seed": 1,
        "power": "750 W for first 67 bins; 250 W for last 67 bins",
        "fixed_velocity_mm_per_s": FIXED_VELOCITY_MM_PER_S,
        "target_archive": target_path,
        "S0": target["S0"],
        "C0": target["C0"],
        "style_raw": style_raw,
        "content_raw": content_raw,
        "weighted_style": weighted_style,
        "weighted_content": weighted_content,
        "L_true_control": total,
        "fired": fired,
        "blocked": blocked,
        "melt_monitors": melt,
        "fields_finite": fields_finite,
        "forward_seconds": forward_seconds,
        "forward_state": state_path,
        "source_commit": str(source_commit),
        "source_metadata": source_metadata,
    }
    _atomic_json(paths["reports"] / "true_control_summary.json", summary)
    print(f"L_true_control={total:.10g}", flush=True)
    print(
        f"style_raw={style_raw:.10g} content_raw={content_raw:.10g}",
        flush=True,
    )
    print(f"fired={fired} blocked={blocked}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-tesr", required=True, type=Path)
    parser.add_argument("--target-archive", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    arguments = parser.parse_args()
    evaluate(
        arguments.initial_tesr,
        arguments.target_archive,
        arguments.output_dir,
        arguments.source_commit,
    )


if __name__ == "__main__":
    main()
