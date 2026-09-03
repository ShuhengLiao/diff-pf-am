"""Common 2 um power-only MLP implementation for time-only and Joint-ST."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import time

import numpy as np


N_STEPS = 14167
N_UPDATES = 50
LEARNING_RATE = 0.1
BETA1 = 0.9
BETA2 = 0.999
ADAM_EPSILON = 1.0e-8
BOUNDARY_BETA = 10.0
CAPACITY = 16
FIXED_OBSERVATION_BBOX = (0, 50, 4, 253)
INITIAL_PROCESS = (190.0, 700.0)
TARGET_PROCESS = (310.0, 300.0)
TRIANGULAR_DELTA = 0.015
BASELINE_NORMALIZERS = np.asarray(
    (17.94166374206543, 28.990619659423828, 0.23594711837678445),
    dtype=np.float64,
)
FP32_PARITY_RTOL = 5.0e-6
FP32_PARITY_ATOL = 2.0e-7
FP32_LOSS_PARITY_RTOL = 1.0e-5
EXPECTED_SCALAR_REFERENCE_LOSS = 2.0
CSV_FIELDS = (
    "update",
    "L_VGG",
    "style_loss_raw",
    "content_loss_raw",
    "boundary_mse_raw",
    "style_hat",
    "content_hat",
    "boundary_hat",
    "S0",
    "C0",
    "B0",
    "mask_hat",
    "melt_guard",
    "fired",
    "blocked",
    "maximum_opportunities",
    "P_min",
    "P_max",
    "P_mean",
    "P_std",
    "P_peak_to_peak",
    "P_front_mean",
    "P_back_mean",
    "P_front_minus_back",
    "grad_P_mlp_norm",
    "gradient_runtime_seconds",
    "state_wall_seconds",
    "melt_x_extent_um",
    "melt_depth_um",
    "melt_cell_count_xz",
    "touches_x_boundary",
    "touches_bottom",
    "software_valid",
    "best_L_VGG_so_far",
    "best_update_so_far",
)


def configure_global_fp32():
    """Set the formal 2 um precision contract before project/JAX imports."""
    import jax

    jax.config.update("jax_enable_x64", False)
    if jax.config.jax_enable_x64:
        raise RuntimeError("2 um production requires global FP32")


def _jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value


def _atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _atomic_csv(path, rows, *, fieldnames=CSV_FIELDS):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _prepare_output(output_dir):
    output = Path(output_dir).expanduser().resolve()
    live_log = output / "logs" / "run.log"
    if output.exists():
        existing = [
            path
            for path in output.rglob("*")
            if path.is_file() and path != live_log
        ]
        if existing:
            raise FileExistsError(f"refusing to overwrite nonempty {output}")
    paths = {
        name: output / name
        for name in ("logs", "reports", "numpy", "checkpoints", "figures")
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return output, paths


def _run_compiled(compiled, *arguments):
    started = time.perf_counter()
    result = compiled(*arguments)
    leaves = []
    try:
        import jax

        leaves = jax.tree_util.tree_leaves(result)
    except TypeError:
        pass
    for leaf in leaves:
        block = getattr(leaf, "block_until_ready", None)
        if block is not None:
            block()
            break
    return result, time.perf_counter() - started


def _morphology_ids(result):
    eta = np.asarray(result["eta"])
    return np.argmax(eta, axis=-1).astype(np.int16)


def _hard_counts(result):
    return {
        "fired": int(np.count_nonzero(result["state"].fired)),
        "blocked": int(np.count_nonzero(result["blocked"])),
    }


def _validate_complete_history_lengths(
    parameter_history, rows, control_history_lengths
):
    expected_state_count = N_UPDATES + 1
    if (
        len(parameter_history) != expected_state_count
        or len(rows) != expected_state_count
        or control_history_lengths
        != (expected_state_count,) * len(control_history_lengths)
    ):
        raise RuntimeError(
            f"complete run must contain exactly u0 through u{N_UPDATES}"
        )


def _load_frozen_target(path):
    """Load one frozen morphology target and its Style/Content scales."""
    with np.load(Path(path), allow_pickle=False) as archive:
        return {
            "eta": np.asarray(archive["target_eta"]),
            "maximum_temperature": np.asarray(
                archive["target_maximum_temperature"]
            ),
            "boundary": np.asarray(archive["target_boundary"]),
            "tau_active": np.asarray(archive["tau_active"], dtype=np.float32),
            "tau_visual": np.asarray(archive["tau_visual"], dtype=np.float32),
            "P_active": np.asarray(archive["target_P_active"], dtype=np.float32),
            "P_visual": np.asarray(archive["target_P_visual"], dtype=np.float32),
            "fixed_velocity_mm_per_s": float(
                archive["fixed_velocity_mm_per_s"]
            ),
            "S0": float(archive["S0"]),
            "C0": float(archive["C0"]),
        }


_load_cosine_target = _load_frozen_target


def _load_scalar_reference(path):
    """Load the retained seed-2 190 W reference used for normalization."""
    with np.load(Path(path), allow_pickle=False) as archive:
        return {
            "boundary": np.asarray(archive["reference_boundary"]),
            "maximum_xz": np.asarray(archive["reference_maximum_xz"]),
            "shape_zyx": tuple(int(value) for value in archive["shape_zyx"]),
            "fixed_observation_bbox": tuple(
                int(value) for value in archive["fixed_observation_bbox"]
            ),
            "reference_seed": int(archive["reference_seed"]),
            "reference_power_W": float(archive["reference_power_W"]),
            "fixed_velocity_mm_per_s": float(
                archive["fixed_velocity_mm_per_s"]
            ),
            "forward_seconds": float(archive["forward_seconds"]),
        }


def _default_controller_module():
    from src.pf.tasks.stochastic_gradient import mlp_time_control_2um

    return mlp_time_control_2um


def _csv_fields_for_controller(controller_module):
    gradient_field = getattr(
        controller_module, "GRADIENT_NORM_FIELD", "grad_P_mlp_norm"
    )
    fields = [
        gradient_field if name == "grad_P_mlp_norm" else name
        for name in CSV_FIELDS
    ]
    extra_fields = tuple(
        getattr(controller_module, "EXTRA_CSV_FIELDS", ())
    )
    if extra_fields:
        insertion = fields.index(gradient_field)
        fields[insertion:insertion] = extra_fields
    return tuple(fields)


def _save_startup_npz(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **payload)
    os.replace(temporary, path)


def compare_startup_artifacts(left_path, right_path):
    """Compare the two forward-only startup artifacts before either backward."""
    exact_fields = (
        "tau_active",
        "tau_visual",
        "MLP_P_W1",
        "MLP_P_b1",
        "MLP_P_W2",
        "MLP_P_b2",
        "MLP_P_W3",
        "MLP_P_b3",
        "source_x",
        "morphology_ids",
        "melted",
        "fired",
        "blocked",
    )
    close_array_fields = ("P_active", "P_query")
    scalar_fields = (
        "fixed_velocity_mm_per_s",
        "scan_time_s",
        "emission_dt",
        "laser_endpoint",
        "S0",
        "C0",
        "B0",
    )
    checks = {}
    with np.load(Path(left_path), allow_pickle=False) as left, np.load(
        Path(right_path), allow_pickle=False
    ) as right:
        for name in exact_fields:
            checks[name] = bool(np.array_equal(left[name], right[name]))
        for name in close_array_fields:
            checks[name] = bool(
                np.allclose(
                    left[name],
                    right[name],
                    rtol=FP32_PARITY_RTOL,
                    atol=FP32_PARITY_ATOL,
                )
            )
        for name in scalar_fields:
            checks[name] = bool(
                np.isclose(
                    float(left[name]),
                    float(right[name]),
                    rtol=FP32_PARITY_RTOL,
                    atol=FP32_PARITY_ATOL,
                )
            )
        checks["u0_loss"] = bool(
            np.isclose(
                float(left["u0_loss"]),
                float(right["u0_loss"]),
                rtol=FP32_LOSS_PARITY_RTOL,
                atol=FP32_PARITY_ATOL,
            )
        )
    return {"passed": bool(all(checks.values())), "checks": checks}


def _build_experiment(
    initial_tesr,
    *,
    target_archive,
    reference_archive,
    backward_kind,
    remat_mode,
    remat_chunk_steps,
    remat_inner_steps,
    remat_chunks_per_block,
    compile_gradient,
    controller_module=None,
    vgg_preprocessing="current",
    vgg_normalizers=None,
):
    import jax
    import jax.numpy as jnp

    from src.pf.gaussian_nucleation.hard_v2.backward_solver import (
        make_hard_v2_backward_forward,
    )
    from src.pf.gaussian_nucleation.hard_v2.solver import make_hard_v2_forward
    from src.pf.ss316l_design.roi_vgg_design import (
        configure_vgg_target,
        make_differentiable_temperature,
        melt_soft_mask,
        roi_soft_boundary,
    )
    from src.pf.tasks.stochastic_gradient.hard_v2_real_target_vgg_induction_long import (
        _hard_maximum_xz,
        center_xz_artificial_boundary_mask,
        make_center_xz_thermal_monitor,
        melt_guard_from_xz_maximum,
    )
    from src.pf.tasks.stochastic_gradient.run_hard_v2_backward_comparison_5um import (
        MEAN_UNDERCOOLING_K,
        Q_OCC_MAX,
        STD_UNDERCOOLING_K,
        _eta_xz,
    )
    from src.pf.tasks.stochastic_gradient.run_hard_v2_fixed_bbox_different_init_50step_2um import (
        build_different_init_problems,
    )
    from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
        CONTENT_HEAVY_VGG_MORPHOLOGY_WEIGHTS,
        _boundary_image,
        _boundary_mse,
        fixed_rectangle_observation,
        normalized_image_components,
        normalized_mask_mse,
    )
    from src.pf.vgg_design import vgg_bridge

    controller = (
        _default_controller_module()
        if controller_module is None
        else controller_module
    )
    ACTIVE_GRID_SIZE = controller.ACTIVE_GRID_SIZE
    FIXED_VELOCITY_MM_PER_S = controller.FIXED_VELOCITY_MM_PER_S
    VISUAL_GRID_SIZE = controller.VISUAL_GRID_SIZE
    active_power_schedule = controller.active_power_schedule
    control_curves = controller.control_curves
    initialize_mlp_parameters = controller.initialize_mlp_parameters
    normalized_time_grid = controller.normalized_time_grid

    if backward_kind not in ("time_only", "triangular_joint"):
        raise ValueError("backward kind must be time_only or triangular_joint")
    if remat_mode not in ("two_level", "three_level"):
        raise ValueError("MLP run requires two_level or three_level remat")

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
        raise RuntimeError("MLP run requires the frozen 2 um reduced domain")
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
    target_parameters = target_problem["parameters"]._replace(
        mean_undercooling_K=MEAN_UNDERCOOLING_K,
        std_undercooling_K=STD_UNDERCOOLING_K,
    )
    tau_active_host = normalized_time_grid(ACTIVE_GRID_SIZE, midpoint=True)
    tau_visual_host = normalized_time_grid(VISUAL_GRID_SIZE, midpoint=False)
    tau_active = jnp.asarray(tau_active_host)
    tau_visual = jnp.asarray(tau_visual_host)
    initial_parameters = initialize_mlp_parameters()
    initial_power = active_power_schedule(initial_parameters, tau_active)
    frozen_target = (
        None if target_archive is None else _load_frozen_target(target_archive)
    )
    scalar_reference = (
        None
        if reference_archive is None
        else _load_scalar_reference(reference_archive)
    )
    if frozen_target is not None:
        if not np.array_equal(frozen_target["tau_active"], tau_active_host):
            raise RuntimeError("frozen target active grid changed")
        if not np.array_equal(frozen_target["tau_visual"], tau_visual_host):
            raise RuntimeError("frozen target visualization grid changed")
        if frozen_target["fixed_velocity_mm_per_s"] != FIXED_VELOCITY_MM_PER_S:
            raise RuntimeError("frozen target velocity must be 700 mm/s")
        if frozen_target["eta"].shape[0] != int(np.prod(shape)):
            raise RuntimeError("frozen target eta does not match the 2 um domain")
        if frozen_target["maximum_temperature"].shape != (int(np.prod(shape)),):
            raise RuntimeError("frozen target temperature does not match the domain")
    if scalar_reference is not None:
        reference_checks = {
            "shape": scalar_reference["shape_zyx"] == shape,
            "bbox": scalar_reference["fixed_observation_bbox"]
            == FIXED_OBSERVATION_BBOX,
            "seed": scalar_reference["reference_seed"] == 2,
            "power": scalar_reference["reference_power_W"] == INITIAL_PROCESS[0],
            "velocity": scalar_reference["fixed_velocity_mm_per_s"]
            == INITIAL_PROCESS[1],
            "boundary_shape": scalar_reference["boundary"].shape == (101, 499),
            "maximum_xz_shape": scalar_reference["maximum_xz"].shape
            == (shape[0], shape[2]),
            "finite": bool(
                np.all(np.isfinite(scalar_reference["boundary"]))
                and np.all(np.isfinite(scalar_reference["maximum_xz"]))
            ),
        }
        if not all(reference_checks.values()):
            raise RuntimeError(
                f"invalid retained scalar reference: {reference_checks}"
            )

    hard_forward = make_hard_v2_forward(
        problem, n_steps=N_STEPS, capacity=CAPACITY, q_occ_max=Q_OCC_MAX
    )
    target_hard_forward = None
    if frozen_target is None:
        target_hard_forward = make_hard_v2_forward(
            target_problem, n_steps=N_STEPS, capacity=CAPACITY, q_occ_max=Q_OCC_MAX
        )

    def fixed_hard(process):
        return hard_forward(process, parameters)

    def fixed_target(process):
        return target_hard_forward(process, target_parameters)

    scalar_hard_compiled = None
    if scalar_reference is None:
        scalar_hard_compiled = jax.jit(fixed_hard).lower(
            jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)
        ).compile()
    target_hard_compiled = None
    if frozen_target is None:
        target_hard_compiled = jax.jit(fixed_target).lower(
            jnp.asarray(TARGET_PROCESS, dtype=jnp.float32)
        ).compile()
    power_hard_compiled = jax.jit(
        lambda mlp: fixed_hard(active_power_schedule(mlp, tau_active))
    ).lower(initial_parameters).compile()

    initial = None
    initial_seconds = 0.0
    if scalar_reference is None:
        initial_device, initial_seconds = _run_compiled(
            scalar_hard_compiled,
            jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32),
        )
        initial = jax.device_get(initial_device)
    if frozen_target is None:
        target_device, target_seconds = _run_compiled(
            target_hard_compiled, jnp.asarray(TARGET_PROCESS, dtype=jnp.float32)
        )
        target = jax.device_get(target_device)
    else:
        target_seconds = 0.0
        target = {
            "eta": frozen_target["eta"],
            "maximum_temperature": frozen_target["maximum_temperature"],
        }
    fixed_roi, bounding_box, physical_range_um = fixed_rectangle_observation(
        shape, FIXED_OBSERVATION_BBOX, spacing_um
    )
    initial_boundary = (
        _boundary_image(
            initial["eta"],
            shape,
            fixed_roi,
            bounding_box,
            boundary_beta=BOUNDARY_BETA,
        )
        if scalar_reference is None
        else scalar_reference["boundary"]
    )
    target_boundary = (
        _boundary_image(
            target["eta"],
            shape,
            fixed_roi,
            bounding_box,
            boundary_beta=BOUNDARY_BETA,
        )
        if frozen_target is None
        else frozen_target["boundary"]
    )
    configure_vgg_target(
        target_boundary,
        device="cpu",
        vertical_flip=True,
        preprocessing=vgg_preprocessing,
    )
    initial_components = vgg_bridge.components_np(initial_boundary[None, ...])
    target_components = vgg_bridge.components_np(target_boundary[None, ...])
    observed_normalizers = np.asarray(
        (
            initial_components["style"],
            initial_components["content"],
            _boundary_mse(initial_boundary, target_boundary),
        ),
        dtype=np.float64,
    )
    if frozen_target is None:
        if vgg_normalizers is not None:
            raise ValueError(
                "explicit VGG normalizers require a frozen Target archive"
            )
        if not np.allclose(
            observed_normalizers,
            BASELINE_NORMALIZERS,
            rtol=FP32_PARITY_RTOL,
            atol=FP32_PARITY_ATOL,
        ):
            raise RuntimeError(
                "startup initial components changed: "
                f"{observed_normalizers.tolist()}"
            )
        normalizers = observed_normalizers.copy()
    elif vgg_normalizers is None:
        if vgg_preprocessing != "current":
            raise ValueError(
                "non-current VGG preprocessing requires explicit normalizers"
            )
        normalizers = np.asarray(
            (
                frozen_target["S0"],
                frozen_target["C0"],
                observed_normalizers[2],
            ),
            dtype=np.float64,
        )
    else:
        supplied = np.asarray(vgg_normalizers, dtype=np.float64)
        if (
            supplied.shape != (2,)
            or not np.all(np.isfinite(supplied))
            or np.any(supplied <= 0.0)
        ):
            raise ValueError("VGG normalizers must be two positive finite values")
        if not np.allclose(
            supplied,
            observed_normalizers[:2],
            rtol=1.0e-5,
            atol=1.0e-6,
        ):
            raise RuntimeError(
                "supplied VGG normalizers do not match the retained scalar "
                f"reference: supplied={supplied.tolist()}, "
                f"observed={observed_normalizers[:2].tolist()}"
            )
        normalizers = np.asarray(
            (supplied[0], supplied[1], observed_normalizers[2]),
            dtype=np.float64,
        )
    morphology_weights = CONTENT_HEAVY_VGG_MORPHOLOGY_WEIGHTS
    initial_image = normalized_image_components(
        initial_components["style"],
        initial_components["content"],
        normalizers[2],
        normalizers,
        morphology_weights,
    )
    target_image = normalized_image_components(
        target_components["style"],
        target_components["content"],
        0.0,
        normalizers,
        morphology_weights,
    )
    if frozen_target is None:
        if not np.isclose(
            initial_image["image_loss"],
            EXPECTED_SCALAR_REFERENCE_LOSS,
            rtol=1.0e-6,
            atol=1.0e-7,
        ):
            raise RuntimeError("scalar u0 VGG baseline changed")
    elif not np.isfinite(initial_image["image_loss"]):
        raise RuntimeError("frozen-target u0 VGG loss is not finite")

    boundary_mask = center_xz_artificial_boundary_mask(shape)
    initial_maximum_xz = (
        _hard_maximum_xz(initial, shape)
        if scalar_reference is None
        else scalar_reference["maximum_xz"]
    )
    target_maximum_xz = _hard_maximum_xz(target, shape)
    z0, z1, x0, x1 = bounding_box
    initial_mask = np.asarray(
        melt_soft_mask(jnp.asarray(initial_maximum_xz))[z0:z1, x0:x1]
    )
    target_mask = np.asarray(
        melt_soft_mask(jnp.asarray(target_maximum_xz))[z0:z1, x0:x1]
    )
    mask_scale = float(np.mean((initial_mask - target_mask) ** 2))
    if not np.isfinite(mask_scale) or mask_scale <= 0.0:
        raise RuntimeError("melt-mask monitor scale must be positive")

    fixed_roi_device = jax.lax.stop_gradient(
        jnp.asarray(fixed_roi, dtype=jnp.float32)
    )
    target_boundary_device = jax.lax.stop_gradient(
        jnp.asarray(target_boundary, dtype=jnp.float32)
    )
    weights_device = jax.lax.stop_gradient(
        jnp.asarray(
            (0.5 / normalizers[0], 1.5 / normalizers[1]),
            dtype=jnp.float32,
        )
    )
    target_mask_device = jax.lax.stop_gradient(
        jnp.asarray(target_mask, dtype=jnp.float32)
    )
    mask_scale_device = jax.lax.stop_gradient(
        jnp.asarray(mask_scale, dtype=jnp.float32)
    )

    time_forward = make_hard_v2_backward_forward(
        problem,
        n_steps=N_STEPS,
        capacity=CAPACITY,
        backward_kind=backward_kind,
        q_occ_max=Q_OCC_MAX,
        remat_chunk_steps=int(remat_chunk_steps),
        remat_mode=remat_mode,
        remat_inner_steps=int(remat_inner_steps),
        remat_chunks_per_block=int(remat_chunks_per_block),
        pf_integrator="custom_vjp",
        fixed_pf_parameters=parameters,
        triangular_delta=(
            TRIANGULAR_DELTA if backward_kind == "triangular_joint" else None
        ),
    )
    thermal_monitor = make_center_xz_thermal_monitor(
        problem,
        N_STEPS,
        fixed_velocity_mm_per_s=FIXED_VELOCITY_MM_PER_S,
    )

    def image_objective(mlp):
        power = active_power_schedule(mlp, tau_active)
        result = time_forward(power, parameters)
        rendered = roi_soft_boundary(
            _eta_xz(result["eta"], shape),
            fixed_roi_device,
            bounding_box,
            beta=BOUNDARY_BETA,
        )
        L_VGG, (style_loss, content_loss) = (
            vgg_bridge.weighted_vgg_loss_with_aux(
                rendered[None, ...], weights_device
            )
        )
        boundary_mse = jnp.mean((rendered - target_boundary_device) ** 2)
        return L_VGG, {
            "L_VGG": L_VGG,
            "style_loss": style_loss,
            "content_loss": content_loss,
            "boundary_mse": boundary_mse,
            "fired": result["state"].fired,
            "blocked": result["blocked"],
            "maximum_opportunities": result["maximum_opportunities"],
            "finite": result["finite"],
            "overflow_count": result["overflow_count"],
            "invalid_time_count": result["invalid_time_count"],
            "ordering_error_count": result["ordering_error_count"],
        }

    def startup_forward(mlp):
        power = active_power_schedule(mlp, tau_active)
        result = time_forward(power, parameters)
        rendered = roi_soft_boundary(
            _eta_xz(result["eta"], shape),
            fixed_roi_device,
            bounding_box,
            beta=BOUNDARY_BETA,
        )
        L_VGG, (style_loss, content_loss) = (
            vgg_bridge.weighted_vgg_loss_with_aux(
                rendered[None, ...], weights_device
            )
        )
        return {
            "eta": result["eta"],
            "fired": result["state"].fired,
            "blocked": result["blocked"],
            "L_VGG": L_VGG,
            "style_loss": style_loss,
            "content_loss": content_loss,
            "boundary_mse": jnp.mean((rendered - target_boundary_device) ** 2),
            "finite": result["finite"],
            "overflow_count": result["overflow_count"],
            "invalid_time_count": result["invalid_time_count"],
            "ordering_error_count": result["ordering_error_count"],
        }

    def thermal_values(mlp):
        power = active_power_schedule(mlp, tau_active)
        maximum_xz, melt_guard = thermal_monitor(power)
        current_mask = melt_soft_mask(maximum_xz)[z0:z1, x0:x1]
        mask_hat = normalized_mask_mse(
            current_mask, target_mask_device, mask_scale_device
        )
        return maximum_xz, melt_guard, mask_hat

    startup_compiled = jax.jit(startup_forward).lower(initial_parameters).compile()
    thermal_compiled = jax.jit(thermal_values).lower(initial_parameters).compile()
    image_forward_compile_started = time.perf_counter()
    image_forward_compiled = jax.jit(image_objective).lower(
        initial_parameters
    ).compile()
    image_forward_compile_seconds = (
        time.perf_counter() - image_forward_compile_started
    )
    gradient_compiled = None
    gradient_compile_seconds = None
    if compile_gradient:
        gradient_compile_started = time.perf_counter()
        gradient_compiled = jax.jit(
            jax.value_and_grad(image_objective, has_aux=True)
        ).lower(initial_parameters).compile()
        gradient_compile_seconds = time.perf_counter() - gradient_compile_started

    return {
        "problem": problem,
        "target_problem": target_problem,
        "parameters": parameters,
        "source_metadata": source_metadata,
        "shape": shape,
        "spacing_um": spacing_um,
        "tau_active_host": tau_active_host,
        "tau_visual_host": tau_visual_host,
        "tau_active": tau_active,
        "tau_visual": tau_visual,
        "initial_parameters": initial_parameters,
        "initial_power": initial_power,
        "initial": initial,
        "target": target,
        "target_archive": None if target_archive is None else Path(target_archive),
        "reference_archive": (
            None if reference_archive is None else Path(reference_archive)
        ),
        "target_P_active": (
            None if frozen_target is None else frozen_target["P_active"]
        ),
        "target_P_visual": (
            None if frozen_target is None else frozen_target["P_visual"]
        ),
        "normalizers": normalizers,
        "observed_normalizers": observed_normalizers,
        "initial_image": initial_image,
        "target_image": target_image,
        "fixed_roi": fixed_roi,
        "bounding_box": bounding_box,
        "physical_range_um": physical_range_um,
        "boundary_mask": boundary_mask,
        "target_boundary": target_boundary,
        "target_mask": target_mask,
        "mask_scale": mask_scale,
        "scalar_hard_compiled": scalar_hard_compiled,
        "power_hard_compiled": power_hard_compiled,
        "startup_compiled": startup_compiled,
        "thermal_compiled": thermal_compiled,
        "image_forward_compiled": image_forward_compiled,
        "gradient_compiled": gradient_compiled,
        "timing": {
            "initial_forward_seconds": initial_seconds,
            "scalar_reference_reused": scalar_reference is not None,
            "retained_scalar_reference_forward_seconds": (
                None
                if scalar_reference is None
                else scalar_reference["forward_seconds"]
            ),
            "target_forward_seconds": target_seconds,
            "u0_image_forward_compile_seconds": image_forward_compile_seconds,
            "value_and_grad_compile_seconds": gradient_compile_seconds,
        },
        "control_curves": control_curves,
        "controller_module": controller,
        "vgg_preprocessing": str(vgg_preprocessing),
    }


def _run_startup(output, paths, experiment, configuration):
    import jax

    from src.pf.ss316l_design.grid_config import TRACK_LENGTH_MM
    from src.pf.ss316l_design.parameters import LASER_START_X_MM
    from src.pf.ss316l_design.roi_vgg_design import (
        emission_schedule_from_process,
    )
    controller = experiment["controller_module"]
    FIXED_VELOCITY_MM_PER_S = controller.FIXED_VELOCITY_MM_PER_S
    PARAMETER_NAMES = controller.PARAMETER_NAMES
    POWER_MIN_W = controller.POWER_MIN_W
    POWER_MAX_W = controller.POWER_MAX_W

    parameters = experiment["initial_parameters"]
    startup_device, startup_seconds = _run_compiled(
        experiment["startup_compiled"], parameters
    )
    hard_device, hard_seconds = _run_compiled(
        experiment["power_hard_compiled"], parameters
    )
    startup = jax.device_get(startup_device)
    hard = jax.device_get(hard_device)
    curves = jax.device_get(
        experiment["control_curves"](
            parameters,
            experiment["tau_active"],
            experiment["tau_visual"],
        )
    )
    schedule_geometry = jax.device_get(
        emission_schedule_from_process(
            experiment["initial_power"],
            134,
            fixed_velocity_mm_per_s=FIXED_VELOCITY_MM_PER_S,
        )
    )
    _, emission, source_x, emission_dt = schedule_geometry
    P_active = np.asarray(curves["P_active"], dtype=np.float32)
    scan_time_s = float(TRACK_LENGTH_MM / FIXED_VELOCITY_MM_PER_S)
    laser_endpoint = float(
        source_x[-1]
        + 0.5 * FIXED_VELOCITY_MM_PER_S * float(emission_dt)
    )
    counts = {
        "fired": int(np.count_nonzero(startup["fired"])),
        "blocked": int(np.count_nonzero(startup["blocked"])),
    }
    hard_counts = _hard_counts(hard)
    eta_schedule = np.asarray(startup["eta"])
    eta_hard = np.asarray(hard["eta"])
    maximum = np.asarray(hard["maximum_temperature"])
    liquidus = float(
        experiment["problem"]["config"].nucleation.liquidus_temperature
    )
    checks = {
        "P_bounded": bool(
            np.all(np.isfinite(P_active))
            and np.min(P_active) >= POWER_MIN_W
            and (
                POWER_MAX_W is None
                or np.max(P_active) <= POWER_MAX_W
            )
        ),
        "fixed_velocity_700": bool(
            FIXED_VELOCITY_MM_PER_S == 700.0
        ),
        "power_only_parameters": set(parameters) == {"P"},
        "scan_time_finite": bool(
            np.isfinite(scan_time_s) and scan_time_s > 0.0
        ),
        "emission_finite": bool(
            np.all(np.isfinite(np.asarray(emission)))
            and np.all(np.isfinite(np.asarray(source_x)))
        ),
        "scan_endpoint": bool(
            np.isclose(
                laser_endpoint,
                LASER_START_X_MM + TRACK_LENGTH_MM,
                rtol=1.0e-6,
                atol=1.0e-8,
            )
        ),
        "time_forward_vs_hard_morphology": bool(
            np.array_equal(
                np.argmax(eta_schedule, axis=-1),
                np.argmax(eta_hard, axis=-1),
            )
        ),
        "event_counts_match_hard": counts == hard_counts,
        "normalizers": bool(
            np.all(np.isfinite(experiment["normalizers"]))
            and np.all(experiment["normalizers"] > 0.0)
            if experiment["target_archive"] is not None
            else np.allclose(
                experiment["normalizers"],
                BASELINE_NORMALIZERS,
                rtol=FP32_PARITY_RTOL,
                atol=FP32_PARITY_ATOL,
            )
        ),
        "u0_loss_finite": bool(np.isfinite(float(startup["L_VGG"]))),
        "software_valid": bool(
            startup["finite"]
            and int(startup["overflow_count"]) == 0
            and int(startup["invalid_time_count"]) == 0
            and int(startup["ordering_error_count"]) == 0
        ),
    }
    required_check_names = (
        tuple(checks)
        if experiment["target_archive"] is None
        else (
            "fixed_velocity_700",
            "power_only_parameters",
            "u0_loss_finite",
            "software_valid",
        )
    )
    report = {
        "complete": True,
        "passed": bool(all(checks[name] for name in required_check_names)),
        "checks": checks,
        "required_checks": required_check_names,
        "configuration": configuration,
        "normalizers": {
            "S0": experiment["normalizers"][0],
            "C0": experiment["normalizers"][1],
            "B0": experiment["normalizers"][2],
        },
        "observed_initial_components": {
            "style": experiment["observed_normalizers"][0],
            "content": experiment["observed_normalizers"][1],
            "boundary_mse": experiment["observed_normalizers"][2],
        },
        "u0_loss": float(startup["L_VGG"]),
        "fired": counts["fired"],
        "blocked": counts["blocked"],
        "timing": {
            **experiment["timing"],
            "startup_time_forward_seconds": startup_seconds,
            "startup_hard_forward_seconds": hard_seconds,
        },
    }
    artifact_path = paths["numpy"] / "startup_parity.npz"
    parameter_prefix = getattr(
        controller, "STARTUP_PARAMETER_PREFIX", "MLP_P"
    )
    parameter_arrays = {
        f"{parameter_prefix}_{name}": np.asarray(
            parameters["P"][name], dtype=np.float32
        )
        for name in PARAMETER_NAMES
    }
    _save_startup_npz(
        artifact_path,
        {
            **parameter_arrays,
            "tau_active": experiment["tau_active_host"],
            "tau_visual": experiment["tau_visual_host"],
            "P_active": P_active,
            "P_query": np.asarray(curves["P_query"], dtype=np.float32),
            "fixed_velocity_mm_per_s": np.asarray(
                FIXED_VELOCITY_MM_PER_S, dtype=np.float32
            ),
            "scan_time_s": np.asarray(scan_time_s, dtype=np.float32),
            "emission_dt": np.asarray(emission_dt, dtype=np.float32),
            "source_x": np.asarray(source_x, dtype=np.float32),
            "laser_endpoint": np.asarray(laser_endpoint, dtype=np.float32),
            "morphology_ids": _morphology_ids(startup),
            "melted": (maximum >= liquidus),
            "fired": np.asarray(startup["fired"], dtype=bool),
            "blocked": np.asarray(startup["blocked"], dtype=bool),
            "S0": np.asarray(experiment["normalizers"][0], dtype=np.float64),
            "C0": np.asarray(experiment["normalizers"][1], dtype=np.float64),
            "B0": np.asarray(experiment["normalizers"][2], dtype=np.float64),
            "u0_loss": np.asarray(float(startup["L_VGG"]), dtype=np.float64),
        },
    )
    report["artifact"] = artifact_path
    _atomic_json(paths["reports"] / "startup_parity.json", report)
    print(json.dumps({"event": "startup_parity", **_jsonable(report)}), flush=True)
    if not report["passed"]:
        raise RuntimeError("MLP startup parity failed")
    return report


def _control_snapshot(experiment, parameters):
    import jax

    curves = jax.device_get(
        experiment["control_curves"](
            parameters,
            experiment["tau_active"],
            experiment["tau_visual"],
        )
    )
    snapshot = {
        name: np.asarray(curves[name], dtype=np.float32).copy()
        for name in (
            "P_active",
            "P_query",
            "P_min",
            "P_mean",
            "P_max",
        )
    }
    for name in ("raw_active", "raw_query"):
        if name in curves:
            snapshot[name] = np.asarray(curves[name], dtype=np.float32).copy()
    return snapshot


def _melt_metrics(maximum_xz, spacing_um, liquidus):
    from src.pf.tasks.stochastic_gradient.hard_v2_real_target_vgg_induction_long import (
        xz_melt_metrics,
    )

    return xz_melt_metrics(maximum_xz, spacing_um, liquidus)


def _record(
    update,
    value,
    auxiliary,
    gradient,
    gradient_seconds,
    thermal,
    controls,
    normalizers,
    spacing_um,
    liquidus,
    controller_module=None,
):
    import jax

    maximum_xz, melt_guard, mask_hat = thermal
    P_active = controls["P_active"]
    if np.asarray(P_active).shape != (134,):
        raise RuntimeError("power schedule must contain 134 active bins")
    P_front_mean = float(np.mean(P_active[:67]))
    P_back_mean = float(np.mean(P_active[67:]))
    if gradient is None:
        grad_P = ""
        gradient_runtime = ""
        software_valid = bool(
            np.isfinite(float(value))
            and bool(auxiliary["finite"])
            and int(auxiliary["overflow_count"]) == 0
            and int(auxiliary["invalid_time_count"]) == 0
            and int(auxiliary["ordering_error_count"]) == 0
        )
    else:
        controller = (
            _default_controller_module()
            if controller_module is None
            else controller_module
        )
        grad_P = float(controller.network_gradient_norm(gradient))
        gradient_runtime = float(gradient_seconds)
        gradient_leaves = jax.tree_util.tree_leaves(gradient)
        software_valid = bool(
            np.isfinite(float(value))
            and all(
                np.all(np.isfinite(np.asarray(leaf)))
                for leaf in gradient_leaves
            )
            and bool(auxiliary["finite"])
            and int(auxiliary["overflow_count"]) == 0
            and int(auxiliary["invalid_time_count"]) == 0
            and int(auxiliary["ordering_error_count"]) == 0
        )
    style_raw = float(auxiliary["style_loss"])
    content_raw = float(auxiliary["content_loss"])
    boundary_raw = float(auxiliary["boundary_mse"])
    gradient_field = getattr(
        controller_module, "GRADIENT_NORM_FIELD", "grad_P_mlp_norm"
    )
    extra_control_fields = {}
    if controller_module is not None and hasattr(
        controller_module, "control_record_fields"
    ):
        extra_control_fields = controller_module.control_record_fields(controls)
    row = {
        "update": int(update),
        "L_VGG": float(value),
        "style_loss_raw": style_raw,
        "content_loss_raw": content_raw,
        "boundary_mse_raw": boundary_raw,
        "style_hat": style_raw / normalizers[0],
        "content_hat": content_raw / normalizers[1],
        "boundary_hat": boundary_raw / normalizers[2],
        "S0": normalizers[0],
        "C0": normalizers[1],
        "B0": normalizers[2],
        "mask_hat": float(mask_hat),
        "melt_guard": float(melt_guard),
        "fired": int(np.count_nonzero(auxiliary["fired"])),
        "blocked": int(np.count_nonzero(auxiliary["blocked"])),
        "maximum_opportunities": int(auxiliary["maximum_opportunities"]),
        "P_min": float(np.min(P_active)),
        "P_max": float(np.max(P_active)),
        "P_mean": float(np.mean(P_active)),
        "P_std": float(np.std(P_active)),
        "P_peak_to_peak": float(np.ptp(P_active)),
        "P_front_mean": P_front_mean,
        "P_back_mean": P_back_mean,
        "P_front_minus_back": P_front_mean - P_back_mean,
        **extra_control_fields,
        gradient_field: grad_P,
        "gradient_runtime_seconds": gradient_runtime,
        "state_wall_seconds": "",
        **_melt_metrics(maximum_xz, spacing_um, liquidus),
        "software_valid": software_valid,
        "best_L_VGG_so_far": None,
        "best_update_so_far": None,
    }
    return row


def _save_forward_states(path, experiment, panels, colors):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    labels = tuple(panel[0] for panel in panels)
    roles = tuple(panel[1] for panel in panels)
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            schema_version=np.asarray(1, dtype=np.int32),
            labels=np.asarray(labels),
            state_roles=np.asarray(roles),
            eta=np.stack([np.asarray(panel[2]["eta"]) for panel in panels]),
            maximum_temperature=np.stack(
                [np.asarray(panel[2]["maximum_temperature"]) for panel in panels]
            ),
            shape_zyx=np.asarray(experiment["shape"], dtype=np.int32),
            spacing_mm=np.asarray(
                experiment["problem"]["config"].spacing, dtype=np.float64
            ),
            xz_index=np.asarray(
                int(experiment["problem"]["xz_index"]), dtype=np.int32
            ),
            liquidus_temperature=np.asarray(
                float(
                    experiment["problem"]["config"].nucleation.liquidus_temperature
                ),
                dtype=np.float64,
            ),
            colors=np.asarray(colors),
        )
    os.replace(temporary, path)


def _run_optimization(
    output,
    paths,
    experiment,
    configuration,
    *,
    retain_morphology_states=True,
):
    import jax
    import jax.numpy as jnp
    import optax

    controller = experiment["controller_module"]
    parameters_to_host = controller.parameters_to_host
    save_control_history = controller.save_control_history
    save_optimizer_checkpoint = controller.save_optimizer_checkpoint
    save_parameter_history = controller.save_parameter_history
    csv_fields = _csv_fields_for_controller(controller)

    optimizer = optax.adam(
        configuration["Adam"]["learning_rate"],
        b1=BETA1,
        b2=BETA2,
        eps=ADAM_EPSILON,
    )
    parameters = experiment["initial_parameters"]
    optimizer_state = optimizer.init(parameters)
    parameter_history = [parameters_to_host(parameters)]
    first_controls = _control_snapshot(experiment, parameters)
    control_snapshots = [first_controls]
    P_history = [first_controls["P_query"]]
    P_active_history = [first_controls["P_active"]]
    P_min_history = [float(first_controls["P_min"])]
    P_mean_history = [float(first_controls["P_mean"])]
    P_max_history = [float(first_controls["P_max"])]
    control_reference_kwargs = (
        {}
        if experiment["target_P_visual"] is None
        else {
            "target_P_visual": experiment["target_P_visual"],
            "target_P_active": experiment["target_P_active"],
            "initial_P_visual": P_history[0],
            "initial_P_active": P_active_history[0],
        }
    )
    rows = []
    best_loss = np.inf
    best_update = None
    best_parameters = None
    history_path = paths["reports"] / "trajectory.csv"
    params_path = paths["numpy"] / getattr(
        controller, "PARAMETER_HISTORY_FILENAME", "mlp_params_history.npz"
    )
    controls_path = paths["numpy"] / "control_curves.npz"
    latest_path = paths["checkpoints"] / "latest.npz"
    best_path = paths["checkpoints"] / "best.npz"
    summary_path = paths["reports"] / "summary.json"
    save_parameter_history(params_path, parameter_history)
    save_control_history(
        controls_path,
        experiment["tau_visual_host"],
        experiment["tau_active_host"],
        P_history,
        P_active_history,
        P_min_history,
        P_mean_history,
        P_max_history,
        **control_reference_kwargs,
    )
    liquidus = float(
        experiment["problem"]["config"].nucleation.liquidus_temperature
    )
    u0_forward_device, u0_forward_seconds = _run_compiled(
        experiment["image_forward_compiled"], parameters
    )
    u0_forward_value = float(jax.device_get(u0_forward_device)[0])
    if not np.isfinite(u0_forward_value):
        raise RuntimeError("u0 forward-only loss is not finite")
    started = time.perf_counter()

    for update in range(N_UPDATES):
        state_started = time.perf_counter()
        gradient_device, gradient_seconds = _run_compiled(
            experiment["gradient_compiled"], parameters
        )
        (value_aux, gradient) = gradient_device
        value, auxiliary = value_aux
        thermal_device, _ = _run_compiled(
            experiment["thermal_compiled"], parameters
        )
        value = float(value)
        auxiliary = jax.device_get(auxiliary)
        gradient = jax.device_get(gradient)
        thermal = jax.device_get(thermal_device)
        controls = control_snapshots[update]
        row = _record(
            update,
            value,
            auxiliary,
            gradient,
            gradient_seconds,
            thermal,
            controls,
            experiment["normalizers"],
            experiment["spacing_um"],
            liquidus,
            controller,
        )
        if value < best_loss:
            best_loss = value
            best_update = update
            best_parameters = parameters_to_host(parameters)
            save_optimizer_checkpoint(
                best_path,
                parameters,
                optimizer_state,
                update,
                loss=value,
            )
        row["best_L_VGG_so_far"] = best_loss
        row["best_update_so_far"] = best_update
        save_optimizer_checkpoint(
            latest_path,
            parameters,
            optimizer_state,
            update,
            loss=value,
        )
        if row["software_valid"]:
            updates, optimizer_state = optimizer.update(
                gradient, optimizer_state, parameters
            )
            parameters = optax.apply_updates(parameters, updates)
            snapshot = parameters_to_host(parameters)
            controls = _control_snapshot(experiment, parameters)
            control_snapshots.append(controls)
            parameter_history.append(snapshot)
            P_history.append(controls["P_query"])
            P_active_history.append(controls["P_active"])
            P_min_history.append(float(controls["P_min"]))
            P_mean_history.append(float(controls["P_mean"]))
            P_max_history.append(float(controls["P_max"]))
            save_parameter_history(params_path, parameter_history)
            save_control_history(
                controls_path,
                experiment["tau_visual_host"],
                experiment["tau_active_host"],
                P_history,
                P_active_history,
                P_min_history,
                P_mean_history,
                P_max_history,
                **control_reference_kwargs,
            )
        row["state_wall_seconds"] = time.perf_counter() - state_started
        rows.append(row)
        _atomic_csv(history_path, rows, fieldnames=csv_fields)
        _atomic_json(
            summary_path,
            {
                "complete": False,
                "completed_updates": update,
                "evaluated_state_count": len(rows),
                "best_update": best_update,
                "best_L_VGG": best_loss,
                "last": row,
                "configuration": configuration,
            },
        )
        print(json.dumps({"event": "state", **_jsonable(row)}), flush=True)
        if not row["software_valid"]:
            raise RuntimeError(f"invalid MLP optimization state at u{update}")

    final_state_started = time.perf_counter()
    forward_device, forward_seconds = _run_compiled(
        experiment["image_forward_compiled"], parameters
    )
    value, auxiliary = jax.device_get(forward_device)
    thermal_device, _ = _run_compiled(experiment["thermal_compiled"], parameters)
    final_row = _record(
        N_UPDATES,
        float(value),
        auxiliary,
        None,
        None,
        jax.device_get(thermal_device),
        control_snapshots[-1],
        experiment["normalizers"],
        experiment["spacing_um"],
        liquidus,
        controller,
    )
    final_row["state_wall_seconds"] = time.perf_counter() - final_state_started
    if float(value) < best_loss:
        best_loss = float(value)
        best_update = N_UPDATES
        best_parameters = parameters_to_host(parameters)
        save_optimizer_checkpoint(
            best_path,
            parameters,
            optimizer_state,
            N_UPDATES,
            loss=float(value),
        )
    final_row["best_L_VGG_so_far"] = best_loss
    final_row["best_update_so_far"] = best_update
    rows.append(final_row)
    _atomic_csv(history_path, rows, fieldnames=csv_fields)
    save_optimizer_checkpoint(
        latest_path,
        parameters,
        optimizer_state,
        N_UPDATES,
        loss=float(value),
    )
    print(json.dumps({"event": "state", **_jsonable(final_row)}), flush=True)
    control_history_lengths = (
        len(P_history),
        len(P_active_history),
        len(P_min_history),
        len(P_mean_history),
        len(P_max_history),
    )
    _validate_complete_history_lengths(
        parameter_history, rows, control_history_lengths
    )
    if best_parameters is None:
        raise RuntimeError("no valid best MLP state was selected")

    initial_hard_seconds = None
    best_forward_seconds = None
    final_hard_seconds = None
    forward_states_path = None
    if retain_morphology_states:
        from src.pf.orientations import build_orientation_bank

        best_parameters_device = {
            network: {
                name: jnp.asarray(array, dtype=jnp.float32)
                for name, array in values.items()
            }
            for network, values in best_parameters.items()
        }
        best_hard_device, best_forward_seconds = _run_compiled(
            experiment["power_hard_compiled"], best_parameters_device
        )
        final_hard_device, final_hard_seconds = _run_compiled(
            experiment["power_hard_compiled"], parameters
        )
        best_hard = jax.device_get(best_hard_device)
        final_hard = jax.device_get(final_hard_device)
        if best_update == 0:
            initial_hard = best_hard
            initial_hard_seconds = 0.0
        else:
            initial_hard_device, initial_hard_seconds = _run_compiled(
                experiment["power_hard_compiled"],
                experiment["initial_parameters"],
            )
            initial_hard = jax.device_get(initial_hard_device)
        colors = build_orientation_bank(
            int(experiment["problem"]["config"].num_orientations), seed=1
        ).ipf_z_colors
        forward_states_path = paths["numpy"] / "morphology_forward_states.npz"
        _save_forward_states(
            forward_states_path,
            experiment,
            (
                ("Initial u0", "initial", initial_hard),
                (f"Best u{best_update}", "best", best_hard),
                (f"Final u{N_UPDATES}", "final", final_hard),
                ("Target", "target", experiment["target"]),
            ),
            colors,
        )
    losses = np.asarray([float(row["L_VGG"]) for row in rows])
    decrease_fraction = float(np.mean(np.diff(losses) <= 0.0))
    steady_rows = rows[1:N_UPDATES]
    steady_gradient_seconds = np.asarray(
        [float(row["gradient_runtime_seconds"]) for row in steady_rows],
        dtype=np.float64,
    )
    steady_state_wall_seconds = np.asarray(
        [float(row["state_wall_seconds"]) for row in steady_rows],
        dtype=np.float64,
    )
    outputs = {
        "trajectory": history_path,
        getattr(
            controller,
            "PARAMETER_HISTORY_OUTPUT_KEY",
            "mlp_params_history",
        ): params_path,
        "control_curves": controls_path,
        "latest_checkpoint": latest_path,
        "best_checkpoint": best_path,
    }
    if forward_states_path is not None:
        outputs["forward_states"] = forward_states_path
    summary = {
        "complete": True,
        "software_valid": bool(all(row["software_valid"] for row in rows)),
        "configuration": configuration,
        "normalizers": {
            "S0": experiment["normalizers"][0],
            "C0": experiment["normalizers"][1],
            "B0": experiment["normalizers"][2],
        },
        "initial": rows[0],
        "best": rows[best_update],
        "final": rows[-1],
        "best_update": best_update,
        "best_L_VGG": best_loss,
        "decrease_fraction": decrease_fraction,
        "late_degradation": float(rows[-1]["L_VGG"] - best_loss),
        "history_row_count": len(rows),
        "parameter_state_count": len(parameter_history),
        "adam_count": int(np.asarray(optimizer_state[0].count)),
        "timing": {
            **experiment["timing"],
            "u0_forward_only_seconds": u0_forward_seconds,
            "steady_state_update_range": [1, N_UPDATES - 1],
            "steady_state_gradient_mean_seconds": float(
                np.mean(steady_gradient_seconds)
            ),
            "steady_state_wall_mean_seconds": float(
                np.mean(steady_state_wall_seconds)
            ),
            "final_image_forward_seconds": forward_seconds,
            "initial_hard_forward_seconds": initial_hard_seconds,
            "best_hard_forward_seconds": best_forward_seconds,
            "final_hard_forward_seconds": final_hard_seconds,
            "total_seconds": time.perf_counter() - started,
        },
        "outputs": outputs,
    }
    _atomic_json(summary_path, summary)
    print(json.dumps({"event": "complete", **_jsonable(summary)}), flush=True)
    return summary


def run(
    initial_tesr,
    output_dir,
    *,
    target_archive=None,
    reference_archive=None,
    learning_rate=LEARNING_RATE,
    backward_kind,
    remat_mode,
    remat_chunk_steps,
    remat_inner_steps,
    remat_chunks_per_block,
    startup_only=False,
    controller_module=None,
    vgg_preprocessing="current",
    vgg_normalizers=None,
    target_process_description=None,
    normalizer_source_description=None,
    retain_morphology_states=True,
):
    """Run one frozen host configuration or its forward-only parity stage."""
    configure_global_fp32()
    controller = (
        _default_controller_module()
        if controller_module is None
        else controller_module
    )
    FIXED_VELOCITY_MM_PER_S = controller.FIXED_VELOCITY_MM_PER_S

    output, paths = _prepare_output(output_dir)
    if controller_module is None:
        controller_configuration = {
            "mlp_architecture": [3, 16, 16, 1],
            "activation": "tanh",
            "time_features": ["1", "tau_c", "tau_c^2"],
            "tau_c": "tau - 0.5",
            "mlp_initialization": {
                "kind": controller.MLP_INITIALIZATION_KIND,
                "master_seed": controller.MLP_INITIALIZATION_SEED,
                "network_subseeds": controller.mlp_network_seeds(
                    controller.MLP_INITIALIZATION_SEED
                ),
                "weight_rule": "U[-sqrt(6/(fan_in+fan_out)),sqrt(6/(fan_in+fan_out))]",
                "biases": "all_zero",
            },
            "initial_design": "xavier_mlp_u0",
        }
    else:
        controller_configuration = controller.controller_configuration()
    power_max = getattr(controller, "POWER_MAX_W", None)
    configuration = {
        **controller_configuration,
        "control_parameterization": getattr(
            controller, "CONTROL_PARAMETERIZATION", "bounded_tanh"
        ),
        "power_bounds_W": [
            float(controller.POWER_MIN_W),
            None if power_max is None else float(power_max),
        ],
        "fixed_velocity_mm_per_s": FIXED_VELOCITY_MM_PER_S,
        "normalizer_reference_process": list(INITIAL_PROCESS),
        "target_process": (
            list(TARGET_PROCESS)
            if target_archive is None
            else (
                target_process_description
                or "P(tau)=300+100*cos(2*pi*tau) W; v=700 mm/s"
            )
        ),
        "target_archive": (
            None if target_archive is None else str(Path(target_archive).resolve())
        ),
        "scalar_reference_archive": (
            None
            if reference_archive is None
            else str(Path(reference_archive).resolve())
        ),
        "fixed_bbox_z0_z1_x0_x1": list(FIXED_OBSERVATION_BBOX),
        "vgg_preprocessing": str(vgg_preprocessing),
        "style_content_weights": [0.5, 1.5],
        "Adam": {
            "learning_rate": float(learning_rate),
            "beta1": BETA1,
            "beta2": BETA2,
            "epsilon": ADAM_EPSILON,
            "fresh_updates": N_UPDATES,
        },
        "precision": "global_fp32",
        "backward_kind": backward_kind,
        "triangular_delta": (
            TRIANGULAR_DELTA if backward_kind == "triangular_joint" else None
        ),
        "exact_event_time_ad": True,
        "local_fire_st": backward_kind == "triangular_joint",
        "remat": {
            "mode": remat_mode,
            "chunk_steps": int(remat_chunk_steps),
            "inner_steps": int(remat_inner_steps),
            "chunks_per_block": int(remat_chunks_per_block),
        },
        "active_grid": {
            "size": 134,
            "definition": "tau_i=(i+0.5)/134",
        },
        "visualization_grid": {
            "size": 257,
            "definition": "linspace(0,1,257)",
        },
        "scan_time": "TRACK_LENGTH_MM / 700 mm/s",
        "laser_position": "constant-velocity scalar quadrature at 700 mm/s",
        "thermal_time_grid": {
            "n_steps": N_STEPS,
            "dt_s": 2.0e-7,
            "total_time_s": N_STEPS * 2.0e-7,
        },
        "normalizer_source": (
            "host_scalar_190W_700mmps_reference"
            if target_archive is None
            else (
                normalizer_source_description
                or "frozen_cosine_target_scalar_190W_700mmps_reference"
            )
        ),
        "guard_and_mask": "monitor_only",
        "startup_only": bool(startup_only),
        "retain_morphology_states": bool(retain_morphology_states),
    }
    experiment = _build_experiment(
        initial_tesr,
        target_archive=target_archive,
        reference_archive=reference_archive,
        backward_kind=backward_kind,
        remat_mode=remat_mode,
        remat_chunk_steps=remat_chunk_steps,
        remat_inner_steps=remat_inner_steps,
        remat_chunks_per_block=remat_chunks_per_block,
        compile_gradient=not startup_only,
        controller_module=controller,
        vgg_preprocessing=vgg_preprocessing,
        vgg_normalizers=vgg_normalizers,
    )
    configuration["initial_target_sources"] = experiment["source_metadata"]
    configuration["normalizers"] = {
        "S0": experiment["normalizers"][0],
        "C0": experiment["normalizers"][1],
        "B0": experiment["normalizers"][2],
    }
    _atomic_json(paths["reports"] / "run_config.json", configuration)
    print(
        json.dumps(
            {
                "event": "startup_configuration",
                "precision": "global FP32",
                "backward_kind": backward_kind,
                "remat": configuration["remat"],
                "fixed_bbox": FIXED_OBSERVATION_BBOX,
            }
        ),
        flush=True,
    )
    if startup_only:
        return _run_startup(output, paths, experiment, configuration)
    return _run_optimization(
        output,
        paths,
        experiment,
        configuration,
        retain_morphology_states=retain_morphology_states,
    )


def parse_common_args(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--initial-tesr", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--startup-only", action="store_true")
    return parser.parse_args()


def parse_cosine_target_args(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--initial-tesr", required=True, type=Path)
    parser.add_argument("--target-archive", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--startup-only", action="store_true")
    return parser.parse_args()
