"""Power-gradient gates for the SS316L Gaussian-CET workflow."""
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.checkpoint import remat_scan
from src.pf.calibration.boundary import soft_boundary_from_eta
from src.pf.gaussian_nucleation.compact_sphere.implantation import (
    apply_compact_spheres,
)
from src.pf.gaussian_nucleation.compact_sphere.integrator import (
    make_subcycled_ac_integrator,
)
from src.pf.gaussian_nucleation.compact_sphere.state import CompactSpherePFState
from src.pf.gaussian_nucleation.compact_sphere.threshold import (
    compact_sphere_event_step,
    initialize_lifecycle,
    truncated_gaussian_undercooling,
)
from src.pf.ss316l_design.parameters import (
    DOMAIN_MM,
    DT_S,
    LASER_POWER_W,
    LASER_START_X_MM,
    LIQUIDUS_TEMPERATURE_K,
    N_STEPS,
    SCAN_VELOCITY_MM_PER_S,
    SOLIDUS_TEMPERATURE_K,
)


REFERENCE_TIME_S = 3.5e-4
MELT_TAU_K = 2.0
FD_STEP_W = 0.5


def _soft_simulator(case):
    model = case["config"]
    sphere = case["sphere_config"]
    stencil = case["stencil"]
    integrate = make_subcycled_ac_integrator(model, sphere)
    critical = truncated_gaussian_undercooling(
        stencil.threshold_uniform,
        case["parameters"].mean_undercooling_K,
        case["parameters"].std_undercooling_K,
    )

    def simulate(power_W):
        initial_temperature = jnp.reshape(
            case["temperature_at_step"](0, power_W), (-1,)
        )
        hard, soft = initialize_lifecycle(stencil, case["initial_eta"].dtype)
        state = CompactSpherePFState(
            eta=case["initial_eta"],
            temperature_prev=initial_temperature,
            hard=hard,
            soft=soft,
        )

        def one_step(carry, step_index):
            temperature = case["temperature_at_step"](
                step_index + 1, power_W
            )
            eta_ac = integrate(
                carry.eta,
                carry.temperature_prev,
                temperature,
                case["parameters"],
            )
            hard_next, soft_next, threshold = compact_sphere_event_step(
                eta_ac,
                carry.temperature_prev,
                temperature,
                carry.hard,
                carry.soft,
                critical,
                stencil,
                model,
                sphere,
            )
            _, eta_soft, _ = apply_compact_spheres(
                eta_ac,
                threshold.event_hard,
                threshold.event_soft,
                stencil,
                sphere,
            )
            return CompactSpherePFState(
                eta=eta_soft,
                temperature_prev=jnp.reshape(temperature, (-1,)),
                hard=hard_next,
                soft=soft_next,
            )

        return remat_scan(one_step, state, N_STEPS, 50)

    return simulate


def _reference_indices(case):
    nz, ny, nx = (int(value) for value in case["config"].grid_shape)
    laser_x = LASER_START_X_MM + SCAN_VELOCITY_MM_PER_S * REFERENCE_TIME_S
    x_index = min(int(laser_x / DOMAIN_MM[0] * nx), nx - 1)
    return int(round(REFERENCE_TIME_S / DT_S)), x_index, ny // 2, nz


def fixed_roi(case):
    """Return the stop-gradient baseline thermal ROI on the reference yz plane."""
    step, x_index, _, _ = _reference_indices(case)
    temperature = np.asarray(
        case["temperature_at_step"](step, LASER_POWER_W)
    ).reshape(case["config"].grid_shape)
    roi = temperature[:, :, x_index] >= SOLIDUS_TEMPERATURE_K
    if not np.any(roi):
        raise RuntimeError(
            f"{LASER_POWER_W:g} W baseline has no solidus-threshold reference ROI"
        )
    return roi


def observable_function(case, roi, *, all_soft):
    """Return (soft boundary density, soft centerline melt depth in um)."""
    shape = tuple(int(value) for value in case["config"].grid_shape)
    step, x_index, y_index, _ = _reference_indices(case)
    roi_value = jax.lax.stop_gradient(jnp.asarray(roi, dtype=jnp.float32))
    simulate = _soft_simulator(case) if all_soft else case["simulate"]
    hz_um = 1000.0 * float(case["config"].spacing[2])

    def observables(power_W):
        state = (
            simulate(power_W)
            if all_soft
            else simulate(case["initial_eta"], power_W, case["parameters"])
        )
        boundary = soft_boundary_from_eta(
            state.eta,
            beta=100.0,
            mode="softmax",
            x_slice=x_index,
            shape=shape + (case["config"].num_orientations,),
        )
        boundary_density = jnp.sum(boundary * roi_value) / jnp.maximum(
            jnp.sum(roi_value), 1.0
        )
        temperature = jnp.reshape(
            case["temperature_at_step"](step, power_W), shape
        )
        centerline = temperature[:, y_index, x_index]
        melt_depth_um = hz_um * jnp.sum(
            jax.nn.sigmoid(
                (centerline - LIQUIDUS_TEMPERATURE_K) / MELT_TAU_K
            )
        )
        return jnp.stack((boundary_density, melt_depth_um))

    return observables


def reduced_gradient_gate(case, output_dir=None):
    """Validate the all-soft reference with JVP/VJP and central differences."""
    roi = fixed_roi(case)
    function = observable_function(case, roi, all_soft=True)
    power = jnp.asarray(LASER_POWER_W, dtype=jnp.float32)
    values, tangent = jax.jvp(function, (power,), (jnp.ones_like(power),))
    cotangent = jnp.asarray((0.7, -0.3), dtype=values.dtype)
    _, pullback = jax.vjp(function, power)
    vjp_value = pullback(cotangent)[0]
    lhs = jnp.vdot(cotangent, tangent)
    dual_relative_error = jnp.abs(lhs - vjp_value) / jnp.maximum(
        jnp.maximum(jnp.abs(lhs), jnp.abs(vjp_value)), 1.0e-12
    )
    plus = function(power + FD_STEP_W)
    minus = function(power - FD_STEP_W)
    finite_difference = (plus - minus) / (2.0 * FD_STEP_W)
    relative_error = jnp.abs(tangent - finite_difference) / jnp.maximum(
        jnp.maximum(jnp.abs(tangent), jnp.abs(finite_difference)), 1.0e-12
    )
    direction = tangent * finite_difference > 0.0
    finite = bool(
        np.all(
            np.isfinite(
                np.asarray(
                    jax.device_get(
                        jnp.concatenate(
                            (
                                values,
                                tangent,
                                finite_difference,
                                jnp.asarray((dual_relative_error,)),
                            )
                        )
                    )
                )
            )
        )
    )
    report = {
        "kind": "reduced_all_soft_gradient_gate",
        "observable_names": ["soft_boundary_density", "soft_melt_depth_um"],
        "values": [float(value) for value in np.asarray(values)],
        "jvp": [float(value) for value in np.asarray(tangent)],
        "finite_difference": [
            float(value) for value in np.asarray(finite_difference)
        ],
        "relative_errors": [float(value) for value in np.asarray(relative_error)],
        "direction_consistent": [bool(value) for value in np.asarray(direction)],
        "jvp_vjp_relative_error": float(dual_relative_error),
        "finite": finite,
        "pass": bool(
            finite
            and float(dual_relative_error) <= 1.0e-4
            and np.all(np.asarray(relative_error) <= 0.10)
            and np.all(np.asarray(direction))
        ),
    }
    if output_dir is not None:
        path = Path(output_dir) / "reports"
        path.mkdir(parents=True, exist_ok=True)
        (path / "reduced_gradient_gate.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
    return report


def full_gradient_gate(case, output_dir=None):
    """Evaluate the full-grid ST VJP and normalized sensitivity gate."""
    roi = fixed_roi(case)
    function = observable_function(case, roi, all_soft=False)
    power = jnp.asarray(LASER_POWER_W, dtype=jnp.float32)
    values, pullback = jax.vjp(function, power)
    gradients = []
    for index in range(2):
        cotangent = jnp.zeros((2,), dtype=values.dtype).at[index].set(1.0)
        gradients.append(pullback(cotangent)[0])
    gradient = jnp.stack(gradients)
    normalized = jnp.abs(power * gradient) / jnp.maximum(
        jnp.abs(values), 1.0e-12
    )
    finite = bool(
        np.all(np.isfinite(np.asarray(jax.device_get(jnp.concatenate((values, gradient))))))
    )
    report = {
        "kind": "full_st_gradient_gate",
        "observable_names": ["soft_boundary_density", "soft_melt_depth_um"],
        "values": [float(value) for value in np.asarray(values)],
        "vjp": [float(value) for value in np.asarray(gradient)],
        "normalized_sensitivity": [
            float(value) for value in np.asarray(normalized)
        ],
        "finite": finite,
        "pass": bool(finite and np.all(np.asarray(normalized) > 1.0e-8)),
    }
    if output_dir is not None:
        path = Path(output_dir) / "reports"
        path.mkdir(parents=True, exist_ok=True)
        (path / "full_gradient_gate.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
    return report
