"""One-dimensional velocity calibration for the independent zeta field."""
import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.config import (
    CompactSphereConfig,
    CompactSphereParameters,
    compact_sphere_interface_parameters,
)
from src.pf.gaussian_nucleation.config import GaussianModelConfig
from src.pf.independent_zeta.model import (
    IndependentZetaParameters,
    algebraic_phase,
    make_independent_zeta_integrator,
    stable_lp_upper_bound,
)


CALIBRATION_SHAPE = (96, 3, 3)
CALIBRATION_STEPS = 600
SAMPLE_EVERY = 20


def _planar_config(reference_config):
    return GaussianModelConfig(
        grid_shape=CALIBRATION_SHAPE,
        spacing=tuple(float(value) for value in reference_config.spacing),
        dt=float(reference_config.dt),
        num_orientations=3,
        material=reference_config.material,
        nucleation=reference_config.nucleation,
        anisotropy_epsilon=0.0,
    )


def _front_position_um(eta, spacing_um):
    q = np.sum(np.asarray(eta) ** 2, axis=1).reshape(CALIBRATION_SHAPE)
    profile = np.mean(q, axis=(1, 2))
    above = np.flatnonzero(profile >= 0.5)
    if above.size == 0:
        return 0.0
    index = int(above[-1])
    if index >= profile.size - 1 or profile[index + 1] >= 0.5:
        return (index + 0.5) * spacing_um
    left = float(profile[index])
    right = float(profile[index + 1])
    fraction = (left - 0.5) / max(left - right, 1e-12)
    return (index + 0.5 + fraction) * spacing_um


def _velocity(positions, times_us):
    positions = np.asarray(positions, dtype=np.float64)
    times_us = np.asarray(times_us, dtype=np.float64)
    positive = positions > 0.0
    if not positive[-1]:
        return 0.0
    start = positions.size - 1
    while start > 0 and positive[start - 1]:
        start -= 1
    run_length = positions.size - start
    start += min(2, run_length // 3)
    if positions.size - start < 3:
        return 0.0
    return float(np.polyfit(times_us[start:], positions[start:], deg=1)[0])


def _run_planar(
    reference_config,
    cooling_K_per_step,
    L_p,
    dynamic,
    *,
    center_temperature_K=1533.0,
    phase_beta=100.0,
    m_p=None,
    kappa_p=None,
    gamma_p=1.0,
):
    model = _planar_config(reference_config)
    sphere = CompactSphereConfig(ac_substeps=4)
    m_g, kappa_g = compact_sphere_interface_parameters(4.0)
    m_p = m_g if m_p is None else float(m_p)
    kappa_p = kappa_g if kappa_p is None else float(kappa_p)
    model_parameters = CompactSphereParameters(
        m_g=m_g,
        kappa_g=kappa_g,
        kinetic_scale=4.0,
        anisotropy_epsilon=0.0,
    )
    zeta_parameters = IndependentZetaParameters(
        m_p=m_p,
        kappa_p=kappa_p,
        L_p=float(L_p),
        gamma_p=float(gamma_p),
    )
    cells = int(np.prod(model.grid_shape))
    eta = jnp.zeros((cells, 3), dtype=jnp.float32)
    eta_field = eta.reshape(model.grid_shape + (3,))
    eta_field = eta_field.at[:32, :, :, 0].set(1.0)
    eta = eta_field.reshape((cells, 3))
    start_temperature = float(center_temperature_K) + 25.0
    previous = jnp.full((cells,), start_temperature, dtype=jnp.float32)
    zeta = algebraic_phase(
        previous, center_temperature_K, beta=phase_beta
    ).astype(eta.dtype)
    integrate = make_independent_zeta_integrator(
        model,
        sphere,
        center_temperature_K,
        dynamic=dynamic,
        phase_beta=phase_beta,
    )

    @jax.jit
    def advance(eta_value, zeta_value, previous_value, step_id):
        temperature_value = jnp.full(
            (cells,),
            start_temperature - cooling_K_per_step * (step_id + 1),
            dtype=eta_value.dtype,
        )
        eta_next, zeta_next = integrate(
            eta_value,
            zeta_value,
            previous_value,
            temperature_value,
            model_parameters,
            zeta_parameters,
        )
        return eta_next, zeta_next, temperature_value

    positions = []
    times = []
    for step in range(CALIBRATION_STEPS + 1):
        if step % SAMPLE_EVERY == 0:
            positions.append(
                _front_position_um(eta, 1000.0 * float(model.spacing[2]))
            )
            times.append(step * float(model.dt) * 1e6)
        if step < CALIBRATION_STEPS:
            eta, zeta, previous = advance(
                eta, zeta, previous, jnp.asarray(step, dtype=jnp.int32)
            )
    eta_host, zeta_host = jax.device_get((eta, zeta))
    return {
        "velocity_um_per_us": _velocity(positions, times),
        "positions_um": [float(value) for value in positions],
        "times_us": [float(value) for value in times],
        "eta_finite": bool(np.all(np.isfinite(np.asarray(eta_host)))),
        "zeta_finite": bool(np.all(np.isfinite(np.asarray(zeta_host)))),
        "zeta_min": float(np.min(np.asarray(zeta_host))),
        "zeta_max": float(np.max(np.asarray(zeta_host))),
    }


def calibrate_L_p(
    reference_config,
    cooling_K_per_step,
    tolerance=0.05,
    refine_iterations=12,
    *,
    center_temperature_K=1533.0,
    phase_beta=100.0,
    m_p=None,
    kappa_p=None,
    gamma_p=1.0,
):
    """Bracket and refine stable L_p values against the Z0 front speed."""
    sphere = CompactSphereConfig(ac_substeps=4)
    m_g, kappa_g = compact_sphere_interface_parameters(4.0)
    m_p = m_g if m_p is None else float(m_p)
    kappa_p = kappa_g if kappa_p is None else float(kappa_p)
    upper = stable_lp_upper_bound(
        reference_config,
        sphere,
        m_p,
        kappa_p,
        m_g,
        gamma_p=gamma_p,
        safety=0.5,
    )
    lower = min(1.0e6, upper / 1000.0)
    candidates = np.geomspace(lower, upper, 13)
    baseline = _run_planar(
        reference_config,
        float(cooling_K_per_step),
        1.0,
        dynamic=False,
        center_temperature_K=center_temperature_K,
        phase_beta=phase_beta,
        m_p=m_p,
        kappa_p=kappa_p,
        gamma_p=gamma_p,
    )
    target = float(baseline["velocity_um_per_us"])
    rows_by_L_p = {}

    def evaluate(candidate, stage):
        candidate = float(candidate)
        if candidate in rows_by_L_p:
            return rows_by_L_p[candidate]
        result = _run_planar(
            reference_config,
            float(cooling_K_per_step),
            candidate,
            dynamic=True,
            center_temperature_K=center_temperature_K,
            phase_beta=phase_beta,
            m_p=m_p,
            kappa_p=kappa_p,
            gamma_p=gamma_p,
        )
        relative_error = abs(result["velocity_um_per_us"] - target) / max(
            abs(target), 1e-12
        )
        row = {
            "L_p": candidate,
            "search_stage": stage,
            "relative_velocity_error": float(relative_error),
            **result,
        }
        rows_by_L_p[candidate] = row
        return row

    coarse_rows = [evaluate(candidate, "coarse") for candidate in candidates]
    brackets = []
    for left, right in zip(coarse_rows[:-1], coarse_rows[1:]):
        left_residual = left["velocity_um_per_us"] - target
        right_residual = right["velocity_um_per_us"] - target
        if left_residual == 0.0 or right_residual == 0.0:
            continue
        if left_residual * right_residual < 0.0:
            brackets.append((left, right))
    for left, right in brackets:
        left_value = left
        right_value = right
        for _ in range(int(refine_iterations)):
            middle_L_p = float(
                np.sqrt(left_value["L_p"] * right_value["L_p"])
            )
            middle = evaluate(middle_L_p, "bracket_refine")
            middle_residual = middle["velocity_um_per_us"] - target
            left_residual = left_value["velocity_um_per_us"] - target
            if middle_residual == 0.0:
                left_value = middle
                right_value = middle
                break
            if left_residual * middle_residual < 0.0:
                right_value = middle
            else:
                left_value = middle
    rows = sorted(rows_by_L_p.values(), key=lambda row: row["L_p"])
    best = min(rows, key=lambda row: (row["relative_velocity_error"], row["L_p"]))
    passed = bool(
        baseline["eta_finite"]
        and best["eta_finite"]
        and best["zeta_finite"]
        and best["relative_velocity_error"] <= float(tolerance)
    )
    return {
        "pass": passed,
        "cooling_K_per_step": float(cooling_K_per_step),
        "center_temperature_K": float(center_temperature_K),
        "phase_beta": float(phase_beta),
        "m_p": float(m_p),
        "kappa_p": float(kappa_p),
        "m_g": float(m_g),
        "gamma_p": float(gamma_p),
        "tolerance": float(tolerance),
        "stability_upper_bound": float(upper),
        "coarse_candidate_count": int(len(candidates)),
        "refined_bracket_count": int(len(brackets)),
        "refine_iterations_per_bracket": int(refine_iterations),
        "selected_L_p": float(best["L_p"]) if passed else None,
        "baseline": baseline,
        "best": best,
        "candidates": rows,
    }
