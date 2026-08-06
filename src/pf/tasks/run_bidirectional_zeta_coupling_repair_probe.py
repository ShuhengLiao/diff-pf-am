"""Audit and probe the two gates for bidirectional dynamic zeta.

This task is isolated from the default solver.  It first audits the Yang2021
coefficient reconstruction and maps the high-temperature mixed-state
bifurcation.  It then moves a planar thermal front through a one-dimensional
liquid/solid pair and measures whether grain identity eta follows zeta.
"""
import argparse
import csv
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize_scalar, root

from src.pf.gaussian_nucleation.compact_sphere.config import (
    CompactSphereConfig,
    CompactSphereParameters,
)
from src.pf.gaussian_nucleation.config import (
    GaussianMaterialConfig,
    GaussianModelConfig,
    GaussianNucleationConfig,
)
from src.pf.independent_zeta.model import (
    IndependentZetaParameters,
    algebraic_phase,
    make_independent_zeta_integrator,
    stable_lp_upper_bound,
)
from src.pf.tasks.run_yang2021_exact_parameter_survival_probe import (
    YANG_AK,
    YANG_DELTA_FG,
    YANG_DELTA_FP,
    YANG_LG_UM,
    YANG_LP_UM,
    YANG_SIGMA_J_PER_M2,
    yang2021_coefficients,
)


CENTER_TEMPERATURE_K = 1609.0
HOT_TEMPERATURE_K = 2000.0
COLD_TEMPERATURE_K = 1400.0
DT_SECONDS = 2.0e-7
AC_SUBSTEPS = 4
SPACING_MM = 0.002
GAMMA_PHASE_GRAIN = 1.0
STRICT_LIQUID_ZETA_MAX = 0.05
STRICT_LIQUID_Q_MAX = 0.1
SOLID_ZETA_MIN = 0.95
GRAIN_Q_MIN = 0.5
ZERO_D_STEPS = 10_000

LINE_CELLS = 121
INITIAL_FRONT_UM = 180.0
FINAL_FRONT_UM = 60.0
PULLING_SPEED_UM_PER_US = 0.2
THERMAL_SLOPE_K_PER_UM = 50.0
PREHOLD_STEPS = 500
MOVE_STEPS = int(
    round(
        (INITIAL_FRONT_UM - FINAL_FRONT_UM)
        / PULLING_SPEED_UM_PER_US
        / (DT_SECONDS * 1.0e6)
    )
)
POSTHOLD_STEPS = 1_000
LINE_STEPS = PREHOLD_STEPS + MOVE_STEPS + POSTHOLD_STEPS
FRAME_STRIDE = 25

PHASE_BETAS = (21.0, 50.0, 100.0, 200.0)
MP_OVER_MG_VALUES = (0.5, 0.5001, 0.51, 0.55, 0.6, 0.75, 1.0)
FRONT_CASES = (
    ("current_reconstruction", 0.5, 21.0, 1.0),
    ("energy_margin_beta21", 0.55, 21.0, 1.0),
    ("energy_margin_beta100_Lg1", 0.55, 100.0, 1.0),
    ("energy_margin_beta100_Lg2", 0.55, 100.0, 2.0),
    ("energy_margin_beta100_Lg4", 0.55, 100.0, 4.0),
    ("energy_margin_beta100_Lg8", 0.55, 100.0, 8.0),
)


def _write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def phase_fraction(temperature_K, phase_beta):
    return 0.5 * (
        1.0
        - np.tanh(
            float(phase_beta)
            * (float(temperature_K) / CENTER_TEMPERATURE_K - 1.0)
        )
    )


def thermal_transition_width_K(phase_beta, low=0.1, high=0.9):
    lower = np.arctanh(1.0 - 2.0 * float(low))
    upper = np.arctanh(1.0 - 2.0 * float(high))
    return float((lower - upper) * CENTER_TEMPERATURE_K / float(phase_beta))


def critical_mp_over_mg(phi, coupling=GAMMA_PHASE_GRAIN):
    """Largest ratio admitting a mixed stationary pair at fixed phi.

    For eta != 0, write s = 1-zeta.  The stationary equations give
    eta^2 = 1-2*c*s^2 and
    m_p/m_g = c*s*(1-2*c*s^2)/(1-phi-s).  The maximum is the
    saddle-node boundary between no mixed extrema and a saddle/minimum pair.
    """
    phi = float(phi)
    coupling = float(coupling)
    upper = min(1.0 / np.sqrt(2.0 * coupling), 1.0 - phi)
    if upper <= 0.0:
        return 0.0

    def negative_ratio(s):
        denominator = 1.0 - phi - s
        if denominator <= 0.0:
            return np.inf
        return -coupling * s * (1.0 - 2.0 * coupling * s**2) / denominator

    result = minimize_scalar(
        negative_ratio,
        bounds=(1.0e-12, upper - 1.0e-12),
        method="bounded",
    )
    return float(-result.fun)


def _normalized_gradient(state, phi, mp_over_mg, coupling):
    zeta, eta = np.asarray(state, dtype=float)
    return np.asarray(
        [
            2.0 * mp_over_mg * (zeta - phi)
            - 2.0 * coupling * (1.0 - zeta) * eta**2,
            eta * (eta**2 - 1.0 + 2.0 * coupling * (1.0 - zeta) ** 2),
        ]
    )


def _normalized_hessian(state, mp_over_mg, coupling):
    zeta, eta = np.asarray(state, dtype=float)
    cross = -4.0 * coupling * (1.0 - zeta) * eta
    return np.asarray(
        [
            [2.0 * mp_over_mg + 2.0 * coupling * eta**2, cross],
            [
                cross,
                3.0 * eta**2
                - 1.0
                + 2.0 * coupling * (1.0 - zeta) ** 2,
            ],
        ]
    )


def local_stationary_points(temperature_K, phase_beta, mp_over_mg):
    phi = phase_fraction(temperature_K, phase_beta)
    points = []
    for zeta_seed in np.linspace(0.0, 1.0, 11):
        for eta_seed in np.linspace(0.0, 1.0, 11):
            result = root(
                lambda state: _normalized_gradient(
                    state, phi, mp_over_mg, GAMMA_PHASE_GRAIN
                ),
                np.asarray([zeta_seed, eta_seed]),
            )
            if not result.success:
                continue
            state = np.asarray(result.x, dtype=float)
            if np.any(state < -1.0e-7) or np.any(state > 1.0 + 1.0e-7):
                continue
            state = np.clip(state, 0.0, 1.0)
            if np.linalg.norm(
                _normalized_gradient(
                    state, phi, mp_over_mg, GAMMA_PHASE_GRAIN
                )
            ) > 1.0e-9:
                continue
            if any(np.linalg.norm(state - value) < 1.0e-6 for value in points):
                continue
            points.append(state)
    rows = []
    for zeta, eta in sorted(points, key=lambda value: (value[0], value[1])):
        eigenvalues = np.linalg.eigvalsh(
            _normalized_hessian(
                (zeta, eta), mp_over_mg, GAMMA_PHASE_GRAIN
            )
        )
        q = eta**2
        rows.append(
            {
                "zeta": float(zeta),
                "eta": float(eta),
                "q": float(q),
                "minimum_hessian_eigenvalue_normalized": float(eigenvalues[0]),
                "stable": bool(eigenvalues[0] > 1.0e-10),
                "mixed": bool(
                    STRICT_LIQUID_ZETA_MAX < zeta < SOLID_ZETA_MIN
                    and q > STRICT_LIQUID_Q_MAX
                ),
            }
        )
    return rows


def _model(line_cells, eta_mobility_multiplier):
    coefficients = yang2021_coefficients()
    return GaussianModelConfig(
        grid_shape=(1, 1, int(line_cells)),
        spacing=(SPACING_MM, SPACING_MM, SPACING_MM),
        dt=DT_SECONDS,
        num_orientations=1,
        material=GaussianMaterialConfig(
            L0=(
                coefficients["L0_mm3_per_J_s"]
                * float(eta_mobility_multiplier)
            ),
            Qg=coefficients["Qg_J_per_mol"],
            gas_const=coefficients["gas_const_J_per_mol_K"],
            melting_temperature=1533.0,
        ),
        nucleation=GaussianNucleationConfig(),
        anisotropy_epsilon=0.0,
    )


def _parameters():
    coefficients = yang2021_coefficients()
    return CompactSphereParameters(
        m_g=coefficients["m_g"],
        kappa_g=coefficients["kappa_g"],
        kinetic_scale=1.0,
        mean_undercooling_K=12.0,
        std_undercooling_K=6.0,
        anisotropy_epsilon=0.0,
    )


def _zeta_parameters(model, mp_over_mg):
    coefficients = yang2021_coefficients()
    m_p = float(mp_over_mg) * coefficients["m_g"]
    sphere = CompactSphereConfig(ac_substeps=AC_SUBSTEPS)
    upper = stable_lp_upper_bound(
        model,
        sphere,
        m_p,
        coefficients["kappa_p"],
        coefficients["m_g"],
        gamma_p=GAMMA_PHASE_GRAIN,
    )
    return (
        IndependentZetaParameters(
            m_p=m_p,
            kappa_p=coefficients["kappa_p"],
            L_p=0.9 * upper,
            gamma_p=GAMMA_PHASE_GRAIN,
        ),
        float(upper),
    )


def zero_dimensional_trajectory(phase_beta, mp_over_mg):
    model = _model(1, 1.0)
    parameters = _parameters()
    zeta_parameters, upper = _zeta_parameters(model, mp_over_mg)
    integrate = make_independent_zeta_integrator(
        model,
        CompactSphereConfig(ac_substeps=AC_SUBSTEPS),
        CENTER_TEMPERATURE_K,
        dynamic=True,
        phase_beta=phase_beta,
    )
    @jax.jit
    def simulate(temperature_value):
        temperature = jnp.asarray([temperature_value], dtype=jnp.float32)

        def step(carry, _):
            return (
                integrate(
                    carry[0],
                    carry[1],
                    temperature,
                    temperature,
                    parameters,
                    zeta_parameters,
                ),
                None,
            )

        return jax.lax.scan(
            step,
            (
                jnp.ones((1, 1), dtype=jnp.float32),
                jnp.ones((1,), dtype=jnp.float32),
            ),
            xs=None,
            length=ZERO_D_STEPS,
        )[0]

    eta_final, zeta_final = jax.device_get(simulate(HOT_TEMPERATURE_K))
    eta_cold, zeta_cold = jax.device_get(simulate(COLD_TEMPERATURE_K))
    q_final = float(np.sum(np.asarray(eta_final) ** 2))
    zeta_final = float(np.asarray(zeta_final)[0])
    q_cold = float(np.sum(np.asarray(eta_cold) ** 2))
    zeta_cold = float(np.asarray(zeta_cold)[0])
    stationary = local_stationary_points(
        HOT_TEMPERATURE_K, phase_beta, mp_over_mg
    )
    stable_mixed = [row for row in stationary if row["stable"] and row["mixed"]]
    return {
        "phase_beta": float(phase_beta),
        "mp_over_mg": float(mp_over_mg),
        "phi_at_2000K": phase_fraction(HOT_TEMPERATURE_K, phase_beta),
        "thermal_10_90_width_K": thermal_transition_width_K(phase_beta),
        "critical_mp_over_mg_at_2000K": critical_mp_over_mg(
            phase_fraction(HOT_TEMPERATURE_K, phase_beta)
        ),
        "stable_mixed_minimum_count": len(stable_mixed),
        "final_zeta_from_solid": zeta_final,
        "final_q_from_solid": q_final,
        "strict_liquid_from_solid": bool(
            zeta_final <= STRICT_LIQUID_ZETA_MAX
            and q_final <= STRICT_LIQUID_Q_MAX
        ),
        "final_zeta_at_1400K_from_solid": zeta_cold,
        "final_q_at_1400K_from_solid": q_cold,
        "solid_retained_at_1400K": bool(
            zeta_cold >= SOLID_ZETA_MIN and q_cold >= GRAIN_Q_MIN
        ),
        "L_p": float(zeta_parameters.L_p),
        "stable_L_p_upper_bound": upper,
        "finite": bool(np.isfinite(zeta_final) and np.isfinite(q_final)),
    }


def _front_position_um(step_id):
    moving_step = jnp.clip(step_id - PREHOLD_STEPS, 0, MOVE_STEPS)
    distance = (
        moving_step.astype(jnp.float32)
        * DT_SECONDS
        * 1.0e6
        * PULLING_SPEED_UM_PER_US
    )
    return INITIAL_FRONT_UM - distance


def _temperature_field(step_id):
    x_um = jnp.arange(LINE_CELLS, dtype=jnp.float32) * (SPACING_MM * 1000.0)
    front_um = _front_position_um(step_id)
    temperature = CENTER_TEMPERATURE_K + THERMAL_SLOPE_K_PER_UM * (
        front_um - x_um
    )
    return jnp.clip(temperature, COLD_TEMPERATURE_K, HOT_TEMPERATURE_K)


def _right_connected_front(mask):
    mask = np.asarray(mask, dtype=bool)
    connected = np.logical_and.accumulate(mask[::-1])[::-1]
    indices = np.flatnonzero(connected)
    return int(indices[0]) if indices.size else int(mask.size)


def planar_front_case(name, mp_over_mg, phase_beta, eta_mobility_multiplier):
    model = _model(LINE_CELLS, eta_mobility_multiplier)
    parameters = _parameters()
    zeta_parameters, upper = _zeta_parameters(model, mp_over_mg)
    integrate = make_independent_zeta_integrator(
        model,
        CompactSphereConfig(ac_substeps=AC_SUBSTEPS),
        CENTER_TEMPERATURE_K,
        dynamic=True,
        phase_beta=phase_beta,
    )
    temperature_initial = _temperature_field(jnp.asarray(0, dtype=jnp.int32))
    zeta_initial = algebraic_phase(
        temperature_initial, CENTER_TEMPERATURE_K, beta=phase_beta
    ).astype(jnp.float32)
    x_um = jnp.arange(LINE_CELLS, dtype=jnp.float32) * (SPACING_MM * 1000.0)
    eta_initial = (x_um >= INITIAL_FRONT_UM).astype(jnp.float32)[:, None]

    @jax.jit
    def simulate(eta_start):
        def step(carry, step_id):
            eta_value, zeta_value, previous = carry
            temperature = _temperature_field(step_id + 1)
            eta_next, zeta_next = integrate(
                eta_value,
                zeta_value,
                previous,
                temperature,
                parameters,
                zeta_parameters,
            )
            eta_next = eta_next.at[:2].set(0.0)
            zeta_next = zeta_next.at[:2].set(0.0)
            zeta_next = zeta_next.at[-2:].set(1.0)
            eta_next = jax.lax.cond(
                jnp.any(eta_start[-2:] > 0.0),
                lambda value: value.at[-2:].set(1.0),
                lambda value: value.at[-2:].set(0.0),
                eta_next,
            )
            q_next = jnp.sum(eta_next**2, axis=1)
            return (eta_next, zeta_next, temperature), (
                q_next,
                zeta_next,
                temperature,
            )

        return jax.lax.scan(
            step,
            (eta_start, zeta_initial, temperature_initial),
            jnp.arange(LINE_STEPS, dtype=jnp.int32),
        )

    final, history = simulate(eta_initial)
    q_history, zeta_history, temperature_history = jax.device_get(history)
    q_history = np.asarray(q_history)
    zeta_history = np.asarray(zeta_history)
    temperature_history = np.asarray(temperature_history)
    frame_indices = np.unique(
        np.append(np.arange(FRAME_STRIDE - 1, LINE_STEPS, FRAME_STRIDE), LINE_STEPS - 1)
    )
    frame_rows = []
    for frame_index in frame_indices:
        zeta_front = _right_connected_front(zeta_history[frame_index] >= 0.5)
        eta_front = _right_connected_front(q_history[frame_index] >= GRAIN_Q_MIN)
        thermal_front_um = float(_front_position_um(frame_index + 1))
        frame_rows.append(
            {
                "case": name,
                "step": int(frame_index + 1),
                "time_us": float((frame_index + 1) * DT_SECONDS * 1.0e6),
                "thermal_front_um": thermal_front_um,
                "zeta_front_um": float(zeta_front * SPACING_MM * 1000.0),
                "eta_front_um": float(eta_front * SPACING_MM * 1000.0),
                "zeta_thermal_lag_um": float(
                    zeta_front * SPACING_MM * 1000.0 - thermal_front_um
                ),
                "eta_zeta_lag_um": float(
                    (eta_front - zeta_front) * SPACING_MM * 1000.0
                ),
            }
        )

    move_start = PREHOLD_STEPS
    move_end = PREHOLD_STEPS + MOVE_STEPS - 1
    movement_rows = [
        row
        for row in frame_rows
        if move_start < row["step"] <= move_end + 1
    ]
    q_final = q_history[-1]
    zeta_final = zeta_history[-1]
    x_values_um = np.arange(LINE_CELLS) * SPACING_MM * 1000.0
    swept = (
        (x_values_um >= FINAL_FRONT_UM + YANG_LP_UM)
        & (x_values_um <= INITIAL_FRONT_UM - YANG_LP_UM)
    )
    final_inherited = swept & (zeta_final >= SOLID_ZETA_MIN) & (q_final >= GRAIN_Q_MIN)
    # Exclude two diffuse-interface widths.  A one-width cut still contains
    # the physical zeta tail and is not a bulk-liquid qualification region.
    far_hot = x_values_um <= FINAL_FRONT_UM - 2.0 * YANG_LP_UM
    hot_liquid = (
        far_hot
        & (zeta_final <= STRICT_LIQUID_ZETA_MAX)
        & (q_final <= STRICT_LIQUID_Q_MAX)
    )
    final_row = frame_rows[-1]
    maximum_moving_eta_lag = max(row["eta_zeta_lag_um"] for row in movement_rows)
    median_moving_eta_lag = float(
        np.median([row["eta_zeta_lag_um"] for row in movement_rows])
    )
    summary = {
        "case": name,
        "mp_over_mg": float(mp_over_mg),
        "phase_beta": float(phase_beta),
        "eta_mobility_multiplier": float(eta_mobility_multiplier),
        "L_g_prefactor_mm3_per_J_s": float(model.material.L0),
        "L_p": float(zeta_parameters.L_p),
        "stable_L_p_upper_bound": upper,
        "final_zeta_thermal_lag_um": final_row["zeta_thermal_lag_um"],
        "final_eta_zeta_lag_um": final_row["eta_zeta_lag_um"],
        "maximum_moving_eta_zeta_lag_um": float(maximum_moving_eta_lag),
        "median_moving_eta_zeta_lag_um": median_moving_eta_lag,
        "final_inherited_fraction_of_swept_band": float(
            np.count_nonzero(final_inherited) / max(np.count_nonzero(swept), 1)
        ),
        "final_strict_liquid_fraction_of_far_hot": float(
            np.count_nonzero(hot_liquid) / max(np.count_nonzero(far_hot), 1)
        ),
        "finite": bool(
            np.all(np.isfinite(q_history))
            and np.all(np.isfinite(zeta_history))
        ),
    }
    fields = {
        "frame_steps": (frame_indices + 1).astype(np.int32),
        "q": q_history[frame_indices].astype(np.float32),
        "zeta": zeta_history[frame_indices].astype(np.float32),
        "temperature_K": temperature_history[frame_indices].astype(np.float32),
    }
    return summary, frame_rows, fields


def isolated_no_mother_case(mp_over_mg, phase_beta, eta_mobility_multiplier):
    model = _model(LINE_CELLS, eta_mobility_multiplier)
    parameters = _parameters()
    zeta_parameters, _ = _zeta_parameters(model, mp_over_mg)
    integrate = make_independent_zeta_integrator(
        model,
        CompactSphereConfig(ac_substeps=AC_SUBSTEPS),
        CENTER_TEMPERATURE_K,
        dynamic=True,
        phase_beta=phase_beta,
    )
    temperature_initial = _temperature_field(jnp.asarray(0, dtype=jnp.int32))
    zeta_initial = algebraic_phase(
        temperature_initial, CENTER_TEMPERATURE_K, beta=phase_beta
    ).astype(jnp.float32)

    @jax.jit
    def simulate():
        def step(carry, step_id):
            eta_value, zeta_value, previous = carry
            temperature = _temperature_field(step_id + 1)
            eta_next, zeta_next = integrate(
                eta_value,
                zeta_value,
                previous,
                temperature,
                parameters,
                zeta_parameters,
            )
            eta_next = eta_next.at[:2].set(0.0).at[-2:].set(0.0)
            zeta_next = zeta_next.at[:2].set(0.0).at[-2:].set(1.0)
            return (eta_next, zeta_next, temperature), None

        return jax.lax.scan(
            step,
            (
                jnp.zeros((LINE_CELLS, 1), dtype=jnp.float32),
                zeta_initial,
                temperature_initial,
            ),
            jnp.arange(LINE_STEPS, dtype=jnp.int32),
        )[0]

    eta_final, zeta_final, _ = jax.device_get(simulate())
    q_final = np.sum(np.asarray(eta_final) ** 2, axis=1)
    return {
        "final_spontaneous_grain_cells": int(np.count_nonzero(q_final >= GRAIN_Q_MIN)),
        "maximum_final_q": float(np.max(q_final)),
        "minimum_final_zeta": float(np.min(zeta_final)),
        "maximum_final_zeta": float(np.max(zeta_final)),
    }


def coefficient_audit():
    coefficients = yang2021_coefficients()
    ratio_from_definitions = (
        (YANG_SIGMA_J_PER_M2 / YANG_SIGMA_J_PER_M2)
        * (YANG_DELTA_FG / YANG_DELTA_FP)
        * (YANG_LG_UM / YANG_LP_UM)
    )
    temperatures = (1400.0, 1533.0, 1609.0, 1723.0, 2000.0)
    mobility_rows = []
    for temperature_K in temperatures:
        L_g = coefficients["L0_mm3_per_J_s"] * np.exp(
            -coefficients["Qg_J_per_mol"]
            / (coefficients["gas_const_J_per_mol_K"] * temperature_K)
        )
        mobility_rows.append(
            {
                "temperature_K": temperature_K,
                "L_g_mm3_per_J_s": float(L_g),
                "m_g_L_g_per_s": float(coefficients["m_g"] * L_g),
                "eta_local_relaxation_time_us": float(
                    1.0e6 / (coefficients["m_g"] * L_g)
                ),
                "eta_diffusivity_um2_per_us": float(coefficients["kappa_g"] * L_g),
            }
        )
    hot_L_g = mobility_rows[-1]["L_g_mm3_per_J_s"]
    dt_sub = DT_SECONDS / AC_SUBSTEPS
    local_spectral_bound = 4.0 * coefficients["m_g"]
    one_dimensional_spectral_bound = (
        local_spectral_bound + 4.0 * coefficients["kappa_g"] / SPACING_MM**2
    )
    three_dimensional_spectral_bound = (
        local_spectral_bound + 12.0 * coefficients["kappa_g"] / SPACING_MM**2
    )
    return {
        "paper_equations": {
            "m_p": "3 sigma_p / (4 Delta_f_p l_p)",
            "m_g": "3 sigma_g0 / (4 Delta_f_g l_g)",
            "kappa_p": "3 sigma_p l_p / 4",
            "kappa_g": "a_k sigma_g l_g",
            "L_g": "D_g / (a_k l_g)",
            "phase_beta_vartheta": "not reported by Yang2021",
            "L_p": "not reported by Yang2021",
        },
        "published_or_reconstructed_values": {
            **coefficients,
            "sigma_p_J_per_m2": YANG_SIGMA_J_PER_M2,
            "sigma_g0_J_per_m2": YANG_SIGMA_J_PER_M2,
            "liquid_solid_width_um": YANG_LP_UM,
            "grain_boundary_width_um": YANG_LG_UM,
            "delta_f_p": YANG_DELTA_FP,
            "delta_f_g": YANG_DELTA_FG,
            "a_k_used_locally": YANG_AK,
            "mp_over_mg": float(coefficients["m_p"] / coefficients["m_g"]),
            "mp_over_mg_from_physical_definitions": float(ratio_from_definitions),
        },
        "local_implementation_audit": {
            "phase_and_grain_RHS_functional_form_matches_Yang_equations_8_to_11": True,
            "exact_Yang_parameter_reproduction": False,
            "omitted_plus_one_quarter_energy_constant_changes_RHS": False,
            "phase_grain_coupling_coefficient": GAMMA_PHASE_GRAIN,
            "phase_beta_21_supported_by_paper": False,
            "reason_phase_beta_21_is_invalid": (
                "21 degrees is a TiB2 heterogeneous-nucleation contact angle, "
                "not the unreported vartheta in Yang Eq. 9"
            ),
            "L_p_is_published_Yang_value": False,
            "grain_competition_gamma_is_published": False,
            "a_k_value_is_explicitly_published_by_Yang": False,
        },
        "mobility_by_temperature": mobility_rows,
        "explicit_eta_multiplier_bounds_at_2000K": {
            "one_dimensional_absolute_upper": float(
                2.0 / (dt_sub * hot_L_g * one_dimensional_spectral_bound)
            ),
            "three_dimensional_absolute_upper": float(
                2.0 / (dt_sub * hot_L_g * three_dimensional_spectral_bound)
            ),
            "note": "linearized worst-case Euler bounds without a safety factor",
        },
    }


def run(out_dir):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(path.is_file() for path in out_dir.rglob("*")):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    reports_dir = out_dir / "reports"
    numpy_dir = out_dir / "numpy"
    reports_dir.mkdir(parents=True, exist_ok=True)
    numpy_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    audit = coefficient_audit()
    zero_rows = []
    for phase_beta in PHASE_BETAS:
        for ratio in MP_OVER_MG_VALUES:
            zero_rows.append(zero_dimensional_trajectory(phase_beta, ratio))

    front_rows = []
    frame_rows = []
    fields = {}
    for name, ratio, phase_beta, mobility_multiplier in FRONT_CASES:
        summary, frames, case_fields = planar_front_case(
            name, ratio, phase_beta, mobility_multiplier
        )
        front_rows.append(summary)
        frame_rows.extend(frames)
        for key, value in case_fields.items():
            fields[f"{name}_{key}"] = value

    candidates = [
        row
        for row in zero_rows
        if row["phase_beta"] == 100.0
        and row["mp_over_mg"] >= 0.55
        and row["stable_mixed_minimum_count"] == 0
        and row["strict_liquid_from_solid"]
        and row["solid_retained_at_1400K"]
        and row["finite"]
    ]
    energy_candidate = min(candidates, key=lambda row: row["mp_over_mg"])
    front_candidates = [
        row
        for row in front_rows
        if row["mp_over_mg"] == energy_candidate["mp_over_mg"]
        and row["phase_beta"] == energy_candidate["phase_beta"]
        and row["finite"]
        and abs(row["final_zeta_thermal_lag_um"]) <= YANG_LP_UM
        and row["final_eta_zeta_lag_um"] <= YANG_LP_UM
        and row["maximum_moving_eta_zeta_lag_um"] <= YANG_LP_UM
        and row["final_inherited_fraction_of_swept_band"] >= 0.95
        and row["final_strict_liquid_fraction_of_far_hot"] >= 0.95
    ]
    selected = (
        min(front_candidates, key=lambda row: row["eta_mobility_multiplier"])
        if front_candidates
        else None
    )
    isolated = (
        isolated_no_mother_case(
            selected["mp_over_mg"],
            selected["phase_beta"],
            selected["eta_mobility_multiplier"],
        )
        if selected is not None
        else None
    )
    operational_pass = bool(
        selected is not None
        and isolated is not None
        and isolated["final_spontaneous_grain_cells"] == 0
    )
    report = {
        "task": "bidirectional zeta coupling repair gates",
        "complete": True,
        "independent_probe": True,
        "default_solver_modified": False,
        "nucleation_enabled": False,
        "anisotropy_enabled": False,
        "coefficient_audit": audit,
        "energy_gate": {
            "analytic_high_temperature_boundary_at_phi_zero": (
                "m_p/m_g > 0.5 for unit phase-grain coupling"
            ),
            "required_margin_rule_used": "m_p/m_g >= 0.55",
            "candidate": energy_candidate,
            "pass": bool(energy_candidate),
        },
        "front_gate": {
            "grid_cells": LINE_CELLS,
            "spacing_um": SPACING_MM * 1000.0,
            "dt_us": DT_SECONDS * 1.0e6,
            "pulling_speed_um_per_us": PULLING_SPEED_UM_PER_US,
            "initial_front_um": INITIAL_FRONT_UM,
            "final_front_um": FINAL_FRONT_UM,
            "variants": front_rows,
            "selected": selected,
            "isolated_no_mother_control": isolated,
            "pass": operational_pass,
        },
        "bidirectional_dynamic_zeta_probe_pass": operational_pass,
        "production_model_authorized": False,
        "production_blocker": (
            "candidate coefficients are structural probe values, not IN718 calibration"
            if operational_pass
            else "no tested eta mobility follows zeta within one interface width"
        ),
        "elapsed_seconds": float(time.perf_counter() - started),
        "devices": [str(device) for device in jax.devices()],
    }
    _write_csv(reports_dir / "zero_dimensional_energy_gate.csv", zero_rows)
    _write_csv(reports_dir / "planar_front_variants.csv", front_rows)
    _write_csv(reports_dir / "planar_front_frames.csv", frame_rows)
    _write_csv(
        reports_dir / "eta_mobility_by_temperature.csv",
        audit["mobility_by_temperature"],
    )
    np.savez_compressed(numpy_dir / "planar_front_fields.npz", **fields)
    report_path = reports_dir / "coupling_repair_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    arguments = parser.parse_args()
    run(arguments.out_dir)


if __name__ == "__main__":
    main()
