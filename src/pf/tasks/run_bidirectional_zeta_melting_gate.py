"""Gate bidirectional dynamic-zeta epitaxy on genuine melting.

This isolated probe does not modify the default solver.  It first enumerates
the stationary points of the one-cell local free energy, then runs a seeded
one-dimensional melt/cool cycle.  A three-dimensional epitaxy probe is only
authorized if the current bidirectional coupling reaches a strict liquid and
subsequently regrows only from a connected solid parent.
"""
import argparse
import csv
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import root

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
    make_independent_zeta_integrator,
    stable_lp_upper_bound,
)
from src.pf.tasks.run_yang2021_exact_parameter_survival_probe import (
    yang2021_coefficients,
)
from src.pf.tasks.run_yang2021_radius12_cet_gate import YANG_ZETA_L_P
from src.pf.tasks.run_yang_survival_existence_probes import YANG_PHASE_BETA


CENTER_TEMPERATURE_K = 1609.0
COLD_TEMPERATURE_K = 1400.0
HOT_TEMPERATURE_K = 2000.0
TEMPERATURES_K = (1400.0, 1609.0, 1723.0, 2000.0)
DT_SECONDS = 2.0e-7
AC_SUBSTEPS = 4
N_STEPS = 10_000
HEAT_RAMP_STEPS = 1_000
HEAT_END_STEP = 5_000
FRAME_STRIDE = 100
LINE_CELLS = 101
HOT_CELLS = 80
LIQUID_SEED_CELLS = 2
SPACING_MM = 0.002
STRICT_LIQUID_ZETA_MAX = 0.05
STRICT_LIQUID_Q_MAX = 0.1
SOLID_ZETA_MIN = 0.95
GRAIN_Q_MIN = 0.5


def _write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _phi_temperature(temperature_K):
    return 0.5 * (
        1.0
        - np.tanh(
            YANG_PHASE_BETA
            * (float(temperature_K) / CENTER_TEMPERATURE_K - 1.0)
        )
    )


def _local_energy(state, temperature_K, gamma_p, coefficients=None):
    coefficients = yang2021_coefficients() if coefficients is None else coefficients
    zeta, eta = np.asarray(state, dtype=float)
    phi = _phi_temperature(temperature_K)
    phase = coefficients["m_p"] * (
        (1.0 - zeta) ** 2 * phi + zeta**2 * (1.0 - phi)
    )
    grain = coefficients["m_g"] * (
        eta**4 / 4.0
        - eta**2 / 2.0
        + float(gamma_p) * (1.0 - zeta) ** 2 * eta**2
    )
    return float(phase + grain)


def _local_gradient(state, temperature_K, gamma_p, coefficients=None):
    coefficients = yang2021_coefficients() if coefficients is None else coefficients
    zeta, eta = np.asarray(state, dtype=float)
    phi = _phi_temperature(temperature_K)
    return np.asarray(
        [
            2.0 * coefficients["m_p"] * (zeta - phi)
            - 2.0
            * coefficients["m_g"]
            * float(gamma_p)
            * (1.0 - zeta)
            * eta**2,
            coefficients["m_g"]
            * eta
            * (
                eta**2
                - 1.0
                + 2.0 * float(gamma_p) * (1.0 - zeta) ** 2
            ),
        ],
        dtype=float,
    )


def _local_hessian(state, gamma_p, coefficients=None):
    coefficients = yang2021_coefficients() if coefficients is None else coefficients
    zeta, eta = np.asarray(state, dtype=float)
    cross = (
        -4.0
        * coefficients["m_g"]
        * float(gamma_p)
        * (1.0 - zeta)
        * eta
    )
    return np.asarray(
        [
            [
                2.0 * coefficients["m_p"]
                + 2.0
                * coefficients["m_g"]
                * float(gamma_p)
                * eta**2,
                cross,
            ],
            [
                cross,
                coefficients["m_g"]
                * (
                    3.0 * eta**2
                    - 1.0
                    + 2.0 * float(gamma_p) * (1.0 - zeta) ** 2
                ),
            ],
        ],
        dtype=float,
    )


def local_stationary_points(temperature_K, gamma_p):
    points = []
    for zeta_seed in np.linspace(0.0, 1.0, 11):
        for eta_seed in np.linspace(0.0, 1.0, 11):
            result = root(
                lambda state: _local_gradient(
                    state, temperature_K, gamma_p
                ),
                np.asarray([zeta_seed, eta_seed]),
            )
            if not result.success:
                continue
            zeta, eta = np.asarray(result.x, dtype=float)
            if not (-1.0e-7 <= zeta <= 1.0 + 1.0e-7):
                continue
            if not (-1.0e-7 <= eta <= 1.0 + 1.0e-7):
                continue
            state = np.clip(np.asarray([zeta, eta]), 0.0, 1.0)
            if np.linalg.norm(
                _local_gradient(state, temperature_K, gamma_p)
            ) > 1.0e-9:
                continue
            if any(np.linalg.norm(state - existing) < 1.0e-6 for existing in points):
                continue
            points.append(state)
    rows = []
    for state in sorted(points, key=lambda value: (value[0], value[1])):
        eigenvalues = np.linalg.eigvalsh(_local_hessian(state, gamma_p))
        zeta, eta = state
        q = eta**2
        rows.append(
            {
                "temperature_K": float(temperature_K),
                "gamma_p": float(gamma_p),
                "zeta": float(zeta),
                "eta": float(eta),
                "q": float(q),
                "energy_J_per_mm3": _local_energy(
                    state, temperature_K, gamma_p
                ),
                "hessian_min_eigenvalue": float(eigenvalues[0]),
                "hessian_max_eigenvalue": float(eigenvalues[-1]),
                "stable_local_minimum": bool(eigenvalues[0] > 1.0e-10),
                "strict_liquid": bool(
                    zeta <= STRICT_LIQUID_ZETA_MAX
                    and q <= STRICT_LIQUID_Q_MAX
                ),
                "mixed": bool(
                    STRICT_LIQUID_ZETA_MAX < zeta < SOLID_ZETA_MIN
                    and q > STRICT_LIQUID_Q_MAX
                ),
            }
        )
    return rows


def _model(grid_shape):
    coefficients = yang2021_coefficients()
    return GaussianModelConfig(
        grid_shape=tuple(int(value) for value in grid_shape),
        spacing=(SPACING_MM, SPACING_MM, SPACING_MM),
        dt=DT_SECONDS,
        num_orientations=1,
        material=GaussianMaterialConfig(
            L0=coefficients["L0_mm3_per_J_s"],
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


def _zeta_parameters(gamma_p):
    coefficients = yang2021_coefficients()
    return IndependentZetaParameters(
        m_p=coefficients["m_p"],
        kappa_p=coefficients["kappa_p"],
        L_p=YANG_ZETA_L_P,
        gamma_p=float(gamma_p),
    )


def _sphere():
    return CompactSphereConfig(ac_substeps=AC_SUBSTEPS)


def _zero_dimensional_trajectory(temperature_K, gamma_p, initial_eta, initial_zeta):
    model = _model((1, 1, 1))
    parameters = _parameters()
    zeta_parameters = _zeta_parameters(gamma_p)
    integrate = make_independent_zeta_integrator(
        model,
        _sphere(),
        CENTER_TEMPERATURE_K,
        dynamic=True,
        phase_beta=YANG_PHASE_BETA,
    )
    temperature = jnp.asarray([temperature_K], dtype=jnp.float32)

    @jax.jit
    def simulate(eta_initial, zeta_initial):
        def step(carry, _):
            eta_value, zeta_value = carry
            eta_next, zeta_next = integrate(
                eta_value,
                zeta_value,
                temperature,
                temperature,
                parameters,
                zeta_parameters,
            )
            return (eta_next, zeta_next), (
                eta_next[0, 0] ** 2,
                zeta_next[0],
            )

        return jax.lax.scan(
            step,
            (
                jnp.asarray([[initial_eta]], dtype=jnp.float32),
                jnp.asarray([initial_zeta], dtype=jnp.float32),
            ),
            xs=None,
            length=N_STEPS,
        )

    (_, _), (q_values, zeta_values) = simulate(initial_eta, initial_zeta)
    q_values, zeta_values = jax.device_get((q_values, zeta_values))
    q_values = np.asarray(q_values)
    zeta_values = np.asarray(zeta_values)
    liquid = (
        (q_values <= STRICT_LIQUID_Q_MAX)
        & (zeta_values <= STRICT_LIQUID_ZETA_MAX)
    )
    first_liquid = np.flatnonzero(liquid)
    return {
        "temperature_K": float(temperature_K),
        "gamma_p": float(gamma_p),
        "initial_eta": float(initial_eta),
        "initial_zeta": float(initial_zeta),
        "initial_q": float(initial_eta**2),
        "final_q": float(q_values[-1]),
        "final_zeta": float(zeta_values[-1]),
        "minimum_q": float(np.min(q_values)),
        "minimum_zeta": float(np.min(zeta_values)),
        "reached_strict_liquid": bool(first_liquid.size),
        "first_strict_liquid_step": (
            int(first_liquid[0] + 1) if first_liquid.size else None
        ),
        "finite": bool(
            np.all(np.isfinite(q_values))
            and np.all(np.isfinite(zeta_values))
        ),
    }


def _temperature_profile(step, isolated):
    step = jnp.asarray(step, dtype=jnp.float32)
    heating_fraction = jnp.minimum((step + 1.0) / HEAT_RAMP_STEPS, 1.0)
    cooling_fraction = jnp.clip(
        (step - HEAT_END_STEP + 1.0) / (N_STEPS - HEAT_END_STEP),
        0.0,
        1.0,
    )
    hot_temperature = jnp.where(
        step < HEAT_END_STEP,
        COLD_TEMPERATURE_K
        + (HOT_TEMPERATURE_K - COLD_TEMPERATURE_K) * heating_fraction,
        HOT_TEMPERATURE_K
        + (COLD_TEMPERATURE_K - HOT_TEMPERATURE_K) * cooling_fraction,
    )
    hot_count = LINE_CELLS if isolated else HOT_CELLS
    indices = jnp.arange(LINE_CELLS)
    return jnp.where(indices < hot_count, hot_temperature, COLD_TEMPERATURE_K)


def _right_connected(mask):
    mask = np.asarray(mask, dtype=bool)
    connected = np.zeros(mask.shape, dtype=bool)
    active = True
    for index in range(mask.size - 1, -1, -1):
        active = bool(active and mask[index])
        connected[index] = active
    return connected


def _line_variant(name, gamma_p, liquid_seed, isolated):
    model = _model((1, 1, LINE_CELLS))
    parameters = _parameters()
    zeta_parameters = _zeta_parameters(gamma_p)
    integrate = make_independent_zeta_integrator(
        model,
        _sphere(),
        CENTER_TEMPERATURE_K,
        dynamic=True,
        phase_beta=YANG_PHASE_BETA,
    )
    initial_temperature = jnp.full(
        (LINE_CELLS,), COLD_TEMPERATURE_K, dtype=jnp.float32
    )
    eta_initial = jnp.ones((LINE_CELLS, 1), dtype=jnp.float32)
    zeta_initial = jnp.ones((LINE_CELLS,), dtype=jnp.float32)
    if liquid_seed:
        eta_initial = eta_initial.at[:LIQUID_SEED_CELLS].set(0.0)
        zeta_initial = zeta_initial.at[:LIQUID_SEED_CELLS].set(0.0)

    @jax.jit
    def simulate():
        def step(carry, step_id):
            eta_value, zeta_value, previous, ever_hot, ever_liquid = carry
            temperature = _temperature_profile(step_id, isolated)
            eta_next, zeta_next = integrate(
                eta_value,
                zeta_value,
                previous,
                temperature,
                parameters,
                zeta_parameters,
            )
            seed_active = liquid_seed & (step_id < HEAT_END_STEP)
            eta_next = jax.lax.cond(
                seed_active,
                lambda value: value.at[:LIQUID_SEED_CELLS].set(0.0),
                lambda value: value,
                eta_next,
            )
            zeta_next = jax.lax.cond(
                seed_active,
                lambda value: value.at[:LIQUID_SEED_CELLS].set(0.0),
                lambda value: value,
                zeta_next,
            )
            q_next = jnp.sum(eta_next**2, axis=1)
            hot_next = ever_hot | (
                temperature >= model.nucleation.liquidus_temperature
            )
            liquid_now = (
                hot_next
                & (zeta_next <= STRICT_LIQUID_ZETA_MAX)
                & (q_next <= STRICT_LIQUID_Q_MAX)
            )
            liquid_next = ever_liquid | liquid_now
            hold_zero = liquid_next & (zeta_next < 0.5)
            eta_next = jnp.where(
                hold_zero[:, None], jnp.zeros_like(eta_next), eta_next
            )
            q_after = jnp.sum(eta_next**2, axis=1)
            return (
                eta_next,
                zeta_next,
                temperature,
                hot_next,
                liquid_next,
            ), (q_after, zeta_next, temperature, liquid_next)

        return jax.lax.scan(
            step,
            (
                eta_initial,
                zeta_initial,
                initial_temperature,
                jnp.zeros((LINE_CELLS,), dtype=bool),
                jnp.zeros((LINE_CELLS,), dtype=bool),
            ),
            jnp.arange(N_STEPS, dtype=jnp.int32),
        )

    final, history = simulate()
    (eta_final, zeta_final, _, ever_hot, ever_liquid) = jax.device_get(final)
    q_history, zeta_history, temperature_history, liquid_history = jax.device_get(
        history
    )
    q_history = np.asarray(q_history)
    zeta_history = np.asarray(zeta_history)
    temperature_history = np.asarray(temperature_history)
    liquid_history = np.asarray(liquid_history, dtype=bool)
    eta_final = np.asarray(eta_final)
    zeta_final = np.asarray(zeta_final)
    ever_hot = np.asarray(ever_hot, dtype=bool)
    ever_liquid = np.asarray(ever_liquid, dtype=bool)

    heat_index = HEAT_END_STEP - 1
    q_heat = q_history[heat_index]
    zeta_heat = zeta_history[heat_index]
    thermal_hot = temperature_history[heat_index] >= model.nucleation.liquidus_temperature
    strict_heat_liquid = (
        thermal_hot
        & (q_heat <= STRICT_LIQUID_Q_MAX)
        & (zeta_heat <= STRICT_LIQUID_ZETA_MAX)
    )
    mixed_heat = (
        thermal_hot
        & (q_heat > STRICT_LIQUID_Q_MAX)
        & (q_heat < SOLID_ZETA_MIN)
        & (zeta_heat > STRICT_LIQUID_ZETA_MAX)
        & (zeta_heat < SOLID_ZETA_MIN)
    )
    q_final = np.sum(eta_final**2, axis=1)
    final_solid = (zeta_final >= SOLID_ZETA_MIN) & (q_final >= GRAIN_Q_MIN)
    recovered = ever_liquid & final_solid
    connected = _right_connected(final_solid)
    inherited = recovered & connected

    frame_indices = np.unique(
        np.append(np.arange(FRAME_STRIDE - 1, N_STEPS, FRAME_STRIDE), N_STEPS - 1)
    )
    frame_rows = []
    for index in frame_indices:
        zeta_solid = zeta_history[index] >= 0.5
        eta_solid = q_history[index] >= GRAIN_Q_MIN
        zeta_connected = _right_connected(zeta_solid)
        eta_connected = _right_connected(eta_solid)
        zeta_front = int(np.flatnonzero(zeta_connected)[0]) if np.any(zeta_connected) else LINE_CELLS
        eta_front = int(np.flatnonzero(eta_connected)[0]) if np.any(eta_connected) else LINE_CELLS
        frame_rows.append(
            {
                "variant": name,
                "step": int(index + 1),
                "time_us": float((index + 1) * DT_SECONDS * 1.0e6),
                "strict_liquid_cells": int(
                    np.count_nonzero(
                        (zeta_history[index] <= STRICT_LIQUID_ZETA_MAX)
                        & (q_history[index] <= STRICT_LIQUID_Q_MAX)
                    )
                ),
                "zeta_front_index_from_left": zeta_front,
                "eta_front_index_from_left": eta_front,
                "eta_zeta_front_lag_cells": int(eta_front - zeta_front),
            }
        )
    summary = {
        "variant": name,
        "gamma_p": float(gamma_p),
        "liquid_seed": bool(liquid_seed),
        "isolated_no_mother": bool(isolated),
        "thermally_hot_cells_at_heat_end": int(np.count_nonzero(thermal_hot)),
        "strict_liquid_cells_at_heat_end": int(np.count_nonzero(strict_heat_liquid)),
        "strict_liquid_fraction_at_heat_end": float(
            np.count_nonzero(strict_heat_liquid)
            / max(np.count_nonzero(thermal_hot), 1)
        ),
        "mixed_cells_at_heat_end": int(np.count_nonzero(mixed_heat)),
        "historical_strict_liquid_cells": int(np.count_nonzero(ever_liquid)),
        "final_zeta_solid_fraction_of_ever_liquid": float(
            np.count_nonzero(ever_liquid & (zeta_final >= SOLID_ZETA_MIN))
            / max(np.count_nonzero(ever_liquid), 1)
        ),
        "final_eta_recovery_fraction_of_ever_liquid": float(
            np.count_nonzero(recovered) / max(np.count_nonzero(ever_liquid), 1)
        ),
        "final_inherited_fraction_of_recovered": float(
            np.count_nonzero(inherited) / max(np.count_nonzero(recovered), 1)
        ),
        "final_spontaneous_solid_cells": (
            int(np.count_nonzero(recovered)) if isolated else 0
        ),
        "final_q_min": float(np.min(q_final)),
        "final_q_max": float(np.max(q_final)),
        "final_zeta_min": float(np.min(zeta_final)),
        "final_zeta_max": float(np.max(zeta_final)),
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
        "ever_liquid": liquid_history[frame_indices],
    }
    return summary, frame_rows, fields


def run(out_dir):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(path.is_file() for path in out_dir.rglob("*")):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    reports_dir = out_dir / "reports"
    numpy_dir = out_dir / "numpy"
    reports_dir.mkdir(parents=True, exist_ok=True)
    numpy_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    stationary_rows = []
    for gamma_p in (1.0, 0.0):
        for temperature_K in TEMPERATURES_K:
            stationary_rows.extend(
                local_stationary_points(temperature_K, gamma_p)
            )
    trajectory_rows = []
    initial_states = {
        "solid": (1.0, 1.0),
        "mixed": (np.sqrt(0.5), 0.5),
        "liquid": (0.0, 0.0),
    }
    for gamma_p in (1.0, 0.0):
        for temperature_K in TEMPERATURES_K:
            for initial_name, (eta, zeta) in initial_states.items():
                row = _zero_dimensional_trajectory(
                    temperature_K, gamma_p, eta, zeta
                )
                trajectory_rows.append({"initial_state": initial_name, **row})

    line_definitions = (
        ("bidirectional_no_seed", 1.0, False, False),
        ("bidirectional_liquid_seed", 1.0, True, False),
        ("one_way_liquid_seed", 0.0, True, False),
        ("one_way_isolated_liquid", 0.0, True, True),
    )
    line_rows = []
    frame_rows = []
    fields = {}
    for name, gamma_p, seed, isolated in line_definitions:
        summary, frames, variant_fields = _line_variant(
            name, gamma_p, seed, isolated
        )
        line_rows.append(summary)
        frame_rows.extend(frames)
        for key, value in variant_fields.items():
            fields[f"{name}_{key}"] = value

    high_stable = [
        row
        for row in stationary_rows
        if row["temperature_K"] == HOT_TEMPERATURE_K
        and row["gamma_p"] == 1.0
        and row["stable_local_minimum"]
    ]
    mixed_high_stable = [row for row in high_stable if row["mixed"]]
    solid_start = next(
        row
        for row in trajectory_rows
        if row["temperature_K"] == HOT_TEMPERATURE_K
        and row["gamma_p"] == 1.0
        and row["initial_state"] == "solid"
    )
    line_by_name = {row["variant"]: row for row in line_rows}
    seeded = line_by_name["bidirectional_liquid_seed"]
    isolated = line_by_name["one_way_isolated_liquid"]
    zero_dimensional_gate = bool(
        not mixed_high_stable and solid_start["reached_strict_liquid"]
    )
    one_dimensional_gate = bool(
        seeded["strict_liquid_fraction_at_heat_end"] >= 0.90
        and seeded["final_eta_recovery_fraction_of_ever_liquid"] >= 0.95
        and seeded["final_inherited_fraction_of_recovered"] >= 0.95
        and isolated["final_spontaneous_solid_cells"] == 0
    )
    model = _model((1, 1, LINE_CELLS))
    stability_upper = stable_lp_upper_bound(
        model,
        _sphere(),
        yang2021_coefficients()["m_p"],
        yang2021_coefficients()["kappa_p"],
        yang2021_coefficients()["m_g"],
        gamma_p=1.0,
    )
    report = {
        "task": "bidirectional dynamic-zeta genuine-melting gate",
        "complete": True,
        "independent_probe": True,
        "default_solver_modified": False,
        "physical_parameters_changed": False,
        "nucleation_enabled": False,
        "anisotropy_epsilon": 0.0,
        "current_bidirectional_gamma_p": 1.0,
        "one_way_control_gamma_p": 0.0,
        "thresholds": {
            "strict_liquid_zeta_max": STRICT_LIQUID_ZETA_MAX,
            "strict_liquid_q_max": STRICT_LIQUID_Q_MAX,
            "final_solid_zeta_min": SOLID_ZETA_MIN,
            "grain_q_min": GRAIN_Q_MIN,
        },
        "integration": {
            "dt_seconds": DT_SECONDS,
            "ac_substeps": AC_SUBSTEPS,
            "n_steps": N_STEPS,
            "L_p": YANG_ZETA_L_P,
            "stable_L_p_upper_bound": stability_upper,
            "L_p_below_bound": bool(YANG_ZETA_L_P <= stability_upper),
            "clipping": False,
        },
        "zero_dimensional": {
            "high_temperature_stable_minima": high_stable,
            "stable_mixed_minimum_count": len(mixed_high_stable),
            "solid_initial_trajectory_at_2000K": solid_start,
            "pass": zero_dimensional_gate,
        },
        "one_dimensional": {
            "line_cells": LINE_CELLS,
            "spacing_um": SPACING_MM * 1000.0,
            "heat_ramp_steps": HEAT_RAMP_STEPS,
            "heat_end_step": HEAT_END_STEP,
            "cool_end_step": N_STEPS,
            "variants": line_rows,
            "pass": one_dimensional_gate,
        },
        "three_dimensional_epitaxy_authorized": bool(
            zero_dimensional_gate and one_dimensional_gate
        ),
        "stop_stage": (
            "three_dimensional_epitaxy"
            if zero_dimensional_gate and one_dimensional_gate
            else (
                "zero_dimensional_free_energy"
                if not zero_dimensional_gate
                else "one_dimensional_melt_front"
            )
        ),
        "elapsed_seconds": float(time.perf_counter() - started),
        "devices": [str(device) for device in jax.devices()],
    }
    _write_csv(reports_dir / "local_stationary_points.csv", stationary_rows)
    _write_csv(reports_dir / "zero_dimensional_trajectories.csv", trajectory_rows)
    _write_csv(reports_dir / "one_dimensional_variants.csv", line_rows)
    _write_csv(reports_dir / "one_dimensional_frames.csv", frame_rows)
    np.savez_compressed(numpy_dir / "one_dimensional_fields.npz", **fields)
    report_path = reports_dir / "melting_gate_report.json"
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
