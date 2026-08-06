"""Scalar recovery and low-q spatial classification for SS316L probes."""
import csv
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy import ndimage
from scipy.special import expit

from src.pf.ss316l_design.parameters import (
    DT_S,
    GAUSSIAN_FIXED,
    LIQUIDUS_TEMPERATURE_K,
    SIM_TO_REAL_CODE_EFFECTIVE,
    SOLIDUS_TEMPERATURE_K,
    SPHERE_FIXED,
    parameter_set,
)


ZERO_D_TEMPERATURES_K = (800.0, 1000.0, 1200.0, 1400.0, 1600.0)
ZERO_D_INITIAL_ETA = (0.0, 1.0e-12, 1.0e-6, 1.0e-2)
ZERO_D_MAX_TIME_S = 0.1
ZERO_D_COMMON_TIME_S = 0.002
ZERO_D_SAMPLE_COUNT = 1001
STRICT_ZERO_Q_MAX = 1.0e-20
LOW_Q_MAX = 0.5
BULK_COLD_MARGIN_K = 50.0


def _write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def code_effective_values():
    """Return the frozen coefficients used by every diagnostic in this package."""
    values = parameter_set(SIM_TO_REAL_CODE_EFFECTIVE)["effective_ac"]
    if float(GAUSSIAN_FIXED["kinetic_scale"]) != 1.0:
        raise RuntimeError("SS316L liquid probes require kinetic_scale=1.0")
    return {
        "m_g": float(values["m_g_J_per_mm3"]),
        "kappa_g": float(values["kappa_g_J_per_mm"]),
        "L0": float(values["L0_mm3_per_J_s"]),
        "Qg": float(values["Qg_J_per_mol"]),
        "gas_const": float(values["gas_const_J_per_mol_K"]),
        "kinetic_scale": 1.0,
    }


def arrhenius_mobility(temperature_K, values=None):
    """Evaluate the production Arrhenius grain mobility."""
    values = code_effective_values() if values is None else values
    temperature = np.asarray(temperature_K, dtype=float)
    return values["L0"] * np.exp(
        -values["Qg"] / (values["gas_const"] * temperature)
    )


def recovery_exposure_increments(mobility, dt_s, m_g, kappa_g):
    """Return increments for A and the quantity inside the diffusion square root."""
    amplitude = mobility * m_g * dt_s
    diffusion = 2.0 * mobility * kappa_g * dt_s
    return amplitude, diffusion


def analytic_recovery_q(time_s, eta0, temperature_K, values=None):
    """Exact one-channel, zero-gradient solid-state recovery trajectory."""
    values = code_effective_values() if values is None else values
    time = np.asarray(time_s, dtype=float)
    q0 = float(eta0) ** 2
    if q0 == 0.0:
        return np.zeros_like(time)
    if not 0.0 < q0 < 1.0:
        raise ValueError("eta0 must satisfy 0 <= eta0 < 1")
    rate = float(arrhenius_mobility(temperature_K, values)) * values["m_g"]
    log_odds = np.log(q0) - np.log1p(-q0) + 2.0 * rate * time
    return expit(log_odds)


def analytic_crossing_time_s(eta0, temperature_K, target_q=LOW_Q_MAX, values=None):
    """Return the analytic time required to reach target_q."""
    values = code_effective_values() if values is None else values
    q0 = float(eta0) ** 2
    if q0 == 0.0:
        return float("inf")
    if q0 >= float(target_q):
        return 0.0
    rate = float(arrhenius_mobility(temperature_K, values)) * values["m_g"]
    return float(
        np.log((1.0 / q0 - 1.0) / (1.0 / float(target_q) - 1.0))
        / (2.0 * rate)
    )


def _numerical_zero_dimensional(temperature_K, n_steps):
    values = code_effective_values()
    eta_initial = jnp.asarray(ZERO_D_INITIAL_ETA, dtype=jnp.float64)
    rate = jnp.asarray(
        float(arrhenius_mobility(temperature_K, values)) * values["m_g"],
        dtype=eta_initial.dtype,
    )
    dt_sub = jnp.asarray(
        DT_S / int(SPHERE_FIXED["ac_substeps"]), dtype=eta_initial.dtype
    )

    def one_step(eta, _):
        def one_substep(_, value):
            return value + dt_sub * rate * (value - value**3)

        eta_next = jax.lax.fori_loop(
            0, int(SPHERE_FIXED["ac_substeps"]), one_substep, eta
        )
        return eta_next, eta_next**2

    @jax.jit
    def integrate():
        _, q = jax.lax.scan(one_step, eta_initial, None, length=int(n_steps))
        return jnp.concatenate((eta_initial[None, :] ** 2, q), axis=0)

    return np.asarray(jax.device_get(integrate()), dtype=float)


def zero_dimensional_recovery(output_dir=None, *, max_time_s=ZERO_D_MAX_TIME_S):
    """Validate zero-dimensional recovery against its analytic solution."""
    if max_time_s <= 0.0:
        raise ValueError("max_time_s must be positive")
    n_steps = int(round(float(max_time_s) / DT_S))
    if not np.isclose(n_steps * DT_S, max_time_s):
        raise ValueError("max_time_s must be an integer multiple of DT_S")
    sample_indices = np.unique(
        np.concatenate(
            (
                np.linspace(0, n_steps, ZERO_D_SAMPLE_COUNT).round().astype(np.int64),
                np.arange(0, min(n_steps, 2500) + 1, dtype=np.int64),
                np.asarray(
                    [min(n_steps, int(round(ZERO_D_COMMON_TIME_S / DT_S)))],
                    dtype=np.int64,
                ),
            )
        )
    )
    rows = []
    summaries = []
    all_pass = True
    for temperature_K in ZERO_D_TEMPERATURES_K:
        numerical = _numerical_zero_dimensional(temperature_K, n_steps)
        time_s = sample_indices * DT_S
        numerical_sample = numerical[sample_indices]
        for column, eta0 in enumerate(ZERO_D_INITIAL_ETA):
            exact = analytic_recovery_q(time_s, eta0, temperature_K)
            absolute = np.abs(numerical_sample[:, column] - exact)
            relative = absolute / np.maximum(np.abs(exact), 1.0e-20)
            observable = exact >= 1.0e-20
            tolerance_pass = bool(
                np.all(
                    (absolute[observable] <= 1.0e-6)
                    | (relative[observable] <= 0.02)
                )
            )
            if eta0 == 0.0:
                tolerance_pass = tolerance_pass and bool(
                    np.array_equal(numerical[:, column], np.zeros(numerical.shape[0]))
                )
            crossing_candidates = np.flatnonzero(
                numerical[:, column] >= LOW_Q_MAX
            )
            numerical_crossing = (
                float(crossing_candidates[0] * DT_S)
                if crossing_candidates.size
                else None
            )
            analytic_crossing = analytic_crossing_time_s(
                eta0, temperature_K
            )
            if np.isfinite(analytic_crossing) and analytic_crossing <= max_time_s:
                crossing_pass = bool(
                    numerical_crossing is not None
                    and abs(numerical_crossing - analytic_crossing)
                    / max(analytic_crossing, DT_S)
                    <= 0.02
                )
            else:
                crossing_pass = numerical_crossing is None
            case_pass = bool(tolerance_pass and crossing_pass)
            all_pass = all_pass and case_pass
            common_index = min(
                numerical.shape[0] - 1,
                int(round(ZERO_D_COMMON_TIME_S / DT_S)),
            )
            summary = {
                "temperature_K": float(temperature_K),
                "eta0": float(eta0),
                "analytic_crossing_time_s": (
                    float(analytic_crossing)
                    if np.isfinite(analytic_crossing)
                    else None
                ),
                "numerical_crossing_time_s": numerical_crossing,
                "q_at_2ms": float(numerical[common_index, column]),
                "maximum_absolute_error": float(np.max(absolute)),
                "maximum_relative_error_observable": float(
                    np.max(relative[observable]) if np.any(observable) else 0.0
                ),
                "strict_zero_preserved": bool(
                    eta0 != 0.0
                    or np.array_equal(
                        numerical[:, column], np.zeros(numerical.shape[0])
                    )
                ),
                "pass": case_pass,
            }
            summaries.append(summary)
            for index, step in enumerate(sample_indices):
                rows.append(
                    {
                        "temperature_K": float(temperature_K),
                        "eta0": float(eta0),
                        "step": int(step),
                        "time_s": float(time_s[index]),
                        "q_numerical": float(numerical_sample[index, column]),
                        "q_analytic": float(exact[index]),
                        "absolute_error": float(absolute[index]),
                        "relative_error": float(relative[index]),
                    }
                )
    low_temperature_freeze = all(
        row["q_at_2ms"] < LOW_Q_MAX
        for row in summaries
        if row["temperature_K"] <= 1000.0 and row["eta0"] > 0.0
    )
    report = {
        "task": "SS316L code-effective zero-dimensional amplitude recovery",
        "parameter_name": SIM_TO_REAL_CODE_EFFECTIVE,
        "kinetic_scale": 1.0,
        "temperatures_K": list(ZERO_D_TEMPERATURES_K),
        "initial_eta": list(ZERO_D_INITIAL_ETA),
        "dt_s": DT_S,
        "ac_substeps": int(SPHERE_FIXED["ac_substeps"]),
        "maximum_time_s": float(max_time_s),
        "combined_error_rule": "absolute <= 1e-6 or relative <= 2%",
        "low_temperature_freeze_at_2ms": bool(low_temperature_freeze),
        "cases": summaries,
        "pass": bool(all_pass and low_temperature_freeze),
    }
    if output_dir is not None:
        output_dir = Path(output_dir)
        _write_csv(output_dir / "reports" / "zero_d_history.csv", rows)
        _write_csv(output_dir / "reports" / "zero_d_cases.csv", summaries)
        _write_json(output_dir / "reports" / "zero_d_report.json", report)
    return {"report": report, "history_rows": rows, "case_rows": summaries}


def gradient_energy(eta, shape_zyx, spacing_zyx_um):
    """Return sum_i |grad eta_i|^2 in inverse-square millimetres."""
    shape = tuple(int(value) for value in shape_zyx)
    spacing_mm = tuple(float(value) / 1000.0 for value in spacing_zyx_um)
    values = np.asarray(eta, dtype=np.float32).reshape(shape + (-1,))
    result = np.zeros(shape, dtype=np.float32)
    for orientation in range(values.shape[-1]):
        gradients = np.gradient(
            values[..., orientation], *spacing_mm, edge_order=1
        )
        for component in gradients:
            result += np.asarray(component, dtype=np.float32) ** 2
    return result


def _component_bulk_mask(candidate, spacing_zyx_um, width_reference_um):
    candidate = np.asarray(candidate, dtype=bool)
    labels, count = ndimage.label(
        candidate, structure=ndimage.generate_binary_structure(3, 1)
    )
    bulk = np.zeros(candidate.shape, dtype=bool)
    component_rows = []
    for label in range(1, int(count) + 1):
        component = labels == label
        distance = ndimage.distance_transform_edt(
            component, sampling=tuple(float(value) for value in spacing_zyx_um)
        )
        thickness_um = 2.0 * float(np.max(distance))
        is_bulk = thickness_um > float(width_reference_um)
        if is_bulk:
            bulk |= component
        component_rows.append(
            {
                "component_id": int(label),
                "cell_count": int(np.count_nonzero(component)),
                "maximum_thickness_um": thickness_um,
                "bulk": bool(is_bulk),
            }
        )
    return bulk, component_rows


def source_distance_fields(
    ever_liquid,
    final_solid,
    implanted_cells,
    spacing_zyx_um,
):
    """Distances to unmelted epitaxial solid and actual implanted cells."""
    ever = np.asarray(ever_liquid, dtype=bool)
    source = (~ever) & np.asarray(final_solid, dtype=bool)
    spacing = tuple(float(value) for value in spacing_zyx_um)
    if np.any(source):
        epitaxy = ndimage.distance_transform_edt(~source, sampling=spacing)
    else:
        epitaxy = np.full(ever.shape, np.inf, dtype=np.float32)
    implanted = np.asarray(implanted_cells, dtype=bool)
    if np.any(implanted):
        nucleus = ndimage.distance_transform_edt(~implanted, sampling=spacing)
    else:
        nucleus = np.full(ever.shape, np.inf, dtype=np.float32)
    nearest = np.minimum(epitaxy, nucleus)
    return (
        np.asarray(epitaxy, dtype=np.float32),
        np.asarray(nucleus, dtype=np.float32),
        np.asarray(nearest, dtype=np.float32),
    )


def classify_low_q_case(
    *,
    eta,
    temperature_K,
    ever_liquid,
    q_at_down_liquidus,
    amplitude_exposure,
    diffusion_integral_mm2,
    implanted_cells,
    spacing_zyx_um,
    gradient_threshold_per_mm2,
    width_reference_um,
):
    """Partition final low-q cells without using owner or lineage."""
    shape = np.asarray(temperature_K).shape
    if len(shape) != 3:
        raise ValueError("temperature_K must be a three-dimensional field")
    q = np.sum(
        np.asarray(eta, dtype=np.float32).reshape(shape + (-1,)) ** 2,
        axis=-1,
    )
    temperature = np.asarray(temperature_K, dtype=np.float32)
    ever = np.asarray(ever_liquid, dtype=bool)
    final_solid = (q >= LOW_Q_MAX) & (temperature < LIQUIDUS_TEMPERATURE_K)
    g_eta = gradient_energy(eta, shape, spacing_zyx_um)
    unresolved = ever & (q < LOW_Q_MAX)
    thermal_liquid = unresolved & (temperature >= LIQUIDUS_TEMPERATURE_K)
    cold_low_gradient = (
        unresolved
        & (temperature <= SOLIDUS_TEMPERATURE_K - BULK_COLD_MARGIN_K)
        & (g_eta < float(gradient_threshold_per_mm2))
    )
    bulk, component_rows = _component_bulk_mask(
        cold_low_gradient, spacing_zyx_um, width_reference_um
    )
    interface_scale = unresolved & ~thermal_liquid & ~bulk
    classes = np.zeros(shape, dtype=np.uint8)
    classes[thermal_liquid] = 1
    classes[interface_scale] = 2
    classes[bulk] = 3
    if not np.array_equal(unresolved, classes > 0):
        raise RuntimeError("low-q classification does not partition unresolved cells")

    epitaxy_distance, nucleus_distance, nearest_distance = source_distance_fields(
        ever, final_solid, implanted_cells, spacing_zyx_um
    )
    q0 = np.asarray(q_at_down_liquidus, dtype=np.float32)
    exposure = np.asarray(amplitude_exposure, dtype=np.float32)
    diffusion_length_um = 1000.0 * np.sqrt(
        np.maximum(np.asarray(diffusion_integral_mm2, dtype=np.float32), 0.0)
    )
    no_source = bulk & (~np.isfinite(q0) | (q0 <= STRICT_ZERO_Q_MAX))
    required = np.full(shape, np.inf, dtype=np.float32)
    positive = np.isfinite(q0) & (q0 > STRICT_ZERO_Q_MAX)
    required[positive] = np.maximum(
        0.5 * np.log(LOW_Q_MAX / q0[positive]), 0.0
    )
    insufficient = bulk & ~no_source & (exposure < required)
    attributed = no_source | insufficient
    unresolved_count = int(np.count_nonzero(unresolved))
    bulk_count = int(np.count_nonzero(bulk))
    remelt_count = int(np.count_nonzero(ever))
    attributed_count = int(np.count_nonzero(attributed))
    bulk_share_of_low_q = bulk_count / max(unresolved_count, 1)
    if bulk_share_of_low_q >= 0.5:
        interpretation = "bulk_closure_defect_dominant"
    elif bulk_share_of_low_q >= 0.2:
        interpretation = "mixed_bulk_and_interface_scale"
    else:
        interpretation = "mostly_interface_scale_low_q"
    bulk_distance = nearest_distance[bulk]
    report = {
        "ever_liquid_cell_count": remelt_count,
        "unresolved_cell_count": unresolved_count,
        "thermal_liquid_cell_count": int(np.count_nonzero(thermal_liquid)),
        "interface_scale_low_q_cell_count": int(
            np.count_nonzero(interface_scale)
        ),
        "bulk_low_q_cell_count": bulk_count,
        "unresolved_fraction_in_remelt": unresolved_count / max(remelt_count, 1),
        "bulk_fraction_in_remelt": bulk_count / max(remelt_count, 1),
        "bulk_share_of_low_q": bulk_share_of_low_q,
        "bulk_interpretation": interpretation,
        "bulk_no_source_cell_count": int(np.count_nonzero(no_source)),
        "bulk_insufficient_exposure_cell_count": int(
            np.count_nonzero(insufficient)
        ),
        "bulk_source_or_mobility_attributed_fraction": (
            attributed_count / max(bulk_count, 1)
        ),
        "mobility_source_window_confirmed": bool(
            bulk_count > 0 and attributed_count / bulk_count >= 0.8
        ),
        "median_nearest_source_distance_um_in_bulk": (
            float(np.median(bulk_distance)) if bulk_distance.size else None
        ),
        "median_diffusion_length_um_in_bulk": (
            float(np.median(diffusion_length_um[bulk])) if bulk_count else None
        ),
        "gradient_threshold_per_mm2": float(gradient_threshold_per_mm2),
        "width_reference_um": float(width_reference_um),
        "partition_exact": True,
        "component_count": len(component_rows),
    }
    fields = {
        "q": q.astype(np.float32),
        "gradient_energy_per_mm2": g_eta.astype(np.float32),
        "final_solid": final_solid,
        "low_q_class": classes,
        "distance_to_epitaxy_um": epitaxy_distance,
        "distance_to_nucleus_um": nucleus_distance,
        "nearest_source_distance_um": nearest_distance,
        "diffusion_length_um": diffusion_length_um.astype(np.float32),
        "required_amplitude_exposure": required,
        "no_deterministic_source": no_source,
        "insufficient_amplitude_exposure": insufficient,
    }
    return {"report": report, "fields": fields, "component_rows": component_rows}
