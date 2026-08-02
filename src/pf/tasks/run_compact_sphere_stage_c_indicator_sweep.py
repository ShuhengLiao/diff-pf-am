"""Compare Stage-C solid indicators without changing the canonical solver."""
import argparse
import csv
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy import ndimage

from src.pf.gaussian_nucleation.compact_sphere.ambbench_case0 import (
    build_compact_sphere_case0_problem,
)
from src.pf.gaussian_nucleation.compact_sphere.config import (
    CompactSphereConfig,
    CompactSphereParameters,
    compact_sphere_interface_parameters,
)
from src.pf.gaussian_nucleation.compact_sphere.integrator import (
    make_subcycled_ac_integrator,
)
from src.pf.tasks.run_compact_sphere_stage_c import (
    CHUNK,
    KINETIC_SCALES,
    N_STEPS,
    SOLID_Q_MIN,
)


INTERFACE_WIDTH_UM = 4.0
RADIUS_UM = 5.0
INITIAL_SUBSTEPS = (8, 12)
PHI_THRESHOLDS = (0.90, 0.95, 0.99)
SOLID_PHI_MIN = 0.99
SAMPLE_STEPS = (3000, 5000, 7500, 10000)


def solid_phase_indicator(eta, array_module=jnp):
    return array_module.clip(array_module.sum(eta, axis=1), 0.0, 1.0)


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _connectivity(solid, ever_liquid):
    structure = ndimage.generate_binary_structure(3, 1)
    labels, _ = ndimage.label(solid, structure=structure)
    source_labels = np.unique(labels[solid & (~ever_liquid)])
    source_labels = source_labels[source_labels > 0]
    track_solid = solid & ever_liquid
    connected = np.isin(labels, source_labels) & track_solid
    track_count = int(np.count_nonzero(track_solid))
    connected_count = int(np.count_nonzero(connected))
    return {
        "track_solid_cell_count": track_count,
        "track_solid_fraction": track_count
        / max(np.count_nonzero(ever_liquid), 1),
        "connected_track_cell_count": connected_count,
        "connected_track_fraction": connected_count / max(track_count, 1),
    }


def _snapshot_row(
    step,
    kinetic_scale,
    substeps,
    q,
    phi,
    ever_liquid,
    temperature,
    shape,
    eta_min,
    eta_max,
    negative_eta_count,
):
    q = np.asarray(q).reshape(shape)
    phi = np.asarray(phi).reshape(shape)
    melted = np.asarray(ever_liquid, dtype=bool).reshape(shape)
    temperature = np.asarray(temperature).reshape(shape)
    row = {
        "step": step,
        "time_ms": step * 2e-7 * 1e3,
        "kinetic_scale": kinetic_scale,
        "ac_substeps": substeps,
        "ever_liquid_cell_count": int(np.count_nonzero(melted)),
        "q_solid_fraction": float(
            np.count_nonzero((q >= SOLID_Q_MIN) & melted)
            / max(np.count_nonzero(melted), 1)
        ),
        "q_min": float(np.min(q)),
        "q_max": float(np.max(q)),
        "eta_min": float(eta_min),
        "eta_max": float(eta_max),
        "negative_eta_count": int(negative_eta_count),
    }
    current_liquid = temperature >= 1609.0
    row["current_liquid_cell_count"] = int(np.count_nonzero(current_liquid))
    row["current_liquid_phi_p95"] = (
        float(np.percentile(phi[current_liquid], 95.0))
        if np.any(current_liquid)
        else 0.0
    )
    row["current_liquid_phi_max"] = (
        float(np.max(phi[current_liquid])) if np.any(current_liquid) else 0.0
    )
    for threshold in PHI_THRESHOLDS:
        key = f"phi_{threshold:.2f}"
        row[f"{key}_solid_fraction"] = float(
            np.count_nonzero((phi >= threshold) & melted)
            / max(np.count_nonzero(melted), 1)
        )
    return row


def _run_case(problem, kinetic_scale, substeps):
    model = problem["config"]
    sphere = CompactSphereConfig(
        radius_um=RADIUS_UM,
        interface_width_um=INTERFACE_WIDTH_UM,
        ac_substeps=substeps,
    )
    m_g, kappa_g = compact_sphere_interface_parameters(
        INTERFACE_WIDTH_UM
    )
    parameters = CompactSphereParameters(
        m_g=m_g,
        kappa_g=kappa_g,
        kinetic_scale=kinetic_scale,
        anisotropy_epsilon=0.0,
    )
    integrate = make_subcycled_ac_integrator(model, sphere)
    temperature_at_step = problem["temperature_at_step"]
    thermal = problem["thermal_parameters"]

    @jax.jit
    def run_chunk(eta, previous, ever_liquid, step_start):
        def thermal_step(carry, offset):
            values, temperature_previous, melted = carry
            current = jnp.reshape(
                temperature_at_step(step_start + offset + 1, thermal), (-1,)
            )
            values = integrate(values, temperature_previous, current, parameters)
            return (
                values,
                current,
                melted
                | (current >= model.nucleation.liquidus_temperature),
            ), None

        return jax.lax.scan(
            thermal_step,
            (eta, previous, ever_liquid),
            jnp.arange(CHUNK, dtype=jnp.int32),
        )[0]

    eta = problem["initial_eta"]
    previous = jnp.reshape(temperature_at_step(0, thermal), (-1,))
    ever_liquid = jnp.zeros((eta.shape[0],), dtype=bool)
    shape = tuple(model.grid_shape)
    rows = []
    final_values = None
    for step_start in range(0, N_STEPS, CHUNK):
        eta, previous, ever_liquid = run_chunk(
            eta,
            previous,
            ever_liquid,
            jnp.asarray(step_start, dtype=jnp.int32),
        )
        step = step_start + CHUNK
        if step not in SAMPLE_STEPS:
            continue
        q_device = jnp.sum(eta**2, axis=1)
        phi_device = solid_phase_indicator(eta)
        values = jax.device_get(
            (
                q_device,
                phi_device,
                ever_liquid,
                previous,
                jnp.min(eta),
                jnp.max(eta),
                jnp.count_nonzero(eta < 0.0),
            )
        )
        q, phi, melted, temperature, eta_min, eta_max, negative_count = values
        row = _snapshot_row(
            step,
            kinetic_scale,
            substeps,
            q,
            phi,
            melted,
            temperature,
            shape,
            eta_min,
            eta_max,
            negative_count,
        )
        rows.append(row)
        final_values = (
            np.asarray(q).reshape(shape),
            np.asarray(phi).reshape(shape),
            np.asarray(melted, dtype=bool).reshape(shape),
        )
        print(json.dumps(row), flush=True)
    q, phi, melted = final_values
    finite = bool(np.all(np.isfinite(q)) and np.all(np.isfinite(phi)))
    summary = {
        **rows[-1],
        "finite": finite,
        "q_bounded": bool(
            finite and np.min(q) >= -1e-5 and np.max(q) <= 1.0 + 1e-5
        ),
    }
    q_connectivity = _connectivity(q >= SOLID_Q_MIN, melted)
    summary.update(
        {
            f"q_{key}": value for key, value in q_connectivity.items()
        }
    )
    for threshold in PHI_THRESHOLDS:
        connectivity = _connectivity(phi >= threshold, melted)
        prefix = f"phi_{threshold:.2f}"
        summary.update(
            {f"{prefix}_{key}": value for key, value in connectivity.items()}
        )
    return summary, rows


def _initial_selection(summaries, threshold):
    prefix = f"phi_{threshold:.2f}"
    scale_rows = []
    for scale in KINETIC_SCALES:
        by_substep = {
            row["ac_substeps"]: row
            for row in summaries
            if row["kinetic_scale"] == scale
        }
        row8 = by_substep[8]
        row12 = by_substep[12]
        solid_difference = abs(
            row8[f"{prefix}_track_solid_fraction"]
            - row12[f"{prefix}_track_solid_fraction"]
        )
        connectivity_difference = abs(
            row8[f"{prefix}_connected_track_fraction"]
            - row12[f"{prefix}_connected_track_fraction"]
        )
        physical8 = bool(
            row8["finite"]
            and row8["q_bounded"]
            and row8[f"{prefix}_track_solid_fraction"] >= 0.5
            and row8[f"{prefix}_connected_track_fraction"] >= 0.99
        )
        physical12 = bool(
            row12["finite"]
            and row12["q_bounded"]
            and row12[f"{prefix}_track_solid_fraction"] >= 0.5
            and row12[f"{prefix}_connected_track_fraction"] >= 0.99
        )
        eligible = bool(
            physical8
            and physical12
            and solid_difference <= 0.02
            and connectivity_difference <= 0.01
        )
        scale_rows.append(
            {
                "phi_threshold": threshold,
                "kinetic_scale": scale,
                "physical_8": physical8,
                "physical_12": physical12,
                "solid_fraction_difference_8_vs_12": solid_difference,
                "connectivity_difference_8_vs_12": connectivity_difference,
                "eligible": eligible,
            }
        )
    eligible = [row for row in scale_rows if row["eligible"]]
    selected = (
        min(eligible, key=lambda row: row["kinetic_scale"])
        if eligible
        else None
    )
    return scale_rows, selected


def _substep_selection(summaries, threshold, kinetic_scale):
    prefix = f"phi_{threshold:.2f}"
    by_substep = {
        row["ac_substeps"]: row
        for row in summaries
        if row["kinetic_scale"] == kinetic_scale
    }
    reference = by_substep[12]
    eligible = []
    rows = []
    for substeps in sorted(by_substep):
        row = by_substep[substeps]
        solid_difference = abs(
            row[f"{prefix}_track_solid_fraction"]
            - reference[f"{prefix}_track_solid_fraction"]
        )
        connectivity_difference = abs(
            row[f"{prefix}_connected_track_fraction"]
            - reference[f"{prefix}_connected_track_fraction"]
        )
        passed = bool(
            row["finite"]
            and row["q_bounded"]
            and row[f"{prefix}_track_solid_fraction"] >= 0.5
            and row[f"{prefix}_connected_track_fraction"] >= 0.99
            and solid_difference <= 0.02
            and connectivity_difference <= 0.01
        )
        rows.append(
            {
                "phi_threshold": threshold,
                "kinetic_scale": kinetic_scale,
                "ac_substeps": substeps,
                "solid_fraction_difference_from_12": solid_difference,
                "connectivity_difference_from_12": connectivity_difference,
                "eligible": passed,
            }
        )
        if passed:
            eligible.append(substeps)
    return rows, min(eligible) if eligible else None


def run(out_dir):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    reports = out_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    sphere = CompactSphereConfig(
        radius_um=RADIUS_UM,
        interface_width_um=INTERFACE_WIDTH_UM,
        ac_substeps=8,
    )
    problem = build_compact_sphere_case0_problem(
        n_steps=N_STEPS,
        chunk=CHUNK,
        proposal_density_m3=0.0,
        sphere_config=sphere,
    )
    started = time.perf_counter()
    summaries = []
    history = []
    for scale in KINETIC_SCALES:
        for substeps in INITIAL_SUBSTEPS:
            summary, rows = _run_case(problem, scale, substeps)
            summaries.append(summary)
            history.extend(rows)
    initial_rows = []
    initial_selected = {}
    selected_scales = set()
    for threshold in PHI_THRESHOLDS:
        rows, selected = _initial_selection(summaries, threshold)
        initial_rows.extend(rows)
        initial_selected[f"{threshold:.2f}"] = selected
        if selected is not None:
            selected_scales.add(selected["kinetic_scale"])
    for scale in sorted(selected_scales):
        summary, rows = _run_case(problem, scale, 4)
        summaries.append(summary)
        history.extend(rows)
    substep_rows = []
    final_selected = {}
    for threshold in PHI_THRESHOLDS:
        initial = initial_selected[f"{threshold:.2f}"]
        if initial is None:
            final_selected[f"{threshold:.2f}"] = None
            continue
        rows, substeps = _substep_selection(
            summaries, threshold, initial["kinetic_scale"]
        )
        substep_rows.extend(rows)
        final_selected[f"{threshold:.2f}"] = {
            "kinetic_scale": initial["kinetic_scale"],
            "minimum_converged_substeps": substeps,
        }
    m_g, kappa_g = compact_sphere_interface_parameters(
        INTERFACE_WIDTH_UM
    )
    report = {
        "diagnostic": "compact-sphere Stage-C solid-indicator sweep",
        "complete": True,
        "canonical_forward_modified": False,
        "solid_phase_indicator": "clip(sum_i eta_i, 0, 1)",
        "phi_thresholds": PHI_THRESHOLDS,
        "initial_substeps": INITIAL_SUBSTEPS,
        "adaptively_probed_substeps": 4,
        "final_selected": final_selected,
        "interface_width_um": INTERFACE_WIDTH_UM,
        "radius_um": RADIUS_UM,
        "m_g": m_g,
        "kappa_g": kappa_g,
        "summaries": summaries,
        "initial_selection_rows": initial_rows,
        "substep_selection_rows": substep_rows,
        "elapsed_seconds": time.perf_counter() - started,
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
    }
    _write_csv(reports / "indicator_history.csv", history)
    _write_csv(reports / "indicator_summaries.csv", summaries)
    _write_csv(reports / "initial_selection.csv", initial_rows)
    if substep_rows:
        _write_csv(reports / "substep_selection.csv", substep_rows)
    (reports / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    arguments = parser.parse_args()
    run(arguments.out_dir)


if __name__ == "__main__":
    main()
