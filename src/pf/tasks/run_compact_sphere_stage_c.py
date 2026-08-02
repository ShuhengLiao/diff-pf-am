"""Select converged Case-0 kinetics without nucleation."""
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


KINETIC_SCALES = (4.0, 4.5, 5.0, 5.5, 6.0)
AC_SUBSTEPS = (4, 8, 12)
N_STEPS = 10000
CHUNK = 50
CHECK_INTERVAL = 500
SOLID_Q_MIN = 0.5


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _connectivity(final_solid, ever_liquid):
    structure = ndimage.generate_binary_structure(3, 1)
    labels, _ = ndimage.label(final_solid, structure=structure)
    source_labels = np.unique(labels[final_solid & (~ever_liquid)])
    source_labels = source_labels[source_labels > 0]
    track_solid = final_solid & ever_liquid
    connected = np.isin(labels, source_labels) & track_solid
    return {
        "track_solid_cell_count": int(np.count_nonzero(track_solid)),
        "connected_track_solid_cell_count": int(np.count_nonzero(connected)),
        "connected_track_fraction": float(
            np.count_nonzero(connected) / max(np.count_nonzero(track_solid), 1)
        ),
    }


def _run_one(problem, kinetic_scale, substeps, interface_width_um, radius_um):
    model = problem["config"]
    sphere = CompactSphereConfig(
        radius_um=radius_um,
        interface_width_um=interface_width_um,
        ac_substeps=substeps,
    )
    m_g, kappa_g = compact_sphere_interface_parameters(interface_width_um)
    parameters = CompactSphereParameters(
        m_g=m_g,
        kappa_g=kappa_g,
        kinetic_scale=kinetic_scale,
        anisotropy_epsilon=0.0,
    )
    integrate = make_subcycled_ac_integrator(model, sphere)
    temperature_at_step = problem["temperature_at_step"]
    thermal_parameters = problem["thermal_parameters"]

    @jax.jit
    def run_chunk(eta, temperature_previous, ever_liquid, step_start):
        def thermal_step(carry, offset):
            values, previous, melted = carry
            current = jnp.reshape(
                temperature_at_step(
                    step_start + offset + 1, thermal_parameters
                ),
                (-1,),
            )
            values = integrate(values, previous, current, parameters)
            return (
                values,
                current,
                melted
                | (current >= model.nucleation.liquidus_temperature),
            ), None

        result, _ = jax.lax.scan(
            thermal_step,
            (eta, temperature_previous, ever_liquid),
            jnp.arange(CHUNK, dtype=jnp.int32),
        )
        return result

    eta = problem["initial_eta"]
    temperature = jnp.reshape(
        temperature_at_step(0, thermal_parameters), (-1,)
    )
    ever_liquid = jnp.zeros((eta.shape[0],), dtype=bool)
    rows = []
    for step_start in range(0, N_STEPS, CHUNK):
        eta, temperature, ever_liquid = run_chunk(
            eta,
            temperature,
            ever_liquid,
            jnp.asarray(step_start, dtype=jnp.int32),
        )
        step = step_start + CHUNK
        if step % CHECK_INTERVAL != 0:
            continue
        eta_host, melted_host = jax.device_get((eta, ever_liquid))
        eta_host = np.asarray(eta_host)
        melted_host = np.asarray(melted_host, dtype=bool)
        q = np.sum(eta_host**2, axis=1)
        track_q = q[melted_host]
        rows.append(
            {
                "kinetic_scale": kinetic_scale,
                "ac_substeps": substeps,
                "m_g": m_g,
                "kappa_g": kappa_g,
                "step": step,
                "track_solid_fraction": float(
                    np.count_nonzero(track_q >= SOLID_Q_MIN)
                    / max(track_q.size, 1)
                ),
                "q_min": float(np.min(q)),
                "q_max": float(np.max(q)),
                "finite": bool(np.all(np.isfinite(eta_host))),
            }
        )

    shape = tuple(model.grid_shape)
    q_field = q.reshape(shape)
    melted_field = melted_host.reshape(shape)
    connectivity = _connectivity(q_field >= SOLID_Q_MIN, melted_field)
    final_fraction = rows[-1]["track_solid_fraction"]
    finite = all(row["finite"] for row in rows)
    q_bounded = bool(
        min(row["q_min"] for row in rows) >= -1e-5
        and max(row["q_max"] for row in rows) <= 1.0 + 1e-5
    )
    summary = {
        "kinetic_scale": kinetic_scale,
        "ac_substeps": substeps,
        "m_g": m_g,
        "kappa_g": kappa_g,
        "ever_liquid_cell_count": int(np.count_nonzero(melted_host)),
        "final_track_solid_fraction": final_fraction,
        "finite": finite,
        "q_bounded": q_bounded,
        "q_max": max(row["q_max"] for row in rows),
        "connected_track_fraction": connectivity[
            "connected_track_fraction"
        ],
    }
    summary["physical_gate_pass"] = bool(
        finite
        and q_bounded
        and final_fraction >= 0.5
        and summary["connected_track_fraction"] >= 0.99
    )
    return summary, rows


def _select(summaries):
    scale_summaries = []
    for scale in KINETIC_SCALES:
        by_substep = {
            row["ac_substeps"]: row
            for row in summaries
            if row["kinetic_scale"] == scale
        }
        reference = by_substep[12]
        converged = []
        for substeps in AC_SUBSTEPS:
            row = by_substep[substeps]
            row["solid_fraction_difference_from_12"] = abs(
                row["final_track_solid_fraction"]
                - reference["final_track_solid_fraction"]
            )
            row["connectivity_difference_from_12"] = abs(
                row["connected_track_fraction"]
                - reference["connected_track_fraction"]
            )
            row["converged_to_12"] = bool(
                row["solid_fraction_difference_from_12"] <= 0.02
                and row["connectivity_difference_from_12"] <= 0.01
            )
            if row["physical_gate_pass"] and row["converged_to_12"]:
                converged.append(substeps)
        eligible = bool(
            by_substep[8]["physical_gate_pass"]
            and by_substep[12]["physical_gate_pass"]
            and by_substep[8]["converged_to_12"]
        )
        scale_summaries.append(
            {
                "kinetic_scale": scale,
                "eligible": eligible,
                "minimum_converged_substeps": (
                    min(converged) if converged else None
                ),
            }
        )
    eligible = [row for row in scale_summaries if row["eligible"]]
    if not eligible:
        return scale_summaries, None, None
    selected = min(eligible, key=lambda row: row["kinetic_scale"])
    return (
        scale_summaries,
        selected["kinetic_scale"],
        selected["minimum_converged_substeps"],
    )


def run(out_dir, interface_width_um, radius_um):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    reports = out_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    problem = build_compact_sphere_case0_problem(
        n_steps=N_STEPS,
        chunk=CHUNK,
        proposal_density_m3=0.0,
        sphere_config=CompactSphereConfig(
            radius_um=radius_um,
            interface_width_um=interface_width_um,
        ),
    )
    started = time.perf_counter()
    m_g, kappa_g = compact_sphere_interface_parameters(interface_width_um)
    summaries = []
    history = []
    for scale in KINETIC_SCALES:
        for substeps in AC_SUBSTEPS:
            summary, rows = _run_one(
                problem,
                scale,
                substeps,
                interface_width_um,
                radius_um,
            )
            summaries.append(summary)
            history.extend(rows)
            print(json.dumps(summary), flush=True)
    scale_summaries, selected_scale, selected_substeps = _select(summaries)
    report = {
        "stage": "C",
        "model": "isotropic Case-0 without nucleation",
        "pass": selected_scale is not None and selected_substeps is not None,
        "selected_kinetic_scale": selected_scale,
        "selected_ac_substeps": selected_substeps,
        "interface_width_um": interface_width_um,
        "radius_um": radius_um,
        "m_g": m_g,
        "kappa_g": kappa_g,
        "summaries": summaries,
        "scale_summaries": scale_summaries,
        "n_steps": N_STEPS,
        "elapsed_seconds": time.perf_counter() - started,
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
    }
    _write_csv(reports / "kinetic_history.csv", history)
    _write_csv(reports / "kinetic_summaries.csv", summaries)
    (reports / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)
    if not report["pass"]:
        raise SystemExit(3)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--interface-width-um", type=float, required=True)
    parser.add_argument("--radius-um", type=float, required=True)
    arguments = parser.parse_args()
    run(
        arguments.out_dir,
        arguments.interface_width_um,
        arguments.radius_um,
    )


if __name__ == "__main__":
    main()
