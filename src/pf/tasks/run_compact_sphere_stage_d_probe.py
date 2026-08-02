"""Trace one Stage-D sphere from implantation through disappearance."""
import argparse
import csv
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.ambbench_case0 import (
    build_compact_sphere_case0_problem,
)
from src.pf.gaussian_nucleation.compact_sphere.config import (
    CompactSphereConfig,
    CompactSphereParameters,
    compact_sphere_interface_parameters,
)
from src.pf.gaussian_nucleation.compact_sphere.solver import (
    make_compact_sphere_stepper,
)
from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    build_compact_sphere_stencil,
)
from src.pf.tasks.run_compact_sphere_stage_d import (
    CHUNK,
    N_STEPS,
    SOLID_Q_MIN,
    _select_site,
    _single_site_bank,
    _threshold_uniform,
)


METRIC_NAMES = (
    "event",
    "fired",
    "captured",
    "core_temperature_K",
    "core_q_before",
    "core_q_after",
    "writable_support_cells",
    "support_q_before_min",
    "support_q_before_mean",
    "support_q_before_max",
    "support_visible_cells",
    "support_new_orientation_mass",
)


def _timeline_rows(metrics):
    rows = []
    previous_visible = None
    previous_fired = None
    previous_captured = None
    for index, values in enumerate(metrics):
        step = index + 1
        visible = int(values[10])
        fired = bool(values[1])
        captured = bool(values[2])
        keep = (
            step == 1
            or step % CHUNK == 0
            or bool(values[0])
            or visible != previous_visible
            or fired != previous_fired
            or captured != previous_captured
        )
        if keep:
            row = {"step": step}
            for name, value in zip(METRIC_NAMES, values):
                if name in ("event", "fired", "captured"):
                    row[name] = bool(value)
                elif name in (
                    "writable_support_cells",
                    "support_visible_cells",
                ):
                    row[name] = int(value)
                else:
                    row[name] = float(value)
            rows.append(row)
        previous_visible = visible
        previous_fired = fired
        previous_captured = captured
    return rows


def run(
    out_dir,
    kinetic_scale=5.0,
    radius_um=5.0,
    interface_width_um=4.0,
    ac_substeps=4,
    temperature_at_step_factory=None,
    fixed_site=None,
    thermal_probe_label="legacy_rectangular_50",
):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    reports = out_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)

    sphere = CompactSphereConfig(
        radius_um=radius_um,
        interface_width_um=interface_width_um,
        ac_substeps=ac_substeps,
    )
    problem = build_compact_sphere_case0_problem(
        n_steps=N_STEPS,
        chunk=CHUNK,
        proposal_density_m3=0.0,
        sphere_config=sphere,
    )
    if temperature_at_step_factory is not None:
        problem["temperature_at_step"] = temperature_at_step_factory(
            problem["centroids"]
        )
    site = (
        _select_site(problem, sphere, sphere.ac_substeps)
        if fixed_site is None
        else fixed_site
    )
    uniform = _threshold_uniform(12.0, 6.0, 12.0)
    bank = _single_site_bank(
        site["linear_index"], site["orientation"], uniform
    )
    stencil = build_compact_sphere_stencil(
        problem["config"], bank, sphere
    )
    support_indices = stencil.target_cell_indices[0][
        stencil.target_valid[0]
    ]
    support_count = int(support_indices.shape[0])
    core_index = jnp.asarray(site["linear_index"], dtype=jnp.int32)
    orientation = jnp.asarray(site["orientation"], dtype=jnp.int32)
    m_g, kappa_g = compact_sphere_interface_parameters(interface_width_um)
    parameters = CompactSphereParameters(
        m_g=m_g,
        kappa_g=kappa_g,
        kinetic_scale=kinetic_scale,
        anisotropy_epsilon=0.0,
    )
    initialize, step = make_compact_sphere_stepper(
        problem["config"], bank, sphere
    )
    temperature_at_step = problem["temperature_at_step"]
    thermal = problem["thermal_parameters"]

    @jax.jit
    def run_chunk(state, step_start):
        def thermal_step(values, offset):
            current_step = step_start + offset + 1
            temperature = temperature_at_step(current_step, thermal)
            values, diagnostic = step(values, temperature, parameters)
            q_before = diagnostic.threshold.q
            q_after = diagnostic.implantation.q_after
            support_q_before = q_before[support_indices]
            support_eta = values.eta[support_indices]
            support_q_after = q_after[support_indices]
            support_dominant = jnp.argmax(support_eta, axis=1)
            metrics = jnp.stack(
                (
                    jnp.any(diagnostic.threshold.event_hard),
                    jnp.any(values.hard.fired),
                    jnp.any(values.hard.captured),
                    jnp.reshape(temperature, (-1,))[core_index],
                    q_before[core_index],
                    q_after[core_index],
                    jnp.sum(
                        diagnostic.implantation.write_hard[
                            support_indices
                        ]
                    ),
                    jnp.min(support_q_before),
                    jnp.mean(support_q_before),
                    jnp.max(support_q_before),
                    jnp.sum(
                        (support_q_after >= SOLID_Q_MIN)
                        & (support_dominant == orientation)
                    ),
                    jnp.sum(support_eta[:, orientation] ** 2),
                )
            )
            return values, metrics

        return jax.lax.scan(
            thermal_step,
            state,
            jnp.arange(CHUNK, dtype=jnp.int32),
        )

    initial_temperature = temperature_at_step(0, thermal)
    state = initialize(problem["initial_eta"], initial_temperature)
    chunks = []
    started = time.perf_counter()
    for step_start in range(0, N_STEPS, CHUNK):
        state, metrics = run_chunk(
            state, jnp.asarray(step_start, dtype=jnp.int32)
        )
        chunks.append(np.asarray(jax.device_get(metrics)))
    metrics = np.concatenate(chunks, axis=0)
    rows = _timeline_rows(metrics)

    event_indices = np.flatnonzero(metrics[:, 0].astype(bool))
    event_step = int(event_indices[0] + 1) if event_indices.size else -1
    visible = metrics[:, 10].astype(int)
    event_start = event_step - 1
    visible_after_event = (
        np.flatnonzero(visible[event_start:] > 0) + event_start + 1
        if event_step >= 0
        else np.asarray([], dtype=int)
    )
    event_values = metrics[event_step - 1] if event_step >= 0 else None
    report = {
        "stage": "D diagnostic",
        "kinetic_scale": kinetic_scale,
        "radius_um": radius_um,
        "interface_width_um": interface_width_um,
        "ac_substeps": ac_substeps,
        "thermal_probe_label": thermal_probe_label,
        "m_g": m_g,
        "kappa_g": kappa_g,
        "site": site,
        "support_cell_count": support_count,
        "event_step": event_step,
        "event": (
            {
                name: (
                    bool(value)
                    if name in ("event", "fired", "captured")
                    else int(value)
                    if name in (
                        "writable_support_cells",
                        "support_visible_cells",
                    )
                    else float(value)
                )
                for name, value in zip(METRIC_NAMES, event_values)
            }
            if event_values is not None
            else None
        ),
        "maximum_support_visible_cells": int(np.max(visible)),
        "maximum_support_visible_fraction": float(
            np.max(visible) / support_count
        ),
        "last_step_with_visible_support": (
            int(visible_after_event[-1]) if visible_after_event.size else -1
        ),
        "final_support_visible_cells": int(visible[-1]),
        "final_core_q": float(metrics[-1, 5]),
        "final_fired": bool(metrics[-1, 1]),
        "final_captured": bool(metrics[-1, 2]),
        "elapsed_seconds": time.perf_counter() - started,
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
    }
    (reports / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    with (reports / "timeline.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--kinetic-scale", type=float, default=5.0)
    parser.add_argument("--radius-um", type=float, default=5.0)
    parser.add_argument("--interface-width-um", type=float, default=4.0)
    parser.add_argument("--ac-substeps", type=int, default=4)
    arguments = parser.parse_args()
    run(
        arguments.out_dir,
        arguments.kinetic_scale,
        arguments.radius_um,
        arguments.interface_width_um,
        arguments.ac_substeps,
    )


if __name__ == "__main__":
    main()
