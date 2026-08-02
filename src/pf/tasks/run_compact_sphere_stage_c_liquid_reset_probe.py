"""Ablate finite liquid eta without changing the canonical Stage-C solver."""
import argparse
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
from src.pf.gaussian_nucleation.compact_sphere.integrator import (
    make_subcycled_ac_integrator,
)
from src.pf.tasks.run_compact_sphere_stage_c import (
    CHUNK,
    N_STEPS,
)
from src.pf.tasks.run_compact_sphere_stage_c_connectivity_probe import (
    AC_SUBSTEPS,
    INTERFACE_WIDTH_UM,
    KINETIC_SCALES,
    RADIUS_UM,
    SAMPLE_INTERVAL,
    _metrics,
    _write_csv,
)


def _run_case(problem, kinetic_scale):
    model = problem["config"]
    sphere = CompactSphereConfig(
        radius_um=RADIUS_UM,
        interface_width_um=INTERFACE_WIDTH_UM,
        ac_substeps=AC_SUBSTEPS,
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
            liquid = current >= model.nucleation.liquidus_temperature
            values = jnp.where(liquid[:, None], jnp.zeros_like(values), values)
            return (values, current, melted | liquid), None

        return jax.lax.scan(
            thermal_step,
            (eta, previous, ever_liquid),
            jnp.arange(CHUNK, dtype=jnp.int32),
        )[0]

    eta = problem["initial_eta"]
    previous = jnp.reshape(temperature_at_step(0, thermal), (-1,))
    ever_liquid = jnp.zeros((eta.shape[0],), dtype=bool)
    shape = tuple(model.grid_shape)
    spacing_um = tuple(1000.0 * float(value) for value in model.spacing)
    initial_orientation = problem["initial_orientation_indices"]
    rows = []
    final_fields = None
    for step_start in range(0, N_STEPS, CHUNK):
        eta, previous, ever_liquid = run_chunk(
            eta,
            previous,
            ever_liquid,
            jnp.asarray(step_start, dtype=jnp.int32),
        )
        step = step_start + CHUNK
        if step % SAMPLE_INTERVAL != 0:
            continue
        q_device = jnp.sum(eta**2, axis=1)
        dominant_device = jnp.argmax(eta, axis=1).astype(jnp.int16)
        q, dominant, melted = jax.device_get(
            (q_device, dominant_device, ever_liquid)
        )
        row, fields = _metrics(
            step,
            np.asarray(q),
            np.asarray(dominant),
            np.asarray(melted),
            initial_orientation,
            shape,
            spacing_um,
            model.num_orientations,
        )
        row["kinetic_scale"] = kinetic_scale
        rows.append(row)
        final_fields = (
            np.asarray(q, dtype=np.float32).reshape(shape),
            np.asarray(dominant, dtype=np.int16).reshape(shape),
            *fields,
        )
        print(json.dumps(row), flush=True)
    return rows, final_fields


def run(out_dir):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    reports = out_dir / "reports"
    numpy_dir = out_dir / "numpy"
    reports.mkdir(parents=True, exist_ok=True)
    numpy_dir.mkdir(parents=True, exist_ok=True)
    sphere = CompactSphereConfig(
        radius_um=RADIUS_UM,
        interface_width_um=INTERFACE_WIDTH_UM,
        ac_substeps=AC_SUBSTEPS,
    )
    problem = build_compact_sphere_case0_problem(
        n_steps=N_STEPS,
        chunk=CHUNK,
        proposal_density_m3=0.0,
        sphere_config=sphere,
    )
    started = time.perf_counter()
    all_rows = []
    summaries = []
    for kinetic_scale in KINETIC_SCALES:
        rows, final_fields = _run_case(problem, kinetic_scale)
        all_rows.extend(rows)
        final_row = rows[-1]
        first_disconnected = next(
            (
                row
                for row in rows
                if row["disconnected_track_cell_count"] > 0
            ),
            None,
        )
        summaries.append(
            {
                "kinetic_scale": kinetic_scale,
                "first_disconnected_step": first_disconnected["step"]
                if first_disconnected
                else -1,
                **{
                    key: value
                    for key, value in final_row.items()
                    if key not in ("step", "time_ms", "kinetic_scale")
                },
            }
        )
        q, dominant, solid, melted, connected, disconnected = final_fields
        np.savez_compressed(
            numpy_dir / f"liquid_reset_k{kinetic_scale:g}_fields.npz",
            q=q,
            dominant=dominant,
            ever_liquid=melted,
            connected=connected,
            disconnected=disconnected,
        )
    _write_csv(reports / "liquid_reset_timeline.csv", all_rows)
    m_g, kappa_g = compact_sphere_interface_parameters(INTERFACE_WIDTH_UM)
    report = {
        "diagnostic": "compact-sphere Stage-C exact-liquid reset ablation",
        "complete": True,
        "canonical_forward_modified": False,
        "ablation": (
            "After every canonical Allen-Cahn update, eta is set exactly to "
            "zero only where the current temperature is at or above Tl."
        ),
        "liquidus_temperature_K": problem[
            "config"
        ].nucleation.liquidus_temperature,
        "n_steps": N_STEPS,
        "sample_interval": SAMPLE_INTERVAL,
        "kinetic_scales": KINETIC_SCALES,
        "ac_substeps": AC_SUBSTEPS,
        "interface_width_um": INTERFACE_WIDTH_UM,
        "radius_um": RADIUS_UM,
        "m_g": m_g,
        "kappa_g": kappa_g,
        "summaries": summaries,
        "elapsed_seconds": time.perf_counter() - started,
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
    }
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
