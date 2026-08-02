"""Run one full-horizon compact-sphere case for CET visualization."""
import argparse
import json
from pathlib import Path
import time

import jax
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.ambbench_case0 import (
    build_compact_sphere_case0_problem,
)
from src.pf.gaussian_nucleation.compact_sphere.config import (
    CompactSphereConfig,
    CompactSphereParameters,
    compact_sphere_interface_parameters,
)
from src.pf.tasks.run_compact_sphere_stage_d import _run_control
from src.pf.tasks.run_compact_sphere_stage_e import _run_one


N_STEPS = 10000
CHUNK = 50


def run(
    out_dir,
    proposal_density_m3=1.0e14,
    bank_seed=0,
    radius_um=8.0,
    interface_width_um=4.0,
    kinetic_scale=4.0,
    ac_substeps=4,
):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    reports = out_dir / "reports"
    numpy_dir = out_dir / "numpy"
    reports.mkdir(parents=True, exist_ok=True)
    numpy_dir.mkdir(parents=True, exist_ok=True)

    sphere = CompactSphereConfig(
        radius_um=radius_um,
        interface_width_um=interface_width_um,
        ac_substeps=ac_substeps,
    )
    m_g, kappa_g = compact_sphere_interface_parameters(interface_width_um)
    parameters = CompactSphereParameters(
        m_g=m_g,
        kappa_g=kappa_g,
        kinetic_scale=kinetic_scale,
        anisotropy_epsilon=0.0,
    )
    control_problem = build_compact_sphere_case0_problem(
        n_steps=N_STEPS,
        chunk=CHUNK,
        proposal_density_m3=0.0,
        sphere_config=sphere,
    )
    started = time.perf_counter()
    control_eta, _ = _run_control(control_problem, sphere, parameters)
    row = _run_one(
        numpy_dir,
        proposal_density_m3,
        bank_seed,
        sphere,
        parameters,
        np.asarray(control_eta),
        n_steps=N_STEPS,
        chunk=CHUNK,
        save_fields=True,
    )
    config = control_problem["config"]
    report = {
        "task": "compact-sphere CET visualization case",
        "complete": True,
        "row": row,
        "grid_shape_zyx": [int(value) for value in config.grid_shape],
        "grid_spacing_um_zyx": [
            float(value) * 1000.0 for value in config.spacing[::-1]
        ],
        "n_steps": N_STEPS,
        "chunk": CHUNK,
        "radius_um": radius_um,
        "interface_width_um": interface_width_um,
        "kinetic_scale": kinetic_scale,
        "ac_substeps": ac_substeps,
        "mean_undercooling_K": parameters.mean_undercooling_K,
        "std_undercooling_K": parameters.std_undercooling_K,
        "m_g": m_g,
        "kappa_g": kappa_g,
        "elapsed_seconds": time.perf_counter() - started,
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
    }
    report_path = reports / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--proposal-density-m3", type=float, default=1.0e14)
    parser.add_argument("--bank-seed", type=int, default=0)
    parser.add_argument("--radius-um", type=float, default=8.0)
    parser.add_argument("--interface-width-um", type=float, default=4.0)
    parser.add_argument("--kinetic-scale", type=float, default=4.0)
    parser.add_argument("--ac-substeps", type=int, default=4)
    arguments = parser.parse_args()
    run(**vars(arguments))


if __name__ == "__main__":
    main()
