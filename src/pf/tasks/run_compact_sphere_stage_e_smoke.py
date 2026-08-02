"""Run one full-horizon compact-sphere population smoke case."""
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
from src.pf.tasks.run_compact_sphere_stage_e import (
    CHUNK,
    N_STEPS,
    _run_one,
)


DENSITY_M3 = 7e13
SEED = 0
INTERFACE_WIDTH_UM = 4.0
RADIUS_UM = 8.0
KINETIC_SCALE = 4.0
AC_SUBSTEPS = 4


def run(out_dir):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    reports = out_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    sphere = CompactSphereConfig(
        radius_um=RADIUS_UM,
        interface_width_um=INTERFACE_WIDTH_UM,
        ac_substeps=AC_SUBSTEPS,
    )
    m_g, kappa_g = compact_sphere_interface_parameters(INTERFACE_WIDTH_UM)
    parameters = CompactSphereParameters(
        m_g=m_g,
        kappa_g=kappa_g,
        kinetic_scale=KINETIC_SCALE,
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
        reports,
        DENSITY_M3,
        SEED,
        sphere,
        parameters,
        np.asarray(control_eta),
        n_steps=N_STEPS,
        chunk=CHUNK,
        save_fields=False,
    )
    smoke_pass = bool(
        row["accepted_count"] > 0
        and row["fired_site_count"] > 0
        and row["finite"]
        and row["q_max"] <= 1.0 + 1e-5
        and row["final_track_solid_fraction"] >= 0.5
        and row["equiaxed_track_fraction"] > 0.0
        and row["columnar_track_fraction"] > 0.0
        and row["equiaxed_columnar_contact_count"] > 0
        and row["maximum_first_batch_liquid_fraction"] <= 0.25
        and row["event_temperature_std_retention"] >= 0.5
    )
    report = {
        "probe": "compact-sphere Stage-E full-horizon population smoke",
        "complete": True,
        "pass": smoke_pass,
        "full_stage_e_gate_pass": bool(row["pass"]),
        "row": row,
        "interface_width_um": INTERFACE_WIDTH_UM,
        "radius_um": RADIUS_UM,
        "kinetic_scale": KINETIC_SCALE,
        "ac_substeps": AC_SUBSTEPS,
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
    run(parser.parse_args().out_dir)


if __name__ == "__main__":
    main()
