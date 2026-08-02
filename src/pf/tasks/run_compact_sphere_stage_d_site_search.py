"""Search the full Case-0 trajectory for a synchronously writable sphere."""
import argparse
import json
from pathlib import Path
import time

import jax

from src.pf.gaussian_nucleation.compact_sphere.ambbench_case0 import (
    build_compact_sphere_case0_problem,
)
from src.pf.gaussian_nucleation.compact_sphere.config import (
    CompactSphereConfig,
)
from src.pf.tasks.run_compact_sphere_stage_d import (
    CHUNK,
    N_STEPS,
    _select_site,
)


def run(out_dir, radius_um=5.0, interface_width_um=4.0, ac_substeps=4):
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
    started = time.perf_counter()
    site = _select_site(problem, sphere, ac_substeps)
    report = {
        "probe": "Stage-D full-trajectory synchronous site search",
        "radius_um": radius_um,
        "interface_width_um": interface_width_um,
        "ac_substeps": ac_substeps,
        "site": site,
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
    parser.add_argument("--radius-um", type=float, default=5.0)
    parser.add_argument("--interface-width-um", type=float, default=4.0)
    parser.add_argument("--ac-substeps", type=int, default=4)
    arguments = parser.parse_args()
    run(
        arguments.out_dir,
        arguments.radius_um,
        arguments.interface_width_um,
        arguments.ac_substeps,
    )


if __name__ == "__main__":
    main()
