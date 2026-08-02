"""Force both marginal R8/8 K sites through the complete Stage-D test."""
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
    run as run_stage_d,
)


RADIUS_UM = 8.0
INTERFACE_WIDTH_UM = 4.0
CRITICAL_UNDERCOOLING_K = 8.0
AC_SUBSTEPS = 4
NUM_SITES = 2


def run(out_dir):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    reports = out_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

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
    site_search = _select_site(
        problem,
        sphere,
        AC_SUBSTEPS,
        selection_kinetic_scale=4.0,
        critical_undercooling_K=CRITICAL_UNDERCOOLING_K,
        max_returned_candidates=NUM_SITES,
    )
    sites = site_search["ranked_candidates"]
    if len(sites) != NUM_SITES:
        raise RuntimeError(
            f"expected {NUM_SITES} marginal sites, found {len(sites)}"
        )
    (reports / "site_search.json").write_text(
        json.dumps(site_search, indent=2), encoding="utf-8"
    )

    site_summaries = []
    for rank, site in enumerate(sites, start=1):
        case_dir = out_dir / "cases" / f"site_{rank:02d}"
        stage_d = run_stage_d(
            case_dir,
            INTERFACE_WIDTH_UM,
            RADIUS_UM,
            AC_SUBSTEPS,
            site_override=site,
            critical_undercooling_K=CRITICAL_UNDERCOOLING_K,
            raise_on_fail=False,
            kinetic_scales=(4.0,),
        )
        site_summaries.append(
            {
                "rank": rank,
                "site": site,
                "stage_d_pass": bool(stage_d["pass"]),
                "stage_d_summaries": stage_d["summaries"],
                "stage_d_report": str(
                    case_dir / "reports" / "report.json"
                ),
            }
        )

    report = {
        "probe": "R8/8 K zero-buffer final Stage-D confirmation",
        "complete": True,
        "pass": any(row["stage_d_pass"] for row in site_summaries),
        "radius_um": RADIUS_UM,
        "interface_width_um": INTERFACE_WIDTH_UM,
        "critical_undercooling_K": CRITICAL_UNDERCOOLING_K,
        "ac_substeps": AC_SUBSTEPS,
        "sites": site_summaries,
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
