"""Run formal Stage D from a completed synchronous site-search report."""
import argparse
import json
from pathlib import Path

from src.pf.tasks.run_compact_sphere_stage_d import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--site-search-report", type=Path, required=True)
    parser.add_argument("--interface-width-um", type=float, required=True)
    parser.add_argument("--radius-um", type=float, required=True)
    parser.add_argument("--ac-substeps", type=int, required=True)
    arguments = parser.parse_args()
    search = json.loads(
        arguments.site_search_report.read_text(encoding="utf-8")
    )
    run(
        arguments.out_dir,
        arguments.interface_width_um,
        arguments.radius_um,
        arguments.ac_substeps,
        site_override=search["site"],
    )


if __name__ == "__main__":
    main()
