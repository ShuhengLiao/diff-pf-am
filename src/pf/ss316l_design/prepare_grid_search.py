"""Prepare thermal masks and the common ROI for the phase-two grid."""
import argparse

from src.pf.ss316l_design.grid_config import POWERS_W, VELOCITIES_MM_PER_S
from src.pf.ss316l_design.grid_workflow import create_result_root, prepare_grid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir")
    parser.add_argument("--grid", choices=("full", "reduced"), default="full")
    parser.add_argument("--powers", nargs="+", type=float, default=POWERS_W)
    parser.add_argument("--velocities", nargs="+", type=float, default=VELOCITIES_MM_PER_S)
    args = parser.parse_args()
    output_dir = args.output_dir or create_result_root()
    manifest = prepare_grid(
        output_dir,
        powers=args.powers,
        velocities=args.velocities,
        grid=args.grid,
    )
    print(f"output_dir={output_dir}")
    print(f"case_count={len(manifest['cases'])}")
    print(f"common_core_cell_count={manifest['common_core_cell_count']}")


if __name__ == "__main__":
    main()
