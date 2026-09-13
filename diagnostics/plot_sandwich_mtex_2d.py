"""Render Sandwich MTEX exports with the shared local Python figure workflow."""
import argparse
from pathlib import Path

from diagnostics.plot_recover_mtex_2d import run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    run(args.output_dir, args.check_only)
