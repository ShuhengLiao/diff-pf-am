"""Render a completed 50-update B-spline ROI design without simulation."""

import argparse
from pathlib import Path

from src.pf.tasks.stochastic_gradient import (
    plot_bspline_roi_design_10step_2um as base,
)
from src.pf.tasks.stochastic_gradient import (
    run_bspline_roi_design_10step_2um as design,
)


N_UPDATES = 50


def render_all(output_dir):
    previous = design.N_UPDATES
    design.N_UPDATES = N_UPDATES
    try:
        return base.render_all(output_dir)
    finally:
        design.N_UPDATES = previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    arguments = parser.parse_args()
    render_all(arguments.output_dir)


if __name__ == "__main__":
    main()
