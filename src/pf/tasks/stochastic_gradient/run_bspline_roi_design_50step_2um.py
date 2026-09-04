"""Run one formal 50-update, lr=0.1 B-spline ROI design at 2 um."""

from src.pf.tasks.stochastic_gradient import (
    run_bspline_roi_design_10step_2um as base,
)


N_UPDATES = 50
LEARNING_RATE = 0.1


def run(arguments):
    previous = (base.N_UPDATES, base.LEARNING_RATE)
    base.N_UPDATES = N_UPDATES
    base.LEARNING_RATE = LEARNING_RATE
    try:
        return base.run(arguments)
    finally:
        base.N_UPDATES, base.LEARNING_RATE = previous


def parse_args():
    return base.parse_args()


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
