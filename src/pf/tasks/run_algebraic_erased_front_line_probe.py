"""Run the liquid-memory line probe with temperature-only algebraic zeta."""
import argparse

from src.pf.tasks.run_independent_cet_probes import N_STEPS
from src.pf.tasks.run_liquid_memory_line_probe import FRAME_STRIDE, run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-steps", type=int, default=N_STEPS)
    parser.add_argument("--frame-stride", type=int, default=FRAME_STRIDE)
    arguments = parser.parse_args()
    run(
        arguments.out_dir,
        arguments.n_steps,
        arguments.frame_stride,
        zeta_feedback_gamma=1.0,
        dynamic_zeta=False,
    )


if __name__ == "__main__":
    main()
