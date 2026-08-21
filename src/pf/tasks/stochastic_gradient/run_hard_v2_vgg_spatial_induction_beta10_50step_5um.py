"""Run Stage V2-4K with beta=10 and a fresh 50-update Adam state."""

from __future__ import annotations

import argparse


POC_N_STEPS = 14167
N_UPDATES = 50
LEARNING_RATE = 0.1
BOUNDARY_BETA = 10.0
SNAPSHOT_UPDATES = (0, 10, 20, 30, 40, 50)
EXPECTED_NORMALIZERS = (
    3.373704671859741,
    12.210241317749023,
    0.1514369457511844,
)
EXPECTED_Q0_GRADIENT = (-1.1464251279830933, 3.6544408798217773)
ARTIFACT_PREFIX = "vgg_spatial_induction_beta10_lr01_5um"
TASK_NAME = "Stage V2-4K beta=10 50-step hard morphology induction"


def run(output_dir, tesr_path, n_steps=POC_N_STEPS):
    from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
        run as run_spatial_induction,
    )

    return run_spatial_induction(
        output_dir,
        tesr_path,
        n_steps=n_steps,
        n_updates=N_UPDATES,
        learning_rate=LEARNING_RATE,
        artifact_prefix=ARTIFACT_PREFIX,
        task_name=TASK_NAME,
        snapshot_updates=SNAPSHOT_UPDATES,
        boundary_beta=BOUNDARY_BETA,
        expected_normalizers=EXPECTED_NORMALIZERS,
        expected_q0_gradient=EXPECTED_Q0_GRADIENT,
    )


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Run the beta=10 50-step hard-V2 morphology induction."
    )
    parser.add_argument("--tesr", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--n-steps", type=int, default=POC_N_STEPS)
    return parser.parse_args()


def main():
    arguments = _parse_args()
    run(arguments.output_dir, arguments.tesr, n_steps=arguments.n_steps)


if __name__ == "__main__":
    main()
