"""Run the fixed-lr Stage V2-4H 100-update morphology induction study."""

from __future__ import annotations

import argparse

POC_N_STEPS = 14167
N_UPDATES = 100
LEARNING_RATE = 0.1
SNAPSHOT_UPDATES = (0, 20, 50, 100)
ARTIFACT_PREFIX = "vgg_spatial_induction_lr01_5um"
TASK_NAME = "Stage V2-4H Adam lr=0.1 100-step spatial VGG induction"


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
    )


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Run the 100-step lr=0.1 hard-V2 morphology induction study."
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
