"""Run the 2 um High-to-Low Kaiming-SwiGLU Event-Only experiment."""

import argparse
from pathlib import Path

from src.pf.tasks.stochastic_gradient import (
    run_hard_v2_mlp_time_control_50step_2um as common,
)


N_UPDATES = 10


def parse_args(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--initial-tesr", required=True, type=Path)
    parser.add_argument("--target-archive", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--learning-rate", required=True, type=float, choices=(0.01, 0.1)
    )
    parser.add_argument("--startup-only", action="store_true")
    return parser.parse_args()


def main():
    arguments = parse_args(__doc__)
    common.configure_global_fp32()
    from src.pf.tasks.stochastic_gradient import swiglu_time_control_2um

    common.N_UPDATES = N_UPDATES
    common.run(
        arguments.initial_tesr,
        arguments.output_dir,
        target_archive=arguments.target_archive,
        learning_rate=arguments.learning_rate,
        backward_kind="time_only",
        remat_mode="two_level",
        remat_chunk_steps=320,
        remat_inner_steps=32,
        remat_chunks_per_block=64,
        startup_only=arguments.startup_only,
        controller_module=swiglu_time_control_2um,
        target_process_description=(
            "P(tau)=500 W for tau<0.5, 100 W otherwise; v=700 mm/s"
        ),
        normalizer_source_description=(
            "frozen_high_low_target_scalar_190W_700mmps_reference"
        ),
    )


if __name__ == "__main__":
    main()
