"""Run the 2 um cosine-target power-MLP Joint-ST experiment."""

from src.pf.tasks.stochastic_gradient.run_hard_v2_mlp_time_control_50step_2um import (
    parse_cosine_target_args,
    run,
)


def main():
    arguments = parse_cosine_target_args(__doc__)
    run(
        arguments.initial_tesr,
        arguments.output_dir,
        target_archive=arguments.target_archive,
        learning_rate=0.05,
        backward_kind="triangular_joint",
        remat_mode="two_level",
        remat_chunk_steps=320,
        remat_inner_steps=32,
        remat_chunks_per_block=64,
        startup_only=arguments.startup_only,
    )


if __name__ == "__main__":
    main()
