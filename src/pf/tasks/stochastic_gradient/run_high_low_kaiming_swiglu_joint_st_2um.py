"""Run the 2 um High-to-Low Target Kaiming-SwiGLU Joint-ST experiment."""

from src.pf.tasks.stochastic_gradient.run_hard_v2_mlp_time_control_50step_2um import (
    configure_global_fp32,
    parse_cosine_target_args,
    run,
)


def main():
    arguments = parse_cosine_target_args(__doc__)
    configure_global_fp32()
    from src.pf.tasks.stochastic_gradient import swiglu_time_control_2um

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
