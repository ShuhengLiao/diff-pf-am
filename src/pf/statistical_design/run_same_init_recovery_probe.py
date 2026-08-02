"""Run one corrected eight-control same-init recovery initialization."""

import argparse
from datetime import datetime
from pathlib import Path

import jax
import jax.numpy as jnp

from src.pf.shsh_design import config
from src.pf.statistical_design.config import SAME_INIT_ITERATIONS
from src.pf.statistical_design.problem import (
    initialize_power_controls,
    power_control_values,
    target_power_control_values,
)
from src.pf.statistical_design.run_same_init import run


def _time_grid():
    return jnp.arange(config.NUM_STEPS + 1, dtype=jnp.float32) * config.DT


def initial_controls(initialization):
    if initialization == "cold":
        return power_control_values(
            initialize_power_controls(jax.random.PRNGKey(0))
        )
    if initialization == "near-target":
        target = target_power_control_values(_time_grid())
        noise = jax.random.normal(jax.random.PRNGKey(17), target.shape)
        noise = 10.0 * noise / jnp.sqrt(jnp.mean(jnp.square(noise)))
        return jnp.clip(target + noise, config.POWER_MIN + 0.5, config.POWER_MAX - 0.5)
    raise ValueError("initialization must be 'cold' or 'near-target'")


def default_output_directory(initialization):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return (
        Path("data/local_results")
        / f"{stamp}_same_init_8active_{initialization.replace('-', '_')}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--initialization", choices=("near-target", "cold"), required=True
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--iterations", type=int, default=SAME_INIT_ITERATIONS)
    arguments = parser.parse_args()
    controls = initial_controls(arguments.initialization)
    output = run(
        arguments.output or default_output_directory(arguments.initialization),
        iterations=arguments.iterations,
        initial_control_values=controls,
        initialization_name=arguments.initialization,
        stage_name=f"same_init_8active_{arguments.initialization.replace('-', '_')}",
    )
    print(f"Same-init recovery probe artifacts: {output}")


if __name__ == "__main__":
    main()
