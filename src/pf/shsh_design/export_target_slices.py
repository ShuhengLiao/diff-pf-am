"""Export compact target x-z slices without plotting on the remote host."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.shsh_design import config
from src.pf.shsh_design.problem import build_forward_problem, target_melt_roi


TARGET_Y_INDICES = tuple(range(0, config.NY, 2))


def export(output_path):
    problem = build_forward_problem(1)
    print(
        f"target forward: {config.NX}x{config.NY}x{config.NZ}, "
        f"{config.NUM_STEPS} steps",
        flush=True,
    )
    eta = jax.jit(problem.simulate)(problem.ground_truth_power)
    eta.block_until_ready()
    roi, _ = target_melt_roi(problem)
    z_start, z_stop, x_start, x_stop = roi

    eta_grid = eta.reshape(
        config.NZ,
        config.NY,
        config.NX,
        config.NUM_ORIENTATIONS,
    )
    y_indices = jnp.asarray(TARGET_Y_INDICES)
    selected = jnp.moveaxis(
        eta_grid[z_start:z_stop, y_indices, x_start:x_stop, :],
        1,
        0,
    )
    orientation_ids = jnp.argmax(selected, axis=-1)
    phase_strength = jnp.sum(selected**2, axis=-1)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        orientation_ids=np.asarray(orientation_ids),
        phase_strength=np.asarray(phase_strength),
        y_indices=np.asarray(TARGET_Y_INDICES),
        quaternions=problem.quaternions,
        roi_zx=np.asarray(roi),
        grid_xyz=np.asarray((config.NX, config.NY, config.NZ)),
    )
    print(
        f"saved {len(TARGET_Y_INDICES)} target slices "
        f"with ROI {z_stop - z_start}x{x_stop - x_start} "
        f"to {output_path.resolve()}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_path", type=Path)
    options = parser.parse_args()
    export(options.output_path)


if __name__ == "__main__":
    main()
