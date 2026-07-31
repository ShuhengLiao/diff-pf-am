"""Export the compact target orientation volume without plotting remotely."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.shsh_design import config
from src.pf.shsh_design.descriptors_3d import make_slice_indices
from src.pf.shsh_design.problem import build_forward_problem, target_melt_roi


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
    eta_grid = eta.reshape(
        config.NZ,
        config.NY,
        config.NX,
        config.NUM_ORIENTATIONS,
    )
    orientation_ids = jnp.argmax(eta_grid, axis=-1)

    shape = (
        config.NZ,
        config.NY,
        config.NX,
        config.NUM_ORIENTATIONS,
    )
    descriptor_indices = make_slice_indices(shape, roi, full=False)
    z_start, _, x_start, _ = roi
    xz_display_indices = np.arange(0, config.NY, 2, dtype=np.int32)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        orientation_ids=np.asarray(orientation_ids, dtype=np.int16),
        quaternions=problem.quaternions,
        roi_zx=np.asarray(roi, dtype=np.int32),
        grid_xyz=np.asarray(
            (config.NX, config.NY, config.NZ),
            dtype=np.int32,
        ),
        xz_display_y_indices=xz_display_indices,
        yz_descriptor_x_indices=np.asarray(
            descriptor_indices.yz,
            dtype=np.int32,
        )
        + x_start,
        xy_descriptor_z_indices=np.asarray(
            descriptor_indices.xy,
            dtype=np.int32,
        )
        + z_start,
    )
    print(f"saved target orientation volume to {output_path.resolve()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_path", type=Path)
    options = parser.parse_args()
    export(options.output_path)


if __name__ == "__main__":
    main()
