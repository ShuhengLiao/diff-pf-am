"""Shared preparation for the two SHSH design stages."""

from typing import NamedTuple

import jax
import numpy as onp

from src.pf.shsh_design import config
from src.pf.shsh_design.descriptors import aggregate_xz_descriptors
from src.pf.shsh_design.problem import build_forward_problem, target_melt_roi


class PreparedTarget(NamedTuple):
    problem: object
    eta: jax.Array
    descriptor: object
    roi: tuple
    melted: onp.ndarray


def prepare_target():
    problem = build_forward_problem(1)
    print(
        f"target forward: {config.NX}x{config.NY}x{config.NZ}, "
        f"{config.NUM_STEPS} steps",
        flush=True,
    )
    eta = jax.jit(problem.simulate)(problem.ground_truth_power)
    eta.block_until_ready()
    roi, melted = target_melt_roi(problem)
    shape = (
        config.NZ,
        config.NY,
        config.NX,
        config.NUM_ORIENTATIONS,
    )
    descriptor = jax.jit(
        lambda value: aggregate_xz_descriptors(
            value, problem.basis, shape, roi
        )
    )(eta)
    jax.block_until_ready(descriptor)
    print(
        f"fixed target ROI z=[{roi[0]},{roi[1]}) "
        f"x=[{roi[2]},{roi[3]}), "
        f"melted_cells={int(melted.sum())}",
        flush=True,
    )
    return PreparedTarget(
        problem=problem,
        eta=eta,
        descriptor=descriptor,
        roi=roi,
        melted=melted,
    )
