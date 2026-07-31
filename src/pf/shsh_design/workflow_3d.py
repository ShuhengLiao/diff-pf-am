"""Target preparation for three-orthogonal-plane SHSH inversion."""

from typing import NamedTuple

import jax

from src.pf.shsh_design import config
from src.pf.shsh_design.descriptors_3d import (
    aggregate_orthogonal_descriptors,
    make_slice_indices,
)
from src.pf.shsh_design.workflow import prepare_target


class PreparedTarget3D(NamedTuple):
    problem: object
    eta: jax.Array
    descriptor: object
    roi: tuple
    melted: object
    slice_indices: object


def prepare_target_3d(full_slices=False):
    target = prepare_target()
    shape = (
        config.NZ,
        config.NY,
        config.NX,
        config.NUM_ORIENTATIONS,
    )
    slice_indices = make_slice_indices(
        shape,
        target.roi,
        full=full_slices,
    )
    descriptor = jax.jit(
        lambda value: aggregate_orthogonal_descriptors(
            value,
            target.problem.basis,
            shape,
            target.roi,
            slice_indices,
        )
    )(target.eta)
    jax.block_until_ready(descriptor)
    print(
        "three-plane sections: "
        f"xz={len(slice_indices.xz)} "
        f"yz={len(slice_indices.yz)} "
        f"xy={len(slice_indices.xy)}",
        flush=True,
    )
    return PreparedTarget3D(
        problem=target.problem,
        eta=target.eta,
        descriptor=descriptor,
        roi=target.roi,
        melted=target.melted,
        slice_indices=slice_indices,
    )
