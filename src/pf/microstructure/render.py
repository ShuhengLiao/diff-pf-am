"""Edge-centered rendering without normal-direction boundary thickening."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from src.pf.microstructure.edge_fields import EdgeFields2D


class EdgeRender(NamedTuple):
    vertical: jax.Array
    horizontal: jax.Array
    union: jax.Array


def render_edge_channels(edge_axis1, edge_axis0):
    """Render vertical/horizontal face fields on a doubled-resolution grid."""
    edge_axis1 = jnp.asarray(edge_axis1)
    edge_axis0 = jnp.asarray(edge_axis0)
    n0 = edge_axis1.shape[0]
    n1 = edge_axis0.shape[1]
    if edge_axis1.shape != (n0, n1 - 1):
        raise ValueError(
            f"edge_axis1 shape {edge_axis1.shape} is incompatible with "
            f"edge_axis0 shape {edge_axis0.shape}"
        )
    if edge_axis0.shape != (n0 - 1, n1):
        raise ValueError(
            f"edge_axis0 shape {edge_axis0.shape} is incompatible with "
            f"edge_axis1 shape {edge_axis1.shape}"
        )
    target_n0 = 2 * n0 + 1
    target_n1 = 2 * n1 + 1

    vertical_samples = jnp.zeros((target_n0, n1 - 1), edge_axis1.dtype)
    vertical_samples = vertical_samples.at[1 : 2 * n0 : 2].set(edge_axis1)
    if n0 > 1:
        vertical_samples = vertical_samples.at[2 : 2 * n0 - 1 : 2].set(
            0.5 * (edge_axis1[:-1] + edge_axis1[1:])
        )
    vertical_samples = vertical_samples.at[0].set(edge_axis1[0])
    vertical_samples = vertical_samples.at[-1].set(edge_axis1[-1])
    vertical = jnp.zeros((target_n0, target_n1), edge_axis1.dtype)
    vertical = vertical.at[:, 2 : 2 * n1 : 2].set(vertical_samples)

    horizontal_samples = jnp.zeros((n0 - 1, target_n1), edge_axis0.dtype)
    horizontal_samples = horizontal_samples.at[:, 1 : 2 * n1 : 2].set(
        edge_axis0
    )
    if n1 > 1:
        horizontal_samples = horizontal_samples.at[:, 2 : 2 * n1 - 1 : 2].set(
            0.5 * (edge_axis0[:, :-1] + edge_axis0[:, 1:])
        )
    horizontal_samples = horizontal_samples.at[:, 0].set(edge_axis0[:, 0])
    horizontal_samples = horizontal_samples.at[:, -1].set(edge_axis0[:, -1])
    horizontal = jnp.zeros((target_n0, target_n1), edge_axis0.dtype)
    horizontal = horizontal.at[2 : 2 * n0 : 2].set(horizontal_samples)
    union = vertical + horizontal - vertical * horizontal
    return EdgeRender(vertical=vertical, horizontal=horizontal, union=union)


def render_edge_fields(fields: EdgeFields2D):
    return render_edge_channels(fields.edge_axis1, fields.edge_axis0)


def _expand_midpoints(values, axis):
    values = jnp.asarray(values)
    old = values.shape[axis]
    shape = list(values.shape)
    shape[axis] = 2 * old + 1
    result = jnp.zeros(shape, dtype=values.dtype)
    odd = [slice(None)] * values.ndim
    odd[axis] = slice(1, 2 * old, 2)
    result = result.at[tuple(odd)].set(values)
    if old > 1:
        even = [slice(None)] * values.ndim
        even[axis] = slice(2, 2 * old - 1, 2)
        low = [slice(None)] * values.ndim
        high = [slice(None)] * values.ndim
        low[axis] = slice(0, old - 1)
        high[axis] = slice(1, old)
        result = result.at[tuple(even)].set(
            0.5 * (values[tuple(low)] + values[tuple(high)])
        )
    first = [slice(None)] * values.ndim
    last = [slice(None)] * values.ndim
    source_first = [slice(None)] * values.ndim
    source_last = [slice(None)] * values.ndim
    first[axis] = 0
    last[axis] = -1
    source_first[axis] = 0
    source_last[axis] = -1
    result = result.at[tuple(first)].set(values[tuple(source_first)])
    result = result.at[tuple(last)].set(values[tuple(source_last)])
    return result


def render_cell_field(values):
    """Interpolate cell-centered values onto the edge-centered observation grid."""
    values = jnp.asarray(values)
    if values.ndim != 2:
        raise ValueError("cell field must be two-dimensional")
    return _expand_midpoints(_expand_midpoints(values, 0), 1)


def rendered_spacing(cell_spacing):
    if len(cell_spacing) != 2 or any(float(value) <= 0.0 for value in cell_spacing):
        raise ValueError("cell_spacing must contain two positive values")
    return tuple(float(value) / 2.0 for value in cell_spacing)
