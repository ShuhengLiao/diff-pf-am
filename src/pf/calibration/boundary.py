"""Differentiable grain-boundary maps from phase-field orientation variables."""
import jax
import jax.numpy as np


TWO_SIDED_RENDERER = "two_sided"
EDGE_CENTERED_RENDERER = "edge_centered"
BOUNDARY_RENDERERS = (TWO_SIDED_RENDERER, EDGE_CENTERED_RENDERER)


def image_st(hard_boundary, soft_boundary):
    """Use a hard boundary image in forward mode and the soft-image VJP."""
    return soft_boundary + jax.lax.stop_gradient(hard_boundary - soft_boundary)


def _eta_xslice(eta, x_slice=50, shape=(100, 100, 100, 30)):
    arr = np.asarray(eta)
    if arr.ndim == 3:
        return arr
    if arr.ndim == 4:
        return arr[:, :, x_slice, :]
    return arr.reshape(shape)[:, :, x_slice, :]


def orientation_probs_from_eta_xslice(
    eta,
    beta=100.0,
    mode="softmax",
    x_slice=50,
    shape=(100, 100, 100, 30),
    eps=1e-3,
):
    """Convert eta on one y-z slice to orientation probabilities."""
    values = _eta_xslice(eta, x_slice=x_slice, shape=shape)
    if mode == "softmax":
        norm = np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), eps)
        return jax.nn.softmax(beta * values / norm, axis=-1)
    if mode == "eta2":
        squares = values**2
        return squares / np.maximum(np.sum(squares, axis=-1, keepdims=True), eps)
    raise ValueError(f"unknown probability mode {mode!r}")


def boundary_from_edges(edge_y, edge_z):
    """Place each edge strength on both adjacent pixels."""
    nz = edge_z.shape[0] + 1
    ny = edge_y.shape[1] + 1
    zero_col = np.zeros((nz, 1), dtype=edge_y.dtype)
    zero_row = np.zeros((1, ny), dtype=edge_z.dtype)
    y_left = np.concatenate([edge_y, zero_col], axis=1)
    y_right = np.concatenate([zero_col, edge_y], axis=1)
    z_up = np.concatenate([edge_z, zero_row], axis=0)
    z_down = np.concatenate([zero_row, edge_z], axis=0)
    return np.maximum(np.maximum(y_left, y_right), np.maximum(z_up, z_down))


def edge_centered_boundary_from_edges(edge_y, edge_z):
    """Place edge strengths at cell faces on a doubled-resolution grid."""
    nz = edge_y.shape[0]
    ny = edge_z.shape[1]
    if edge_y.shape != (nz, ny - 1):
        raise ValueError(
            f"edge_y shape {edge_y.shape} is incompatible with edge_z shape "
            f"{edge_z.shape}"
        )
    if edge_z.shape != (nz - 1, ny):
        raise ValueError(
            f"edge_z shape {edge_z.shape} is incompatible with edge_y shape "
            f"{edge_y.shape}"
        )

    target_nz = 2 * nz + 1
    target_ny = 2 * ny + 1

    vertical_samples = np.zeros((target_nz, ny - 1), dtype=edge_y.dtype)
    vertical_samples = vertical_samples.at[1 : 2 * nz : 2, :].set(edge_y)
    if nz > 1:
        vertical_samples = vertical_samples.at[2 : 2 * nz - 1 : 2, :].set(
            0.5 * (edge_y[:-1, :] + edge_y[1:, :])
        )
    vertical_samples = vertical_samples.at[0, :].set(edge_y[0, :])
    vertical_samples = vertical_samples.at[-1, :].set(edge_y[-1, :])
    vertical = np.zeros((target_nz, target_ny), dtype=edge_y.dtype)
    vertical = vertical.at[:, 2 : 2 * ny : 2].set(vertical_samples)

    horizontal_samples = np.zeros((nz - 1, target_ny), dtype=edge_z.dtype)
    horizontal_samples = horizontal_samples.at[:, 1 : 2 * ny : 2].set(edge_z)
    if ny > 1:
        horizontal_samples = horizontal_samples.at[:, 2 : 2 * ny - 1 : 2].set(
            0.5 * (edge_z[:, :-1] + edge_z[:, 1:])
        )
    horizontal_samples = horizontal_samples.at[:, 0].set(edge_z[:, 0])
    horizontal_samples = horizontal_samples.at[:, -1].set(edge_z[:, -1])
    horizontal = np.zeros((target_nz, target_ny), dtype=edge_z.dtype)
    horizontal = horizontal.at[2 : 2 * nz : 2, :].set(horizontal_samples)

    return vertical + horizontal - vertical * horizontal


def render_boundary_edges(edge_y, edge_z, renderer=TWO_SIDED_RENDERER):
    """Render cell-face edge strengths using one static width convention."""
    if renderer == TWO_SIDED_RENDERER:
        return boundary_from_edges(edge_y, edge_z)
    if renderer == EDGE_CENTERED_RENDERER:
        return edge_centered_boundary_from_edges(edge_y, edge_z)
    raise ValueError(
        f"unknown boundary renderer {renderer!r}; expected one of "
        f"{BOUNDARY_RENDERERS}"
    )


def soft_boundary_from_probs(
    probabilities,
    boundary_renderer=TWO_SIDED_RENDERER,
):
    edge_y = 0.5 * np.sum(
        np.abs(probabilities[:, 1:, :] - probabilities[:, :-1, :]), axis=-1
    )
    edge_z = 0.5 * np.sum(
        np.abs(probabilities[1:, :, :] - probabilities[:-1, :, :]), axis=-1
    )
    return render_boundary_edges(edge_y, edge_z, boundary_renderer)


def soft_boundary_from_eta(
    eta,
    beta=100.0,
    mode="softmax",
    x_slice=50,
    shape=(100, 100, 100, 30),
    eps=1e-3,
    boundary_renderer=TWO_SIDED_RENDERER,
):
    probabilities = orientation_probs_from_eta_xslice(
        eta,
        beta=beta,
        mode=mode,
        x_slice=x_slice,
        shape=shape,
        eps=eps,
    )
    return soft_boundary_from_probs(
        probabilities,
        boundary_renderer=boundary_renderer,
    )


def hard_boundary_from_ids(ids, boundary_renderer=TWO_SIDED_RENDERER):
    ids = np.asarray(ids)
    edge_y = (ids[:, 1:] != ids[:, :-1]).astype(np.float32)
    edge_z = (ids[1:, :] != ids[:-1, :]).astype(np.float32)
    return render_boundary_edges(edge_y, edge_z, boundary_renderer)


def hard_boundary_from_eta(
    eta,
    x_slice=50,
    shape=(100, 100, 100, 30),
    boundary_renderer=TWO_SIDED_RENDERER,
):
    ids = np.argmax(_eta_xslice(eta, x_slice=x_slice, shape=shape), axis=-1)
    return hard_boundary_from_ids(ids, boundary_renderer=boundary_renderer)


def solid_only_boundary_maps_from_eta(
    eta,
    beta=100.0,
    solid_mask_tau=2.5e-4,
    detach_solid_mask_gradient=False,
    liquid_q_max=1e-3,
    x_slice=50,
    shape=(100, 100, 100, 30),
    boundary_renderer=TWO_SIDED_RENDERER,
):
    """Build soft/hard grain boundaries only between solid neighboring cells."""
    values = _eta_xslice(eta, x_slice=x_slice, shape=shape)
    q = np.sum(values**2, axis=-1)
    norm = np.sqrt(np.sum(values**2, axis=-1, keepdims=True) + 1e-6)
    probabilities = jax.nn.softmax(beta * values / norm, axis=-1)
    soft_solid = jax.nn.sigmoid((q - liquid_q_max) / solid_mask_tau)
    if detach_solid_mask_gradient:
        soft_solid = jax.lax.stop_gradient(soft_solid)
    hard_solid = q > liquid_q_max

    soft_edge_y = 0.5 * np.sum(
        np.abs(probabilities[:, 1:, :] - probabilities[:, :-1, :]), axis=-1
    )
    soft_edge_z = 0.5 * np.sum(
        np.abs(probabilities[1:, :, :] - probabilities[:-1, :, :]), axis=-1
    )
    soft_edge_y *= soft_solid[:, 1:] * soft_solid[:, :-1]
    soft_edge_z *= soft_solid[1:, :] * soft_solid[:-1, :]

    ids = np.argmax(values, axis=-1)
    hard_edge_y = (
        (ids[:, 1:] != ids[:, :-1])
        & hard_solid[:, 1:]
        & hard_solid[:, :-1]
    ).astype(values.dtype)
    hard_edge_z = (
        (ids[1:, :] != ids[:-1, :])
        & hard_solid[1:, :]
        & hard_solid[:-1, :]
    ).astype(values.dtype)
    return (
        render_boundary_edges(soft_edge_y, soft_edge_z, boundary_renderer),
        render_boundary_edges(hard_edge_y, hard_edge_z, boundary_renderer),
    )
