"""Differentiable grain-boundary maps from phase-field orientation variables."""
import jax
import jax.numpy as np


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


def soft_boundary_from_probs(probabilities):
    edge_y = 0.5 * np.sum(
        np.abs(probabilities[:, 1:, :] - probabilities[:, :-1, :]), axis=-1
    )
    edge_z = 0.5 * np.sum(
        np.abs(probabilities[1:, :, :] - probabilities[:-1, :, :]), axis=-1
    )
    return boundary_from_edges(edge_y, edge_z)


def soft_boundary_from_eta(
    eta,
    beta=100.0,
    mode="softmax",
    x_slice=50,
    shape=(100, 100, 100, 30),
    eps=1e-3,
):
    probabilities = orientation_probs_from_eta_xslice(
        eta,
        beta=beta,
        mode=mode,
        x_slice=x_slice,
        shape=shape,
        eps=eps,
    )
    return soft_boundary_from_probs(probabilities)


def hard_boundary_from_ids(ids):
    ids = np.asarray(ids)
    edge_y = (ids[:, 1:] != ids[:, :-1]).astype(np.float32)
    edge_z = (ids[1:, :] != ids[:-1, :]).astype(np.float32)
    return boundary_from_edges(edge_y, edge_z)


def hard_boundary_from_eta(eta, x_slice=50, shape=(100, 100, 100, 30)):
    ids = np.argmax(_eta_xslice(eta, x_slice=x_slice, shape=shape), axis=-1)
    return hard_boundary_from_ids(ids)
