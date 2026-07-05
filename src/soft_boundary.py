'''Differentiable grain-boundary maps from phase-field orientation variables.'''
import jax
import jax.numpy as np


def _eta_xslice(eta, x_slice=50, shape=(100, 100, 100, 30)):
    '''Return a (Nz, Ny, num_oris) x-slice from full eta or pass through an existing slice.'''
    arr = np.asarray(eta)
    if arr.ndim == 3:
        return arr
    if arr.ndim == 4:
        return arr[:, :, x_slice, :]
    return arr.reshape(shape)[:, :, x_slice, :]


def orientation_probs_from_eta_xslice(
    eta,
    beta=100.0,
    mode='softmax',
    x_slice=50,
    shape=(100, 100, 100, 30),
    eps=1e-3,
):
    '''Convert eta to orientation probabilities on one y-z slice.

    mode='softmax' uses softmax(beta * eta / ||eta||).
    mode='eta2' uses eta_i^2 / sum_j eta_j^2 and ignores beta.
    '''
    e = _eta_xslice(eta, x_slice=x_slice, shape=shape)
    if mode == 'softmax':
        norm = np.maximum(np.linalg.norm(e, axis=-1, keepdims=True), eps)
        return jax.nn.softmax(beta * e / norm, axis=-1)
    if mode == 'eta2':
        e2 = e**2
        return e2 / np.maximum(np.sum(e2, axis=-1, keepdims=True), eps)
    raise ValueError(f'unknown probability mode {mode!r}')


def boundary_from_edges(edge_y, edge_z):
    '''Place edge strengths on both adjacent pixels to avoid a half-pixel boundary shift.

    edge_y[z,y] is the boundary between pixels (z,y) and (z,y+1).
    edge_z[z,y] is the boundary between pixels (z,y) and (z+1,y).
    The returned B has B[z,y] = max(edge_y[z,y-1], edge_y[z,y], edge_z[z-1,y], edge_z[z,y]),
    with out-of-bounds edges treated as zero.
    '''
    nz = edge_z.shape[0] + 1
    ny = edge_y.shape[1] + 1
    zero_col = np.zeros((nz, 1), dtype=edge_y.dtype)
    zero_row = np.zeros((1, ny), dtype=edge_z.dtype)
    y_left = np.concatenate([edge_y, zero_col], axis=1)
    y_right = np.concatenate([zero_col, edge_y], axis=1)
    z_up = np.concatenate([edge_z, zero_row], axis=0)
    z_down = np.concatenate([zero_row, edge_z], axis=0)
    return np.maximum(np.maximum(y_left, y_right), np.maximum(z_up, z_down))


def soft_boundary_from_probs(p2d):
    '''Build a soft boundary map from orientation probabilities on a (Nz, Ny, num_oris) slice.'''
    edge_y = 0.5 * np.sum(np.abs(p2d[:, 1:, :] - p2d[:, :-1, :]), axis=-1)
    edge_z = 0.5 * np.sum(np.abs(p2d[1:, :, :] - p2d[:-1, :, :]), axis=-1)
    return boundary_from_edges(edge_y, edge_z)


def soft_boundary_from_eta(
    eta,
    beta=100.0,
    mode='softmax',
    x_slice=50,
    shape=(100, 100, 100, 30),
    eps=1e-3,
):
    '''Build a differentiable soft boundary map from eta on a y-z slice.'''
    p = orientation_probs_from_eta_xslice(
        eta, beta=beta, mode=mode, x_slice=x_slice, shape=shape, eps=eps
    )
    return soft_boundary_from_probs(p)


def hard_boundary_from_ids(ids):
    '''Build a hard boundary map from argmax ids using the same two-sided pixel union.'''
    ids = np.asarray(ids)
    edge_y = (ids[:, 1:] != ids[:, :-1]).astype(np.float32)
    edge_z = (ids[1:, :] != ids[:-1, :]).astype(np.float32)
    return boundary_from_edges(edge_y, edge_z)


def hard_boundary_from_eta(eta, x_slice=50, shape=(100, 100, 100, 30)):
    '''Build the hard argmax boundary map from eta using the same two-sided pixel union.'''
    ids = np.argmax(_eta_xslice(eta, x_slice=x_slice, shape=shape), axis=-1)
    return hard_boundary_from_ids(ids)
