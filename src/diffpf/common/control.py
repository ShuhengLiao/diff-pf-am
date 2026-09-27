"""Cubic B-spline power histories at the 134 thermal quadrature segments."""
import numpy as np
from scipy.interpolate import BSpline

NUM_TIME_BINS = 134
NUM_COEFFICIENTS = 100
DEGREE = 3

def _build_basis(num_coefficients=NUM_COEFFICIENTS):
    tau = np.linspace(0.0, 1.0, NUM_TIME_BINS, dtype=np.float64)
    interior_knots = np.arange(1, num_coefficients - DEGREE, dtype=np.float64)
    interior_knots /= num_coefficients - DEGREE
    knots = np.concatenate(
        (
            np.zeros(DEGREE + 1, dtype=np.float64),
            interior_knots,
            np.ones(DEGREE + 1, dtype=np.float64),
        )
    )
    basis = BSpline.design_matrix(
        tau,
        knots,
        DEGREE,
        extrapolate=False,
    ).toarray()
    greville = np.array(
        [
            np.mean(knots[index + 1 : index + DEGREE + 1])
            for index in range(num_coefficients)
        ],
        dtype=np.float64,
    )
    return tau, knots, basis, greville

def power_from_q(basis, q):
    """JAX operations also make the power scale part of the differentiated path."""
    import jax.numpy as jnp
    return jnp.float32(800.0) * (jnp.asarray(basis, jnp.float32) @ q)
