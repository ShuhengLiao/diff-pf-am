"""Regression for F34's valid crossing rounded above the step endpoint."""
import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.hard_v2.event import exact_crossing_fraction


def test_exact_endpoint_and_original_timing_gradient():
    # First pair is the captured production event: step 2958, event 4019.
    g0 = jnp.array([-.442138671875, -.5, -.5], dtype=jnp.float32)
    g1 = jnp.array([0., .25, -.1], dtype=jnp.float32)
    original = lambda a, b: -a/(b-a)
    old = jax.jit(original)(g0, g1)
    new = jax.jit(exact_crossing_fraction)(g0, g1)
    assert float(new[0]) == 1.0
    np.testing.assert_array_equal(new[1:], old[1:])
    assert float(new[2]) > 1  # Do not hide genuinely out-of-step inputs.
    for function in (original, exact_crossing_fraction):
        gradient = jax.jit(jax.grad(lambda a, b: jnp.sum(function(a, b)), argnums=(0, 1)))(g0, g1)
        if function is original:
            reference = gradient
        else:
            for expected, actual in zip(reference, gradient):
                np.testing.assert_array_equal(actual, expected)


def test_invalid_nonfinite_inputs_are_not_repaired():
    g0 = jnp.array([jnp.nan, -jnp.inf, 0.], dtype=jnp.float32)
    g1 = jnp.zeros(3, dtype=jnp.float32)
    result = jax.jit(exact_crossing_fraction)(g0, g1)
    assert not np.isfinite(np.asarray(result)).any()
