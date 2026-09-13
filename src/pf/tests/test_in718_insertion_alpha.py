"""Local insertion/state-VJP checks only; no full PF backward."""
import unittest
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.config import CompactSphereConfig
from src.pf.gaussian_nucleation.hard_v2.event import implant_nucleus
from src.pf.gaussian_nucleation.hard_v2.backward import embed_hypothetical_event


class InsertionAlphaTests(unittest.TestCase):
    def test_formula_and_state_vjp(self):
        self.assertEqual(CompactSphereConfig().insertion_alpha, 1.)
        stencil = SimpleNamespace(target_cell_indices=jnp.array([[1, 2, 3, 4]]),
            target_valid=jnp.array([[True, True, True, False]]),
            kernel_weights=jnp.array([[1., .5, .125, 1.]], jnp.float32),
            orientations=jnp.array([2]))
        eta = jnp.arange(18, dtype=jnp.float32).reshape(6, 3) / 100
        cot = jnp.cos(jnp.arange(18, dtype=jnp.float32)).reshape(6, 3)
        for alpha in (1., .4):
            weight = jnp.array([0., alpha, alpha*.5, alpha*.125, 0., 0.])[:, None]
            expected = (1-weight)*eta + weight*jax.nn.one_hot(2, 3)
            actual, pullback = jax.vjp(lambda e: implant_nucleus(e, 0, stencil, alpha), eta)
            np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
            direct = jax.vjp(lambda e: (1-weight)*e+weight*jax.nn.one_hot(2, 3), eta)[1](cot)[0]
            np.testing.assert_allclose(pullback(cot)[0], direct, rtol=1e-6, atol=1e-7)
            np.testing.assert_allclose(pullback(cot)[0], (1-weight)*cot, rtol=1e-6, atol=1e-7)
            # The production custom-VJP event path embeds this identical insertion map.
            for fire in (0., 1.):
                def event(e):
                    return embed_hypothetical_event(e, implant_nucleus(e, 0, stencil, alpha),
                        jnp.float32(0), jnp.float32(.5), jnp.float32(fire))[0]
                output, backward = jax.vjp(event, eta)
                np.testing.assert_allclose(output, eta + fire*(expected-eta), atol=1e-7)
                np.testing.assert_allclose(backward(cot)[0], (1-fire*weight)*cot, atol=1e-7)
            print(dict(alpha=alpha, forward_max_error=float(jnp.max(jnp.abs(actual-expected))),
                state_vjp_max_error=float(jnp.max(jnp.abs(pullback(cot)[0]-direct)))), flush=True)
        np.testing.assert_array_equal(implant_nucleus(eta,0,stencil), implant_nucleus(eta,0,stencil,1.))


if __name__ == '__main__':
    unittest.main()
