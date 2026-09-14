"""Verify the split reverse pass and norm instrumentation without running PF."""
import unittest
from petsc4py import PETSc
import jax
import jax.numpy as jnp
import numpy as np
from src.pf.tasks.run_in718_lower_beta import material_and_renderer_gradient,stable_l2


class RendererLoggingTests(unittest.TestCase):
    def test_same_value_and_gradient(self):
        def pf(m):
            return jnp.sin(m[0]*jnp.arange(1,7,dtype=jnp.float32).reshape(2,3)+m[1]),{'finite':jnp.bool_(True)}
        def image(e):
            return jnp.sum(jnp.tanh(e)**2)
        m=jnp.array([.13,-.27],jnp.float32)
        direct=jax.jit(jax.value_and_grad(lambda a:image(pf(a)[0])))(m)
        (value,aux),g=jax.jit(lambda a:material_and_renderer_gradient(a,pf,image,3.7))(m)
        np.testing.assert_allclose(value,direct[0],rtol=1e-6,atol=1e-7)
        np.testing.assert_allclose(g,direct[1],rtol=1e-6,atol=1e-7)
        eta=pf(m)[0]
        expected=np.linalg.norm(np.asarray(jax.grad(image)(eta),np.float64)*np.float32(3.7))
        np.testing.assert_allclose(aux['renderer_gradient_l2'],expected,rtol=1e-6)
        np.testing.assert_array_equal(aux['eta_yz'],eta)

    def test_small_norm_does_not_square_to_zero(self):
        a=jnp.array([3e-22,4e-22],jnp.float32)
        np.testing.assert_allclose(stable_l2(a),5e-22,rtol=1e-6,atol=0)
        assert float(stable_l2(jnp.zeros(2,jnp.float32)))==0.


if __name__=='__main__':
    unittest.main()
