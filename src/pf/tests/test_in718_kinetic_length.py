"""Algebra/AD, non-unit bounds, caching and native short TAO; no PF or FD."""
import json
from pathlib import Path
import tempfile
import unittest
from petsc4py import PETSc
import jax
import jax.numpy as jnp
import numpy as np
from src.pf.tasks.demo_in718_kinetic_length import (
    material_from_xy,gradient_xy,LOWER,UPPER,Evaluator,solve_tao)


class KineticLengthTests(unittest.TestCase):
    def test_chain_rule(self):
        scale=jnp.array([2.4e-4,2.77e-9],jnp.float32)
        def objective(material):
            a,b=material/scale
            return a*a+.3*a*b+2*b*b
        for xy in (np.zeros(2,np.float32),np.array([1.,-2.],np.float32)):
            material=material_from_xy(xy)
            physical=jax.grad(objective)(material)
            expected=jax.grad(lambda q:objective(material_from_xy(q)))(xy)
            np.testing.assert_allclose(gradient_xy(material,physical),expected,rtol=2e-6,atol=1e-7)
        m0=np.asarray(material_from_xy([.3,-1.]))
        m1=np.asarray(material_from_xy([.8,-1.]))
        np.testing.assert_allclose(m0[1]/m0[0],m1[1]/m1[0],rtol=2e-7)

    def test_native_bounds_and_cache(self):
        target=np.array([-.4,-.7],np.float32)
        def f(q):
            v=float(np.sum((q-target)**2));return v,v
        def g(q):
            v,r=f(q);return v,r,2*(q-target)
        q0=np.zeros(2,np.float32)
        v,r,grad=g(q0)
        with tempfile.TemporaryDirectory() as folder:
            e=Evaluator(f,g,q0,v,r,grad,output=folder,max_f=None,max_g=None,variable_bounds=(LOWER,UPPER))
            e.value_and_grad(q0);e.value(q0)
            assert e.f_count==e.g_count==0
            summary,rows=solve_tao(e,max_updates=2,initial_line_search_step=.1,variable_bounds=(LOWER,UPPER))
            assert len(rows)==3 and rows[1]['accepted_line_search_step']==.1
            assert np.all(e.points[rows[1]['point_id']]['q']<0)
            cfg=json.loads((Path(folder)/'tao_config.json').read_text())
            np.testing.assert_array_equal(cfg['variable_bounds']['lower'],LOWER)
            np.testing.assert_array_equal(cfg['variable_bounds']['upper'],UPPER)
            assert cfg['lmvm']['history_size']==5
        default=Evaluator(f,g,q0,v,r,grad)
        with self.assertRaises(ValueError):
            default.value(np.array([-.1,0],np.float32))


if __name__=='__main__':
    unittest.main()
