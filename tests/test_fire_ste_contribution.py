"""Small checks of historical STE coverage, exact primal, and diagnostic units."""
import jax
import jax.numpy as jnp
import numpy as np

from scripts.diagnose_fire_ste_contribution import DELTA, FrozenU0Cotangent, decomposition
from src.pf.gaussian_nucleation.hard_v2.backward import hard_fire_triangular_joint_amplitude
from src.pf.gaussian_nucleation.hard_v2.backward_solver import make_hard_v2_backward_forward
from src.pf.gaussian_nucleation.compact_sphere.bank import CompactSphereBank
from src.pf.gaussian_nucleation.compact_sphere.config import CompactSphereConfig, CompactSphereParameters
from src.pf.gaussian_nucleation.config import GaussianModelConfig


def test_historical_triangle_only_differentiates_eligible_occupancy_margin():
    for eligible in (False, True):
        for margin in (-.02, -.005, .005, .02):
            f = lambda m: hard_fire_triangular_joint_amplitude(
                (m > 0).astype(jnp.float32), m, jnp.float32(DELTA), eligible)
            m = jnp.float32(margin)
            assert float(f(m)) == float(eligible and margin > 0)
            expected = max(0., 1.-abs(margin)/DELTA) if eligible else 0.
            np.testing.assert_allclose(jax.grad(f)(m), expected, atol=1e-7)


def test_joint_preserves_time_primal_with_fired_blocked_and_ineligible_events():
    config = GaussianModelConfig(grid_shape=(3,3,3), spacing=(.005,)*3,
        dt=1e-9, num_orientations=2, anisotropy_epsilon=0.)
    sphere = CompactSphereConfig(radius_um=1., interface_width_um=1., ac_substeps=4)
    parameters = CompactSphereParameters(kinetic_scale=1., anisotropy_epsilon=0.)
    bank = CompactSphereBank(jnp.array([13,14],jnp.int32),jnp.array([.4,.6],jnp.float32),
        jnp.array([0,1],jnp.int32),jnp.array([.2,.8],jnp.float32),2,2,1e14,1e14,1e14,4.)
    problem = dict(config=config,sphere_config=sphere,bank=bank,shape_zyx=(3,3,3),
        initial_eta=jnp.zeros((27,2),jnp.float32).at[14,0].set(.9),
        temperature_for_process=lambda step,q: jnp.full((27,1),jnp.where(step==0,1650.,1500.)+q,jnp.float32))
    options = dict(n_steps=7,capacity=2,remat_mode='three_level',remat_inner_steps=2,
        remat_chunks_per_block=2,pf_integrator='custom_vjp',fixed_pf_parameters=parameters)
    time = jax.jit(make_hard_v2_backward_forward(problem,backward_kind='time_only',**options))
    joint = jax.jit(make_hard_v2_backward_forward(problem,backward_kind='triangular_joint',triangular_delta=DELTA,**options))
    for q in (jnp.float32(0), jnp.float32(200)):
        a,b = time(q,parameters),joint(q,parameters)
        for x,y in zip(jax.tree.leaves(a),jax.tree.leaves(b),strict=True):
            np.testing.assert_array_equal(x,y)


def test_decomposition_preserves_power_scale_and_sign():
    basis = np.repeat(np.eye(2),2,axis=0)
    g,p,rows,c = decomposition(np.array([1.,-1.]),np.array([-1.,2.]),basis,800.,np.zeros(2),np.ones(2))
    np.testing.assert_array_equal(g['fire'],[-2.,3.])
    np.testing.assert_array_equal(p['joint'],[800.,800.,-1600.,-1600.])
    assert rows[-1]['front_minus_back_dP']==2400.
    np.testing.assert_allclose(p['joint'],p['time']+p['fire'])


def test_frozen_source_image_cotangent_enters_existing_loss_bridge_exactly():
    visual = object.__new__(FrozenU0Cotangent)
    visual.names = ('wd_raw',)
    boundary = np.arange(6,dtype=np.float32).reshape(2,3)
    gradient = np.linspace(-.3,.2,6,dtype=np.float32).reshape(1,2,3)
    visual.frozen_state = dict(boundary=boundary,total_loss=np.float32(2),wd_raw=np.float32(3))
    visual.frozen_image_gradient = gradient
    loss = visual.make_jax_loss()
    value, actual = jax.jit(jax.value_and_grad(lambda b: 2*loss(b)[0]))(jnp.asarray(boundary[None]))
    assert float(value)==4.
    np.testing.assert_array_equal(actual,2*gradient)
    with np.testing.assert_raises(AssertionError):
        visual.evaluate(boundary[None]+1,need_grad=True)
