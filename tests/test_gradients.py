import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diffpf.common.model import GaussianModelConfig, CompactSphereConfig, CompactSphereParameters, CompactSphereBank
from diffpf.common.integrator import (make_fractional_subcycled_ac_integrator,
    make_fractional_subcycled_ac_custom_vjp_integrator, make_fixed_material_integrator)


def configuration(release, shape):
    factors = np.load(release / "data/ambench/phasefield/orientations.npz")["shape_factors"]
    return GaussianModelConfig(shape, (.002,)*3, 2e-7, 30, orientation_shape_factors=factors)


def compare(actual, expected, rtol=1e-4):
    a, b = np.asarray(actual, np.float64), np.asarray(expected, np.float64)
    if np.linalg.norm(b) > 1e-7:
        assert np.linalg.norm(a-b) / np.linalg.norm(b) <= rtol
    else:
        assert np.max(np.abs(a-b)) < 2e-7


def test_material_temperature_and_state_vjp(release):
    config = configuration(release, (8,8,8))
    sphere = CompactSphereConfig(radius_um=4, ac_substeps=4)
    p = CompactSphereParameters(kinetic_scale=1.)
    front = jax.nn.sigmoid((jnp.arange(8, dtype=jnp.float32)-3.5)/1.5)
    eta = jnp.pad(jnp.broadcast_to(jnp.stack((front, 1-front), -1), (8,8,8,2)),
                  ((0,0),(0,0),(0,0),(0,28))).reshape(-1,30)
    values = (eta, jnp.linspace(1490,1650,512), jnp.linspace(1487,1647,512),
              jnp.float32(.13), jnp.float32(.87), jnp.zeros(2, jnp.float32))
    def apply(integrator, eta, left, right, start, end, s):
        material = p._replace(m_g=p.m_g*jnp.exp(s[0]), kappa_g=p.kappa_g*jnp.exp(s[1]))
        return integrator(eta, left, right, material, start, end)
    baseline = make_fractional_subcycled_ac_integrator(config, sphere)
    custom = make_fractional_subcycled_ac_custom_vjp_integrator(config, sphere, p)
    original_design = make_fixed_material_integrator(config, sphere, p)
    out, direct = jax.vjp(lambda *x: apply(baseline,*x), *values)
    actual, pullback = jax.vjp(lambda *x: apply(custom,*x), *values)
    design, design_pullback = jax.vjp(lambda *x: apply(original_design,*x), *values)
    compare(actual, out, 1e-6)
    compare(actual, design, 1e-6)
    cot = jnp.cos(jnp.arange(out.size).reshape(out.shape)*.07)
    expected_grad, grad, design_grad = direct(cot), pullback(cot), design_pullback(cot)
    for a, b in zip(grad, expected_grad): compare(a,b)
    for a, b in zip(grad[:5], design_grad[:5]): compare(a,b)
    assert np.linalg.norm(grad[-1]) > 0
    np.testing.assert_array_equal(design_grad[-1], 0.)


@pytest.mark.parametrize("occupied", [False, True])
def test_event_checkpointed_material_gradient(release, occupied):
    from diffpf.common.solver import make_hard_v2_backward_forward
    shape = (16,16,16)
    config = configuration(release, shape)
    p = CompactSphereParameters(kinetic_scale=1., mean_undercooling_K=9.5, std_undercooling_K=2.)
    center = np.ravel_multi_index((8,8,8),shape)
    bank = CompactSphereBank(jnp.array([center],jnp.int32),jnp.array([.5]),jnp.array([1]),
                             jnp.array([.3]),1,1,7e13,1e14,1.,22.)
    def thermal(n,q):
        return jnp.full((4096,1), jnp.maximum(1400.,1650.-30*n)+q[0]+q[1]*n)
    eta = jnp.zeros((4096,30),jnp.float32).at[:,0].set(1. if occupied else .02)
    problem = dict(config=config,sphere_config=CompactSphereConfig(radius_um=4),bank=bank,
                   shape_zyx=shape,initial_eta=eta,temperature_for_process=thermal)
    results = []
    for kind in ("baseline","custom_vjp"):
        forward = make_hard_v2_backward_forward(problem,n_steps=12,capacity=1,
            backward_kind="time_only",q_occ_max=.1,remat_mode="three_level",
            remat_inner_steps=2,remat_chunks_per_block=2,pf_integrator=kind,fixed_pf_parameters=p)
        def objective(s,q):
            result = forward(q,p._replace(m_g=p.m_g*jnp.exp(s[0]),kappa_g=p.kappa_g*jnp.exp(s[1])))
            weight = jnp.cos(jnp.arange(result["eta"].size).reshape(result["eta"].shape)*.03)
            return jnp.sum(result["eta"]*weight),result
        results.append(jax.jit(jax.value_and_grad(objective,argnums=(0,1),has_aux=True))(
                       jnp.zeros(2,jnp.float32),jnp.zeros(2,jnp.float32)))
    compare(results[1][0][1]["eta"],results[0][0][1]["eta"],1e-6)
    for a,b in zip(results[1][1],results[0][1]): compare(a,b)
    result = results[1][0][1]
    assert bool(result["state"].fired[0]) == (not occupied)
    assert bool(result["blocked"][0]) == occupied
    assert int(result["overflow_count"]) == 0


def test_observation_does_not_turn_mask_edges_into_boundaries():
    from diffpf.tasks.phasefield_calibration.run import observation
    eta = jnp.zeros((100,100,30),jnp.float32).at[:,:,0].set(1.)
    mask = np.zeros((151,157),bool)
    mask[20:130,20:130] = True
    assert float(jnp.max(observation(eta,mask))) == 0.
    eta = eta.at[:,50:,0].set(0.).at[:,50:,1].set(1.)
    image = observation(eta,mask)
    assert image.shape == (151,157)
    assert float(jnp.max(image[~mask])) == 0.
    assert float(jnp.max(image)) > .9
