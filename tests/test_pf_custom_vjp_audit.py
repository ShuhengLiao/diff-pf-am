"""Check diagnostic recording and perturbations without a production PF run."""
import jax
import jax.numpy as jnp
import numpy as np

from scripts.audit_pf_custom_vjp import direction_points, event_comparison, instrumented_maker, sparse_trace
from src.pf.gaussian_nucleation.compact_sphere.bank import CompactSphereBank
from src.pf.gaussian_nucleation.compact_sphere.config import CompactSphereConfig, CompactSphereParameters
from src.pf.gaussian_nucleation.config import GaussianModelConfig
from src.pf.gaussian_nucleation.hard_v2.backward_solver import make_hard_v2_backward_forward


def test_event_recording_preserves_primal_with_fired_and_blocked_events():
    config = GaussianModelConfig(grid_shape=(3, 3, 3), spacing=(.005,) * 3,
        dt=1e-9, num_orientations=2, anisotropy_epsilon=0.)
    sphere = CompactSphereConfig(radius_um=1., interface_width_um=1., ac_substeps=4)
    parameters = CompactSphereParameters(kinetic_scale=1., anisotropy_epsilon=0.)
    bank = CompactSphereBank(jnp.array([13, 14], jnp.int32), jnp.array([.4, .6], jnp.float32),
        jnp.array([0, 1], jnp.int32), jnp.array([.2, .8], jnp.float32), 2, 2, 1e14, 1e14, 1e14, 4.)
    eta = jnp.zeros((27, 2), jnp.float32).at[14, 0].set(.9)
    problem = dict(config=config, sphere_config=sphere, bank=bank, shape_zyx=(3, 3, 3),
        initial_eta=eta, temperature_for_process=lambda step, q:
            jnp.full((27, 1), jnp.where(step == 0, 1650., 1500.) + q, jnp.float32))
    options = dict(n_steps=7, capacity=2, backward_kind='time_only', remat_mode='three_level',
        remat_inner_steps=2, remat_chunks_per_block=2, pf_integrator='custom_vjp',
        fixed_pf_parameters=parameters)
    ordinary = jax.jit(make_hard_v2_backward_forward(problem, **options))
    traced = jax.jit(instrumented_maker()(problem, **options))
    for q in (jnp.float32(0.), jnp.float32(200.)):
        expected, actual = ordinary(q, parameters), traced(q, parameters)
        trace = sparse_trace(jax.device_get(actual.pop('audit_trace')))
        for a, b in zip(jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True):
            np.testing.assert_array_equal(a, b)
        assert len(trace['event_id']) == int(actual['exact_opportunity_count'] + actual['guard_only_opportunity_count'])
        assert trace['fired'].sum() == np.asarray(actual['state'].fired).sum()
        assert trace['blocked'].sum() == np.asarray(actual['blocked']).sum()
        if float(q) == 0.:
            assert trace['fired'].sum() == trace['blocked'].sum() == 1
        else:
            assert len(trace['event_id']) == 0


def test_comparison_distinguishes_same_set_from_changed_order():
    a = dict(event_id=np.array([5, 2]), step=np.array([4, 4]), tau=np.array([.2, .8]),
             exact=np.ones(2, bool), resolved=np.ones(2, bool), fired=np.ones(2, bool))
    b = {k: v[::-1].copy() for k, v in a.items()}
    report = event_comparison(a, b)
    assert report['fired_set_same']
    assert not report['fired_identity_order_same']
    assert report['fired_max_time_change_steps'] == 0.


def test_directions_are_unit_norm_fp32_and_do_not_clip():
    q = np.full(12, 150. / 700., np.float32)
    gradient = np.arange(1, 13, dtype=np.float32)
    fit = np.linspace(.8, .2, 12).astype(np.float32)
    points = list(direction_points(q, gradient, fit, [1e-4, 3e-4, 1e-3]))
    assert len(points) == 6
    for _, epsilon, direction, perturbed in points:
        assert perturbed.dtype == np.float32
        np.testing.assert_allclose(np.linalg.norm(direction), 1.)
        np.testing.assert_allclose(perturbed.astype(np.float64) - q, epsilon * direction, rtol=0., atol=2e-8)
