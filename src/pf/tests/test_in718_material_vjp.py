"""Bounded production tests; run on compute, never a full PF backward."""
import json
import time
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.calibration import in718_wd as case
from src.pf.allen_cahn import make_allen_cahn_rhs
from src.pf.gaussian_nucleation.compact_sphere.bank import CompactSphereBank
from src.pf.gaussian_nucleation.compact_sphere.integrator import (
    make_fractional_subcycled_ac_custom_vjp_integrator,
    make_fractional_subcycled_ac_integrator,
)
from src.pf.gaussian_nucleation.hard_v2 import backward_solver as solver
from src.pf.tests import in718_frozen_integrator as frozen


def compare(name, actual, expected, rtol=1e-4):
    a, b = np.asarray(actual, np.float64), np.asarray(expected, np.float64)
    absolute = float(np.max(np.abs(a - b)))
    relative = float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))
    print(json.dumps(dict(check=name, relative_l2=relative, max_absolute=absolute,
                          reference_l2=float(np.linalg.norm(b)))), flush=True)
    if np.linalg.norm(b) > 1e-7:
        assert relative <= rtol, (name, relative)
    else:
        assert absolute < 2e-7, (name, absolute)


class MaterialVjpTests(unittest.TestCase):
    def setUp(self):
        self.config = case.model_config((8, 8, 8))
        self.p = case.parameters_from_s(jnp.zeros(2, jnp.float32))
        x = jnp.arange(8, dtype=jnp.float32)
        front = jax.nn.sigmoid((x - 3.5) / 1.5)
        pair = jnp.stack((front, 1 - front), axis=-1)
        self.eta = jnp.pad(jnp.broadcast_to(pair, (8, 8, 8, 2)),
                          ((0, 0), (0, 0), (0, 0), (0, 28))).reshape(-1, 30)
        self.left = jnp.linspace(1490., 1650., 512, dtype=jnp.float32)
        self.right = self.left - 3.
        self.start, self.end = jnp.float32(.13), jnp.float32(.87)

    def test_local_and_original_design_cotangents(self):
        baseline = make_fractional_subcycled_ac_integrator(self.config, case.SPHERE)
        custom = make_fractional_subcycled_ac_custom_vjp_integrator(self.config, case.SPHERE, self.p)
        old = frozen.make_fractional_subcycled_ac_custom_vjp_integrator(self.config, case.SPHERE, self.p)
        values = (self.eta, self.left, self.right, self.start, self.end,
                  jnp.zeros(2, jnp.float32))
        def apply(integrator, eta, left, right, start, end, s):
            return integrator(eta, left, right, case.parameters_from_s(s), start, end)
        out, direct = jax.vjp(lambda *x: apply(baseline, *x), *values)
        actual, pullback = jax.vjp(lambda *x: apply(custom, *x), *values)
        old_out, old_pullback = jax.vjp(lambda *x: apply(old, *x), *values)
        compare('substeps_forward', actual, old_out, 1e-6)
        compare('baseline_forward', actual, out, 1e-6)
        cot = jnp.cos(jnp.arange(out.size, dtype=jnp.float32).reshape(out.shape) * .07)
        direct_grad, custom_grad, old_grad = direct(cot), pullback(cot), old_pullback(cot)
        for i, name in enumerate(('state', 'left_temperature', 'right_temperature', 'start', 'end', 'material_s')):
            compare(name, custom_grad[i], direct_grad[i])
            if i < 5:
                compare('original_design_' + name, custom_grad[i], old_grad[i])
        compiled = jax.jit(lambda s: apply(custom, *values[:-1], s))
        initial = compiled(values[-1])
        for i in range(2):
            changed = compiled(values[-1].at[i].set(.1))
            difference = float(jnp.linalg.norm(changed - initial))
            print(json.dumps(dict(check='same_jit_parameter', index=i, difference_l2=difference)), flush=True)
            self.assertGreater(difference, 0.)
        rhs = make_allen_cahn_rhs(self.config)
        compare('rhs_dynamic_reference', rhs(self.eta, self.left, self.p),
                rhs(self.eta, self.left, case.parameters_from_u(jnp.full(2, .5))), 1e-6)
        gs = jax.grad(lambda s: jnp.sum(apply(custom, *values[:-1], s) * cot))(values[-1])
        gu = jax.grad(lambda u: jnp.sum(custom(self.eta, self.left, self.right,
            case.parameters_from_u(u), self.start, self.end) * cot))(jnp.full(2, .5))
        compare('u_s_chain', gu, gs * jnp.log(16.))

    def test_ss316l_fixed_material_regression(self):
        config = self.config._replace(material=self.config.material._replace(melting_temperature=1723.))
        p = self.p._replace(m_g=jnp.float32(1.2e-3), kappa_g=jnp.float32(2.77e-10))
        new = make_fractional_subcycled_ac_custom_vjp_integrator(config, case.SPHERE, p)
        old = frozen.make_fractional_subcycled_ac_custom_vjp_integrator(config, case.SPHERE, p)
        def objective(f, controls):
            left = self.left + 200. + controls[0] * 7.
            right = left + controls[1] * 3.
            result = f(self.eta, left, right, p, self.start, self.end)
            return jnp.sum(result * jnp.sin(jnp.arange(result.size).reshape(result.shape)))
        controls = jnp.asarray((.2, .6), jnp.float32)
        a = jax.jit(jax.value_and_grad(lambda q: objective(new, q)))(controls)
        b = jax.jit(jax.value_and_grad(lambda q: objective(old, q)))(controls)
        compare('ss316l_forward', a[0], b[0], 1e-6)
        compare('ss316l_control_gradient', a[1], b[1])

    def test_event_short_sequence_checkpoint_accumulation(self):
        shape = (16, 16, 16)
        config = case.model_config(shape)
        center = np.ravel_multi_index((8, 8, 8), shape)
        bank = CompactSphereBank(jnp.asarray([center], jnp.int32), jnp.asarray([.5], jnp.float32),
            jnp.asarray([1], jnp.int32), jnp.asarray([.3], jnp.float32), 1, 1, 7e13, 1e14, 1., 22.)
        def thermal(n, q):
            return jnp.full((4096, 1), jnp.maximum(1400., 1650. - 30. * n) + q[0] + q[1] * n)
        for occupied in (False, True):
            eta = jnp.zeros((4096, 30), jnp.float32).at[:, 0].set(1. if occupied else .02)
            problem = dict(config=config, sphere_config=case.SPHERE, bank=bank,
                shape_zyx=shape, initial_eta=eta, temperature_for_process=thermal)
            def factory(kind):
                return solver.make_hard_v2_backward_forward(problem, n_steps=12, capacity=1,
                    backward_kind='time_only', q_occ_max=.1, remat_mode='three_level',
                    remat_inner_steps=2, remat_chunks_per_block=2,
                    pf_integrator=kind, fixed_pf_parameters=self.p)
            baseline, custom = factory('baseline'), factory('custom_vjp')
            with patch.object(solver, 'make_fractional_subcycled_ac_custom_vjp_integrator',
                              frozen.make_fractional_subcycled_ac_custom_vjp_integrator):
                old = factory('custom_vjp')
            def objective(f, s, q):
                output = f(q, case.parameters_from_s(s))
                weight = jnp.cos(jnp.arange(output['eta'].size).reshape(output['eta'].shape) * .03)
                return jnp.sum(output['eta'] * weight), output
            s, q = jnp.zeros(2, jnp.float32), jnp.zeros(2, jnp.float32)
            direct = jax.jit(jax.value_and_grad(lambda s,q: objective(baseline,s,q), argnums=(0,1), has_aux=True))(s,q)
            actual = jax.jit(jax.value_and_grad(lambda s,q: objective(custom,s,q), argnums=(0,1), has_aux=True))(s,q)
            original = jax.jit(lambda: objective(old,s,q))()
            prefix = 'blocked' if occupied else 'fired'
            compare(prefix + '_old_forward', actual[0][1]['eta'], original[1]['eta'], 1e-6)
            for i, name in enumerate(('material', 'thermal_control')):
                compare(prefix + '_' + name, actual[1][i], direct[1][i])
            result = actual[0][1]
            self.assertEqual(bool(result['state'].fired[0]), not occupied)
            self.assertEqual(bool(result['blocked'][0]), occupied)
            self.assertEqual(int(result['overflow_count']), 0)
            print(json.dumps(dict(check='event_sequence', occupied=occupied,
                fired=np.asarray(result['state'].fired).tolist(), blocked=np.asarray(result['blocked']).tolist())), flush=True)

    def test_reference_and_four_corners_short_only(self):
        f = make_fractional_subcycled_ac_custom_vjp_integrator(self.config, case.SPHERE, self.p)
        rhs = make_allen_cahn_rhs(self.config)
        def run(s, temperature):
            p = case.parameters_from_s(s)
            return jax.lax.fori_loop(0, 64, lambda i, e: f(e, temperature, temperature,
                p, jnp.float32(0), jnp.float32(1)), self.eta)
        compiled = jax.jit(run)
        def contributions(s, temperature):
            p = case.parameters_from_s(s)
            reaction = rhs(self.eta, temperature, p._replace(kappa_g=jnp.float32(0.)))
            total = rhs(self.eta, temperature, p)
            return jnp.max(jnp.abs(reaction)) * case.DT / 4, jnp.max(jnp.abs(total-reaction)) * case.DT / 4
        forces = jax.jit(contributions)
        for ratios in ((1.,1.),(.25,.25),(.25,4.),(4.,.25),(4.,4.)):
            for temperature in (300., 1500., 1533., 1609., 2000.):
                start = time.monotonic()
                result = np.asarray(compiled(jnp.log(jnp.asarray(ratios, jnp.float32)),
                    jnp.full(512, temperature, jnp.float32)))
                self.assertTrue(np.isfinite(result).all())
                self.assertGreaterEqual(float(result.min()), -1e-4)
                self.assertLessEqual(float(result.max()), 1.01)
                reaction, diffusion = forces(jnp.log(jnp.asarray(ratios,jnp.float32)),
                    jnp.full(512, temperature, jnp.float32))
                profile = result.reshape(8,8,8,30)[4,4,:,0]
                print(json.dumps(dict(check='short_bounds', ratios=ratios, temperature=temperature,
                    steps=64, shape=self.config.grid_shape, minimum=float(result.min()),
                    maximum=float(result.max()), seconds=time.monotonic()-start,
                    max_reaction_substep_increment=float(reaction),
                    max_diffusion_substep_increment=float(diffusion),
                    profile_01_to_09_cells=int(np.count_nonzero((profile>.1)&(profile<.9))),
                    profile=profile.tolist(), profile_is_equilibrated=False)), flush=True)

    def test_wd_shapes_and_image_callback(self):
        from src.pf.vgg_design.local_wd_density_loss import LocalWassersteinDensity, official_consistency
        import torch
        for shape, flip in (((151,157),False), ((101,499),True)):
            yy, xx = np.indices(shape)
            target = (((yy % 17 == 0) | (xx % 19 == 0)).astype(np.float32))[None]
            candidate = np.roll(target, 2, axis=2).copy()
            visual = LocalWassersteinDensity(target, density_enabled=False, vertical_flip=flip)
            print(json.dumps(dict(check='wd_official', shape=shape,
                                  **official_consistency(visual,candidate))),flush=True)
            raw = float(visual.raw_terms(torch.tensor(candidate))[0])
            visual.freeze_scales(dict(wd0=raw,density0=1.))
            value, grad = jax.jit(jax.value_and_grad(lambda x: visual.loss(x)[0]))(jnp.asarray(candidate))
            expected = visual.evaluate(candidate, need_grad=True)
            compare('wd_image_callback',grad,expected['gradient'])
            compare('wd_value_callback',value,expected['total'],1e-6)

    def test_observation_mask_does_not_create_boundary(self):
        eta = jnp.zeros((100,100,30), jnp.float32).at[:,:,0].set(1.)
        mask = np.zeros((151,157), bool);mask[20:130,20:130] = True
        self.assertEqual(float(jnp.max(case.observation(eta, mask))), 0.)
        eta = eta.at[:,50:,0].set(0.).at[:,50:,1].set(1.)
        image = case.observation(eta, mask)
        self.assertEqual(image.shape, (151,157))
        self.assertEqual(float(jnp.max(image[jnp.asarray(~mask)])), 0.)
        self.assertGreater(float(jnp.max(image)), .9)


if __name__ == '__main__':
    unittest.main()
