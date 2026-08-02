import inspect
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.shsh_design import config as reduced
from src.pf.statistical_design.config import (
    DescriptorConfig,
    evenly_spaced_indices,
)
from src.pf.statistical_design.descriptors import (
    StatisticalDescriptor,
    describe_statistical_batch,
    describe_statistical_volume,
    describe_xy_holdout,
)
from src.pf.statistical_design.losses import (
    make_equiaxed_design_reference,
    make_same_init_reference,
    statistical_morphology_loss,
)
from src.pf.statistical_design.identifiability import (
    describe_identifiability_profiles,
    identifiability_feature_groups,
)
from src.pf.statistical_design.problem import differentiable_melt_coverage
from src.pf.statistical_design.problem import (
    eight_control_target_power,
    initialize_power_controls,
    interpolate_power_controls,
    power_control_logits,
    power_control_times,
    power_control_values,
    power_from_control_logits,
    target_power_control_values,
)
from src.pf.statistical_design.run_different_init import run as run_different


def _manual_descriptor(aspect=0.0, density=1.0, scale_shift=0.0):
    profile = jnp.full((16,), aspect, jnp.float32)
    base_cdf = jnp.linspace(0.0, 1.0, 80)
    scale = jnp.clip(base_cdf + scale_shift, 0.0, 1.0)
    return StatisticalDescriptor(
        aspect_xz_by_x=profile,
        aspect_yz_by_x=profile * 0.8,
        equiaxedness_xz_by_x=jnp.exp(-profile * profile),
        equiaxedness_yz_by_x=jnp.exp(-0.64 * profile * profile),
        scale_cdf=scale,
        cdf_z=scale,
        cdf_x=scale,
        cdf_y=scale,
        density=jnp.asarray(density, jnp.float32),
        agi_zxy=jnp.ones((3,), jnp.float32),
        validity_xz_by_x=jnp.ones((16,), jnp.float32),
        validity_yz_by_x=jnp.ones((16,), jnp.float32),
        quality=jnp.asarray((1.0, 0.0, 0.0), jnp.float32),
        melt_coverage_by_x=jnp.full((16,), 0.5, jnp.float32),
        melt_coverage=jnp.asarray(0.5, jnp.float32),
        solid_support=jnp.asarray(100.0, jnp.float32),
    )


def _stack_descriptors(*descriptors):
    return jax.tree_util.tree_map(lambda *values: jnp.stack(values), *descriptors)


class StatisticalLossTest(unittest.TestCase):
    def test_same_reference_self_loss_is_zero(self):
        target = _manual_descriptor(aspect=0.3)
        reference = make_same_init_reference(target)
        components = statistical_morphology_loss(
            _stack_descriptors(target),
            reference,
            include_seed_variance=False,
        )
        self.assertAlmostEqual(float(components.total), 0.0, places=7)

    def test_reference_modes_share_loss_and_different_aspects_are_zero(self):
        target = _manual_descriptor(aspect=0.4)
        same = make_same_init_reference(target)
        baseline = _stack_descriptors(target, _manual_descriptor(aspect=0.2))
        different = make_equiaxed_design_reference(baseline)
        np.testing.assert_allclose(same.descriptor.aspect_xz_by_x, 0.4)
        np.testing.assert_array_equal(different.descriptor.aspect_xz_by_x, 0.0)
        np.testing.assert_array_equal(different.descriptor.aspect_yz_by_x, 0.0)
        for reference in (same, different):
            value = statistical_morphology_loss(
                baseline, reference, include_seed_variance=False
            ).total
            self.assertTrue(np.isfinite(float(value)))

    def test_batch_base_loss_and_gradient_equal_per_seed_average(self):
        reference = make_same_init_reference(_manual_descriptor(aspect=0.1))

        def descriptor(value):
            return _manual_descriptor(aspect=value, density=1.0 + 0.1 * value)

        def batch_loss(values):
            batch = jax.vmap(descriptor)(values)
            return statistical_morphology_loss(
                batch, reference, include_seed_variance=False
            ).total

        def separate_loss(values):
            terms = jax.vmap(
                lambda value: statistical_morphology_loss(
                    jax.tree_util.tree_map(lambda leaf: leaf[None], descriptor(value)),
                    reference,
                    include_seed_variance=False,
                ).total
            )(values)
            return jnp.mean(terms)

        values = jnp.asarray((0.2, 0.5), jnp.float32)
        self.assertAlmostEqual(float(batch_loss(values)), float(separate_loss(values)), places=6)
        np.testing.assert_allclose(
            jax.grad(batch_loss)(values),
            jax.grad(separate_loss)(values),
            rtol=2.0e-5,
            atol=2.0e-6,
        )

    def test_direction_reallocation_preserves_scale_guard(self):
        target = _manual_descriptor()
        candidate = target._replace(
            cdf_z=jnp.clip(target.cdf_z + 0.1, 0.0, 1.0),
            cdf_x=jnp.clip(target.cdf_x - 0.1, 0.0, 1.0),
        )
        components = statistical_morphology_loss(
            _stack_descriptors(candidate),
            make_same_init_reference(target),
            include_seed_variance=False,
        )
        self.assertAlmostEqual(float(components.scale), 0.0, places=7)

    def test_different_runner_has_no_same_checkpoint_argument(self):
        parameters = inspect.signature(run_different).parameters
        self.assertNotIn("same_checkpoint", parameters)
        self.assertNotIn("warm_start", parameters)
        self.assertNotIn("preflight_report", parameters)
        self.assertIn("seed", parameters)


class StatisticalGeometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = DescriptorConfig(
            roi=(0, 8, 0, 16),
            spacing_um=(1.0, 1.0, 1.0),
            yz_x_indices=tuple(range(16)),
            x_bins=16,
            window=5,
            beta=20.0,
            abs_epsilon=1.0e-4,
        )

        def fixture(z_size, y_size, x_size):
            z = jnp.arange(8)[:, None, None] // z_size
            y = jnp.arange(16)[None, :, None] // y_size
            x = jnp.arange(16)[None, None, :] // x_size
            labels = (7 * z + 3 * y + x) % 16
            return jax.nn.one_hot(labels, 16, dtype=jnp.float32)

        cls.square_eta = fixture(2, 2, 2)
        cls.columnar_eta = fixture(4, 1, 1)
        cls.square = describe_statistical_volume(cls.square_eta, cls.config)
        cls.columnar = describe_statistical_volume(cls.columnar_eta, cls.config)

    def test_xz_yz_profiles_have_fixed_axis_semantics(self):
        self.assertEqual(self.square.aspect_xz_by_x.shape, (16,))
        self.assertEqual(self.square.aspect_yz_by_x.shape, (16,))
        self.assertEqual(self.square.agi_zxy.shape, (3,))
        self.assertGreater(float(jnp.mean(self.columnar.aspect_xz_by_x)), 0.0)
        self.assertGreater(float(jnp.mean(self.columnar.aspect_yz_by_x)), 0.0)
        xy = describe_xy_holdout(self.square_eta, self.config)
        self.assertEqual(xy.density_by_z.shape, (8,))
        self.assertEqual(xy.agi_yx.shape, (2,))

    def test_square_has_lower_equiaxed_aspect_loss_than_columnar(self):
        reference = make_equiaxed_design_reference(
            _stack_descriptors(self.square, self.square)
        )
        square_loss = statistical_morphology_loss(
            _stack_descriptors(self.square), reference, include_seed_variance=False
        ).aspect
        columnar_loss = statistical_morphology_loss(
            _stack_descriptors(self.columnar), reference, include_seed_variance=False
        ).aspect
        self.assertLess(float(square_loss), float(columnar_loss))

    def test_deleting_boundaries_triggers_density_and_validity_guards(self):
        no_boundaries = jax.nn.one_hot(
            jnp.zeros((8, 16, 16), jnp.int32), 16, dtype=jnp.float32
        )
        deleted = describe_statistical_volume(no_boundaries, self.config)
        components = statistical_morphology_loss(
            _stack_descriptors(deleted),
            make_same_init_reference(self.square),
            include_seed_variance=False,
        )
        self.assertGreater(float(components.density), 1.0)
        self.assertGreater(float(components.validity), 0.0)

    def test_complete_descriptor_loss_is_jittable_and_differentiable(self):
        reference = make_same_init_reference(self.square)

        def loss(eta):
            descriptor = describe_statistical_batch(eta[None], self.config)
            return statistical_morphology_loss(
                descriptor, reference, include_seed_variance=False
            ).total

        eta = 0.9 * self.columnar_eta + 0.1 / self.columnar_eta.shape[-1]
        value, gradient = jax.jit(jax.value_and_grad(loss))(eta)
        self.assertTrue(np.isfinite(float(value)))
        self.assertTrue(np.all(np.isfinite(np.asarray(gradient))))
        self.assertGreater(float(jnp.linalg.norm(gradient)), 0.0)

    def test_evenly_spaced_yz_indices(self):
        indices = evenly_spaced_indices(5, 37, 16)
        self.assertEqual(len(indices), 16)
        self.assertEqual(indices[0], 5)
        self.assertEqual(indices[-1], 36)
        self.assertEqual(len(set(indices)), 16)

    def test_identifiability_profiles_are_finite_and_control_aligned(self):
        config = DescriptorConfig(
            roi=(0, 8, 0, 16),
            spacing_um=(1.0, 1.0, 1.0),
            yz_x_indices=tuple(range(16)),
            x_bins=16,
            window=5,
            beta=20.0,
            abs_epsilon=1.0e-4,
            cld_bin_centers_um=tuple(float(value) for value in range(1, 9)),
            cld_bandwidth_um=1.0,
        )
        descriptor = describe_statistical_volume(self.square_eta, config)
        profiles = describe_identifiability_profiles(
            self.square_eta, config, x_bins=4
        )
        self.assertEqual(profiles.local_log_mean_scale_by_x.shape, (4,))
        self.assertEqual(profiles.local_log_density_by_x.shape, (4,))
        self.assertEqual(profiles.local_cld_cdf_by_x.shape, (4, 3, 8))
        leaves = jax.tree_util.tree_leaves(profiles)
        self.assertTrue(all(np.all(np.isfinite(np.asarray(x))) for x in leaves))
        groups = identifiability_feature_groups(
            descriptor,
            profiles,
            target_validity_xz=descriptor.validity_xz_by_x,
            target_validity_yz=descriptor.validity_yz_by_x,
        )
        self.assertTrue(
            all(
                np.all(np.isfinite(np.asarray(value)))
                for value in jax.tree_util.tree_leaves(groups)
            )
        )


class MeltCoverageTest(unittest.TestCase):
    def test_100_200_300_power_coverage_is_monotone(self):
        class FakeProblem:
            num_steps = 1

            @staticmethod
            def get_temperature(step, power_schedule):
                temperature = 5.0 * power_schedule[step] + 723.0
                return jnp.full(
                    (reduced.NZ * reduced.NY * reduced.NX, 1), temperature
                )

        roi = (0, reduced.NZ, 0, reduced.NX)

        def coverage(power):
            schedule = jnp.full((2,), power)
            return differentiable_melt_coverage(
                FakeProblem(), schedule, roi, x_bins=16, stride=1
            ).total

        values = np.asarray(jax.vmap(coverage)(jnp.asarray((100.0, 200.0, 300.0))))
        self.assertLess(values[0], values[1])
        self.assertLess(values[1], values[2])
        gradient = jax.grad(coverage)(jnp.asarray(200.0))
        self.assertTrue(np.isfinite(float(gradient)))
        self.assertGreater(float(gradient), 0.0)


class PowerControlTest(unittest.TestCase):
    def test_eight_control_target_lies_exactly_in_search_space(self):
        time = jnp.linspace(0.0, reduced.TOTAL_TIME, reduced.NUM_STEPS + 1)
        controls = target_power_control_values(time)
        target = eight_control_target_power(time)
        control_times = power_control_times(time)
        np.testing.assert_allclose(
            interpolate_power_controls(controls, control_times),
            controls,
            rtol=2.0e-5,
            atol=2.0e-4,
        )
        self.assertAlmostEqual(float(control_times[-1]), reduced.T_OFF, places=10)
        cooling = np.asarray(target)[np.asarray(time) > reduced.T_OFF]
        np.testing.assert_allclose(cooling, float(controls[-1]), rtol=1.0e-6)
        self.assertEqual(controls.shape, (8,))

    def test_control_schedule_is_bounded_and_differentiable(self):
        time = jnp.linspace(0.0, reduced.TOTAL_TIME, 101)
        logits = initialize_power_controls(jax.random.PRNGKey(7))
        controls = power_control_values(logits)
        schedule = power_from_control_logits(logits, time)
        direct = interpolate_power_controls(controls, time)
        np.testing.assert_allclose(schedule, direct)
        self.assertGreaterEqual(float(jnp.min(schedule)), reduced.POWER_MIN)
        self.assertLessEqual(float(jnp.max(schedule)), reduced.POWER_MAX)
        gradient = jax.grad(lambda value: jnp.mean(power_from_control_logits(value, time)))(logits)
        self.assertTrue(np.all(np.isfinite(np.asarray(gradient))))
        self.assertGreater(float(jnp.linalg.norm(gradient)), 0.0)
        self.assertEqual(power_control_times(time).shape, (8,))

    def test_physical_control_logit_round_trip(self):
        controls = jnp.asarray((101.0, 125.0, 175.0, 200.0, 225.0, 275.0, 299.0))
        np.testing.assert_allclose(
            power_control_values(power_control_logits(controls)),
            controls,
            rtol=1.0e-6,
            atol=2.0e-5,
        )


if __name__ == "__main__":
    unittest.main()
