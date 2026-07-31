import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.shsh_design.descriptors_3d import PLANE_NAMES, SliceIndices
from src.pf.vgg_design import config, experiment, orthogonal_vgg_bridge
from src.pf.vgg_design.hybrid_smoke import (
    _microbatch_candidates,
    _safe_cosine,
)
from src.pf.vgg_design.orthogonal_boundaries import (
    VGG_INPUT_SHAPES,
    expected_boundary_shapes,
    hard_orthogonal_boundaries,
    plane_eta_sections,
    selected_slice_indices,
    soft_orthogonal_boundaries,
)
from src.pf.vgg_design.orthogonal_experiment import (
    _sigmoid_sensitivity,
    beta_for_iteration,
    validated_stage_name,
)


class OrthogonalBoundaryTest(unittest.TestCase):
    def setUp(self):
        self.shape = (3, 4, 5, 2)
        self.roi = (1, 3, 1, 5)
        self.indices = SliceIndices(
            xz=(0, 3),
            yz=(0, 2, 3),
            xy=(0, 1),
        )
        self.eta = jnp.arange(
            np.prod(self.shape),
            dtype=jnp.float32,
        ).reshape(self.shape)

    def test_plane_extraction_uses_physical_image_axes(self):
        cropped = np.asarray(self.eta)[1:3, :, 1:5, :]
        expected = {
            "xz": np.moveaxis(cropped, 1, 0)[[0, 3]],
            "yz": np.moveaxis(cropped, 2, 0)[[0, 2, 3]],
            "xy": cropped[[0, 1]],
        }
        for plane in PLANE_NAMES:
            actual = plane_eta_sections(
                self.eta,
                self.roi,
                plane,
                getattr(self.indices, plane),
                shape=self.shape,
            )
            np.testing.assert_array_equal(
                np.asarray(actual),
                expected[plane],
            )

    def test_production_selection_and_shapes_are_fixed(self):
        roi = (3, 24, 0, 96)
        selected = selected_slice_indices(roi)
        full = selected_slice_indices(roi, full=True)
        self.assertEqual(
            tuple(len(getattr(selected, plane)) for plane in PLANE_NAMES),
            (32, 16, 12),
        )
        self.assertEqual(
            tuple(len(getattr(full, plane)) for plane in PLANE_NAMES),
            (32, 96, 21),
        )
        self.assertEqual(
            expected_boundary_shapes(roi, selected),
            {
                "xz": (32, 43, 193),
                "yz": (16, 43, 65),
                "xy": (12, 65, 193),
            },
        )
        self.assertEqual(
            VGG_INPUT_SHAPES,
            {
                "xz": (128, 880),
                "yz": (128, 293),
                "xy": (293, 880),
            },
        )

    def test_hard_shapes_follow_edge_centered_renderer(self):
        eta = jax.nn.one_hot(
            (jnp.arange(3 * 4 * 5).reshape(3, 4, 5) % 2),
            2,
            dtype=jnp.float32,
        )
        rendered = hard_orthogonal_boundaries(
            eta,
            self.roi,
            self.indices,
            shape=self.shape,
        )
        self.assertEqual(rendered.xz.shape, (2, 5, 9))
        self.assertEqual(rendered.yz.shape, (3, 5, 9))
        self.assertEqual(rendered.xy.shape, (2, 9, 9))

    def test_all_three_soft_planes_contribute_finite_gradients(self):
        eta = (
            0.1
            + jnp.sin(
                jnp.arange(np.prod(self.shape), dtype=jnp.float32) * 0.37
            )
        ).reshape(self.shape)

        for plane in PLANE_NAMES:
            def loss(values):
                rendered = soft_orthogonal_boundaries(
                    values,
                    self.roi,
                    self.indices,
                    20.0,
                    shape=self.shape,
                )
                observation = getattr(rendered, plane)
                weights = jnp.linspace(
                    0.2,
                    1.0,
                    observation.size,
                ).reshape(observation.shape)
                return jnp.vdot(observation, weights)

            gradient = np.asarray(jax.grad(loss)(eta))
            self.assertTrue(np.all(np.isfinite(gradient)), plane)
            self.assertTrue(np.any(gradient != 0.0), plane)


class OrthogonalVggAggregationTest(unittest.TestCase):
    def test_hybrid_loss_configuration_matches_image_probe(self):
        self.assertEqual(
            config.HYBRID_FEATURE_LAYERS,
            ("conv1_2", "conv2_2", "conv3_2"),
        )
        self.assertEqual(
            config.HYBRID_STYLE_LAYERS,
            ("conv1_1", "conv2_1", "conv3_1"),
        )
        self.assertEqual(
            config.HYBRID_OBSERVATION_SIGMAS,
            (0.0, 2.0, 6.0),
        )
        self.assertAlmostEqual(config.HYBRID_DICE_WEIGHT, 0.3)
        self.assertNotIn(
            "conv5_2",
            config.HYBRID_FEATURE_LAYERS
            + config.HYBRID_STYLE_LAYERS,
        )

    def test_reference_boundary_deletion_is_fixed_and_plane_specific(self):
        target = np.ones((4, 11, 13), dtype=np.float32)
        first = orthogonal_vgg_bridge._deleted_reference(target, 0)
        repeated = orthogonal_vgg_bridge._deleted_reference(target, 0)
        second_plane = orthogonal_vgg_bridge._deleted_reference(target, 1)
        np.testing.assert_array_equal(first, repeated)
        self.assertFalse(np.array_equal(first, second_plane))
        self.assertGreater(float(first.mean()), 0.4)
        self.assertLess(float(first.mean()), 0.6)

    def test_plane_means_have_equal_weight(self):
        values = np.asarray(
            [
                [1.0, 2.0, 3.0, 4.0, 5.0],
                [4.0, 5.0, 6.0, 7.0, 8.0],
                [10.0, 11.0, 12.0, 13.0, 14.0],
            ],
            dtype=np.float32,
        )
        aggregate = orthogonal_vgg_bridge.aggregate_plane_components(values)
        self.assertAlmostEqual(float(aggregate["total"]), 5.0)
        self.assertAlmostEqual(float(aggregate["vgg"]), 6.0)
        self.assertAlmostEqual(float(aggregate["dice"]), 7.0)
        self.assertAlmostEqual(float(aggregate["shallow_feature"]), 8.0)
        self.assertAlmostEqual(float(aggregate["shallow_style"]), 9.0)
        with self.assertRaises(ValueError):
            orthogonal_vgg_bridge.aggregate_plane_components(values[:2])

    def test_backward_gradients_include_one_third_plane_weight(self):
        fake_results = {
            plane: {
                **{
                    component: np.float32(index + component_index + 1)
                    for component_index, component in enumerate(
                        orthogonal_vgg_bridge.COMPONENT_NAMES
                    )
                },
                **{
                    f"per_slice_{component}": np.asarray(
                        [index + component_index + 1],
                        np.float32,
                    )
                    for component_index, component in enumerate(
                        orthogonal_vgg_bridge.COMPONENT_NAMES
                    )
                },
                "gradient": np.full((index + 1, 2, 2), index + 3, np.float32),
            }
            for index, plane in enumerate(PLANE_NAMES)
        }

        with mock.patch.object(
            orthogonal_vgg_bridge,
            "_plane_components_and_grad",
            side_effect=lambda plane, _values, _need_grad: fake_results[plane],
        ):
            boundaries = type(
                "Boundaries",
                (),
                {
                    plane: np.zeros((index + 1, 2, 2), np.float32)
                    for index, plane in enumerate(PLANE_NAMES)
                },
            )()
            result = orthogonal_vgg_bridge._components_and_grad(
                boundaries,
                need_grad=True,
            )

        for index, plane in enumerate(PLANE_NAMES):
            np.testing.assert_array_equal(
                getattr(result["gradients"], plane),
                fake_results[plane]["gradient"] / 3.0,
            )


class OrthogonalOptimizationContractTest(unittest.TestCase):
    def test_stage_name_matches_candidate_seed(self):
        self.assertEqual(
            validated_stage_name("same_init", 1),
            "same_init",
        )
        self.assertEqual(
            validated_stage_name("different_init", 2),
            "different_init",
        )
        with self.assertRaises(ValueError):
            validated_stage_name("same_init", 2)
        with self.assertRaises(ValueError):
            validated_stage_name("different_init", 3)

    def test_power_saturation_metrics_cover_both_bounds(self):
        metrics = _sigmoid_sensitivity(
            np.asarray([100.0, 101.0, 200.0, 299.0, 300.0])
        )
        self.assertAlmostEqual(
            metrics["fraction_at_or_below_101_w"],
            0.4,
        )
        self.assertAlmostEqual(
            metrics["fraction_at_or_above_299_w"],
            0.4,
        )

    def test_hybrid_optimizer_uses_fixed_learning_rate(self):
        self.assertAlmostEqual(
            config.HYBRID_ADAM_LEARNING_RATE,
            3.0e-4,
        )
        optimizer = experiment.make_fixed_optimizer(
            config.HYBRID_ADAM_LEARNING_RATE
        )
        parameters = {"value": jnp.asarray([1.0], dtype=jnp.float32)}
        state = optimizer.init(parameters)
        first, state = optimizer.update(
            {"value": jnp.asarray([1.0], dtype=jnp.float32)},
            state,
            parameters,
        )
        second, _ = optimizer.update(
            {"value": jnp.asarray([1.0], dtype=jnp.float32)},
            state,
            parameters,
        )
        np.testing.assert_allclose(
            first["value"],
            second["value"],
            rtol=1.0e-5,
        )
        with self.assertRaises(ValueError):
            experiment.make_fixed_optimizer(0.0)

    def test_hybrid_smoke_microbatch_fallback_order(self):
        self.assertEqual(_microbatch_candidates(4), (4, 2, 1))
        self.assertEqual(_microbatch_candidates(2), (2, 1))
        self.assertEqual(_microbatch_candidates(1), (1,))
        with self.assertRaises(ValueError):
            _microbatch_candidates(0)

    def test_safe_cosine_handles_alignment_and_zero(self):
        self.assertAlmostEqual(
            _safe_cosine(
                np.asarray([1.0, 2.0]),
                np.asarray([2.0, 4.0]),
            ),
            1.0,
        )
        self.assertEqual(
            _safe_cosine(np.zeros(2), np.ones(2)),
            0.0,
        )

    def test_scheduled_and_fixed_beta_modes(self):
        scheduled = [
            beta_for_iteration(index, 7, "scheduled")
            for index in range(7)
        ]
        self.assertEqual(
            scheduled,
            [10.0, 10.0, 20.0, 20.0, 50.0, 50.0, 100.0],
        )
        self.assertEqual(
            [
                beta_for_iteration(index, 7, "fixed100")
                for index in range(7)
            ],
            [100.0] * 7,
        )
        with self.assertRaises(ValueError):
            beta_for_iteration(0, 7, "unknown")


if __name__ == "__main__":
    unittest.main()
