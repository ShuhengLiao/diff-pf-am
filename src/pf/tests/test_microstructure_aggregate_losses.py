import unittest

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import spearmanr

from src.pf.microstructure.aggregate_3d import (
    aggregate_orthogonal_descriptors,
    aggregate_section_values,
    batched_directional_cld,
    extract_plane_sections,
    make_batched_line_geometry,
)
from src.pf.microstructure.descriptors_lineal import axis_cld
from src.pf.microstructure.descriptors_scalar import intercept_statistics
from src.pf.microstructure.edge_fields import (
    edge_fields_from_eta_section,
    edge_fields_from_orientation_ids,
)
from src.pf.microstructure.losses import (
    ensemble_variance,
    log_ratio_loss,
    normalized_mse,
    smooth_wasserstein1,
    tree_ensemble_variance,
    validity_weighted_mse,
)


class AggregateAndLossTest(unittest.TestCase):
    def test_three_plane_extraction_and_spacing(self):
        values = jnp.arange(3 * 4 * 5 * 2).reshape(3, 4, 5, 2)
        masks = jnp.ones((3, 4, 5))
        expected = {
            "xz": ((4, 3, 5, 2), (1.0, 3.0)),
            "yz": ((5, 3, 4, 2), (1.0, 2.0)),
            "xy": ((3, 4, 5, 2), (2.0, 3.0)),
        }
        for plane, (shape, spacing) in expected.items():
            sections = extract_plane_sections(values, masks, plane, (1.0, 2.0, 3.0))
            self.assertEqual(sections.values.shape, shape)
            self.assertEqual(sections.spacing, spacing)

    def test_equal_and_support_weighted_aggregation(self):
        values = {"metric": jnp.asarray([[1.0], [3.0], [9.0]])}
        support = jnp.asarray([1.0, 1.0, 8.0])
        result = aggregate_section_values(values, support)
        self.assertAlmostEqual(
            float(result.equal_mean["metric"][0]), 13.0 / 3.0, places=6
        )
        self.assertAlmostEqual(
            float(result.support_weighted_mean["metric"][0]), 7.6, places=6
        )
        self.assertGreater(float(result.equal_variance["metric"][0]), 0.0)
        self.assertGreater(float(result.support_weighted_variance["metric"][0]), 0.0)

    def test_orthogonal_map_supports_full_and_selected_sections(self):
        values = jnp.arange(3 * 4 * 5, dtype=jnp.float32).reshape(3, 4, 5)
        masks = jnp.ones_like(values)
        result = aggregate_orthogonal_descriptors(
            values,
            masks,
            (1.0, 2.0, 3.0),
            lambda section, mask, spacing: jnp.stack(
                (jnp.sum(section * mask), jnp.sum(mask), spacing[0] + spacing[1])
            ),
            indices={"xz": (0, 3), "yz": (1, 4), "xy": (0, 2)},
        )
        self.assertEqual(result.xz.per_section.shape, (2, 3))
        self.assertEqual(result.yz.per_section.shape, (2, 3))
        self.assertEqual(result.xy.per_section.shape, (2, 3))

    def test_batched_line_geometry_handles_different_masks(self):
        masks = np.ones((2, 13, 15), bool)
        masks[1, :3] = False
        geometry = make_batched_line_geometry(masks, (1.0, 1.0))
        boundary = jnp.zeros((2, 13, 15)).at[:, :, 7].set(1.0)
        result = batched_directional_cld(
            boundary,
            jnp.asarray(masks, jnp.float32),
            geometry,
            bin_centers=jnp.arange(1, 10, dtype=jnp.float32),
        )
        self.assertEqual(result.grouped_count_pdf.shape, (2, 6, 9))
        self.assertTrue(np.isfinite(np.asarray(result.grouped_count_pdf)).all())

    def test_loss_primitives_are_finite_and_differentiable(self):
        candidate = jnp.asarray([1.0, 2.0, 4.0])
        target = jnp.asarray([1.5, 1.8, 3.0])
        valid = jnp.asarray([1.0, 0.0, 1.0])
        self.assertTrue(np.isfinite(float(log_ratio_loss(candidate, target))))
        self.assertTrue(np.isfinite(float(validity_weighted_mse(candidate, target, valid))))
        self.assertTrue(np.isfinite(float(normalized_mse(candidate, target, initial=jnp.zeros(3)))))
        cdf = jnp.cumsum(candidate / candidate.sum())
        target_cdf = jnp.cumsum(target / target.sum())
        self.assertTrue(np.isfinite(float(smooth_wasserstein1(cdf, target_cdf, jnp.arange(3.0)))))
        self.assertGreater(float(ensemble_variance(jnp.stack((candidate, target)))), 0.0)
        self.assertGreater(
            float(
                tree_ensemble_variance(
                    {"x": jnp.stack((candidate, target))}
                )
            ),
            0.0,
        )
        gradient = jax.grad(lambda x: normalized_mse(x, target, initial=jnp.zeros(3)))(candidate)
        self.assertTrue(np.isfinite(np.asarray(gradient)).all())

    def test_beta_convergence_and_high_beta_near_tie_gradient(self):
        rows, columns = np.indices((8, 9))
        ids = (rows // 3) * 10 + columns // 3
        count = int(ids.max()) + 1
        hard = edge_fields_from_orientation_ids(ids, num_orientations=count)
        hard_stats = intercept_statistics(hard, (1.0, 1.0))
        hard_cld = axis_cld(
            hard,
            (1.0, 1.0),
            bin_centers=jnp.arange(1, 10, dtype=jnp.float32),
        ).axis1[0]
        one_hot = jax.nn.one_hot(ids, count, dtype=jnp.float32)
        errors = []
        agi_errors = []
        cld_errors = []
        for beta in (1.0, 5.0, 20.0):
            soft = edge_fields_from_eta_section(one_hot, beta=beta)
            stats = intercept_statistics(soft, (1.0, 1.0))
            errors.append(abs(float(stats.density - hard_stats.density)))
            agi_errors.append(
                abs(float(stats.agi_axis0 - hard_stats.agi_axis0))
                + abs(float(stats.agi_axis1 - hard_stats.agi_axis1))
            )
            cld = axis_cld(
                soft,
                (1.0, 1.0),
                bin_centers=jnp.arange(1, 10, dtype=jnp.float32),
            ).axis1[0]
            cld_errors.append(float(jnp.mean(jnp.abs(cld - hard_cld))))
        self.assertLess(errors[-1], errors[0])
        self.assertLess(agi_errors[-1], agi_errors[0])
        self.assertLess(cld_errors[-1], cld_errors[0])

        near_tie = jnp.stack(
            (
                0.5 + 0.01 * jnp.sin(jnp.arange(30).reshape(5, 6)),
                0.5 - 0.01 * jnp.sin(jnp.arange(30).reshape(5, 6)),
            ),
            axis=-1,
        )
        gradient = jax.grad(
            lambda eta: intercept_statistics(
                edge_fields_from_eta_section(eta, beta=100.0, abs_epsilon=1e-4),
                (1.0, 1.0),
            ).density
        )(near_tie)
        self.assertTrue(np.isfinite(np.asarray(gradient)).all())
        self.assertGreater(np.count_nonzero(np.asarray(gradient)), 0)

    def test_soft_gradient_ranks_hard_near_tie_perturbations(self):
        height = width = 8
        coordinates = jnp.arange(height * width).reshape(height, width)
        difference = 0.03 + 0.01 * jnp.sin(coordinates * 0.37)
        eta = jnp.stack((0.5 + difference, 0.5 - difference), axis=-1)

        def soft_density(values):
            return intercept_statistics(
                edge_fields_from_eta_section(
                    values, beta=20.0, abs_epsilon=1.0e-3
                ),
                (1.0, 1.0),
            ).density

        gradient = jax.grad(soft_density)(eta)
        masks = []
        for index in range(8):
            mask = np.zeros((height, width), np.float32)
            if index == 0:
                mask[3, 3] = 1
            elif index == 1:
                mask[3:5, 3] = 1
            elif index == 2:
                mask[2:5, 3] = 1
            elif index == 3:
                mask[2:5, 3:5] = 1
            elif index == 4:
                mask[1:7:2, 1:7:2] = 1
            elif index == 5:
                mask[:, ::2] = 1
            elif index == 6:
                mask[1:-1, 1:-1] = 1
            else:
                mask[np.indices((height, width)).sum(axis=0) % 2 == 0] = 1
            masks.append(mask)

        predicted = []
        observed = []
        for mask in masks:
            perturbation = jnp.stack((-jnp.asarray(mask), jnp.asarray(mask)), axis=-1) * 0.1
            predicted.append(float(jnp.vdot(gradient, perturbation)))
            ids = np.asarray(jnp.argmax(eta + perturbation, axis=-1))
            observed.append(
                float(
                    intercept_statistics(
                        edge_fields_from_orientation_ids(
                            ids, num_orientations=2
                        ),
                        (1.0, 1.0),
                    ).density
                )
            )
        rank_correlation = float(spearmanr(predicted, observed).statistic)
        self.assertGreater(rank_correlation, 0.5)


if __name__ == "__main__":
    unittest.main()
