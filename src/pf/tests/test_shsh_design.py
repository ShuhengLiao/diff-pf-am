import unittest
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from orix.quaternion import symmetry

from src.pf.shsh_design.descriptors import (
    Descriptor,
    descriptor_loss,
    fft_correlations,
    hybrid_three_point_variogram,
    mean_variation,
)
from src.pf.shsh_design.descriptors_3d import (
    SliceIndices,
    aggregate_orthogonal_descriptors,
    make_slice_indices,
    orthogonal_raw_components,
    plane_sections,
)
from src.pf.shsh_design.problem import initialize_mlp, mlp_power
from src.pf.shsh_design.optimize import (
    load_training_checkpoint,
    normalize_loss_components,
    save_checkpoint,
)
from src.pf.shsh_design.shsh import eta_to_shsh, orientation_basis, shsh_n8


jax.config.update("jax_enable_x64", True)


QUATERNIONS = np.asarray(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.9238795325112867, 0.3826834323650898, 0.0, 0.0],
        [0.8, 0.2, -0.3, 0.458257569495584],
        [
            0.18257418583505536,
            -0.3651483716701107,
            0.5477225575051661,
            -0.7302967433402214,
        ],
    ]
)
QUATERNIONS /= np.linalg.norm(QUATERNIONS, axis=1, keepdims=True)

# Generated from the MCRpy origin/ps n=8 cubic coefficient table and formulas.
SHSH_GOLDEN = np.asarray(
    [
        [
            0.67523723711715422,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        [
            0.11253953951974205,
            0.0,
            -6.3184050005937742e-15,
            0.0,
            -0.33289644727554435,
            0.0,
            2.3793038936639754e-13,
            0.57659356034018783,
            0.0,
        ],
        [
            -0.19499029682675550,
            -0.28796620138167345,
            0.046655472256457400,
            0.0098894160467029972,
            0.033431253204433825,
            -0.025777875137587281,
            -0.091931381227030817,
            0.29851459136619246,
            -0.48309476927802381,
        ],
        [
            -0.075426500264446417,
            -0.043392659007529782,
            -0.30374861305126832,
            0.11282091341857391,
            0.43178888521318026,
            0.095671820382274064,
            0.32528418930089220,
            0.091844947567029142,
            -0.18314319901805939,
        ],
    ]
)


def quaternion_product(left, right):
    w1, x1, y1, z1 = np.moveaxis(left, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(right, -1, 0)
    return np.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        axis=-1,
    )


class ShshTest(unittest.TestCase):
    def test_float64_matches_origin_ps_golden_values(self):
        actual = np.asarray(shsh_n8(jnp.asarray(QUATERNIONS, jnp.float64)))
        np.testing.assert_allclose(actual, SHSH_GOLDEN, rtol=0.0, atol=1.0e-10)

    def test_float32_matches_origin_ps_golden_values(self):
        actual = np.asarray(shsh_n8(jnp.asarray(QUATERNIONS, jnp.float32)))
        np.testing.assert_allclose(actual, SHSH_GOLDEN, rtol=0.0, atol=1.0e-5)

    def test_quaternion_sign_and_cubic_equivalents_are_invariant(self):
        quaternion = QUATERNIONS[2]
        reference = np.asarray(shsh_n8(jnp.asarray(quaternion)))
        sign_equivalent = np.asarray(shsh_n8(jnp.asarray(-quaternion)))
        np.testing.assert_allclose(
            sign_equivalent, reference, rtol=0.0, atol=1.0e-10
        )

        cubic_operations = np.asarray(symmetry.O.data)
        equivalents = quaternion_product(quaternion, cubic_operations)
        actual = np.asarray(shsh_n8(jnp.asarray(equivalents)))
        np.testing.assert_allclose(
            actual,
            np.broadcast_to(reference, actual.shape),
            rtol=0.0,
            atol=1.0e-10,
        )


class DescriptorTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.field = rng.normal(size=(17, 19, 3))

    def test_fft_correlations_match_periodic_brute_force(self):
        radius = 2
        actual = np.asarray(
            fft_correlations(jnp.asarray(self.field), radius=radius)
        )
        expected = []
        for mode_from in range(self.field.shape[-1]):
            for mode_to in range(mode_from + 1):
                rows = []
                for dz in range(-radius, radius + 1):
                    row = []
                    for dx in range(-radius, radius + 1):
                        shifted = np.roll(
                            self.field[..., mode_to],
                            shift=(dz, dx),
                            axis=(0, 1),
                        )
                        row.append(
                            np.mean(self.field[..., mode_from] * shifted)
                        )
                    rows.append(row)
                expected.append(rows)
        np.testing.assert_allclose(
            actual, np.asarray(expected), rtol=0.0, atol=1.0e-11
        )

    def test_hybrid_variogram_matches_direct_eq21_loops(self):
        limit = 3
        actual = np.asarray(
            hybrid_three_point_variogram(
                jnp.asarray(self.field), limit=limit
            )
        )
        lags = [
            (dz, dx) for dz in range(limit) for dx in range(limit)
        ] + [
            (dz, -minus_dx)
            for dz in range(1, limit)
            for minus_dx in range(1, limit)
        ]
        expected = []
        for mode in range(self.field.shape[-1]):
            increments = []
            for dz, dx in lags:
                shifted = np.roll(
                    self.field[..., mode],
                    shift=(-dz, -dx),
                    axis=(0, 1),
                )
                increments.append(
                    np.abs(shifted - self.field[..., mode]).reshape(-1)
                )
            increments = np.stack(increments, axis=-1)
            expected.append(
                0.5 * increments.T @ increments / increments.shape[0]
            )
        np.testing.assert_allclose(
            actual, np.asarray(expected), rtol=0.0, atol=1.0e-11
        )

    def test_mean_variation_matches_periodic_finite_differences(self):
        expected = np.mean(
            np.abs(np.roll(self.field, -1, axis=0) - self.field)
            + np.abs(np.roll(self.field, -1, axis=1) - self.field),
            axis=(0, 1),
        )
        actual = np.asarray(mean_variation(jnp.asarray(self.field)))
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1.0e-12)

    def test_eta_jvp_matches_finite_difference(self):
        basis = orientation_basis(QUATERNIONS[:3], dtype=jnp.float64)
        rng = np.random.default_rng(11)
        eta = jnp.asarray(rng.uniform(0.2, 1.1, size=(17, 19, 3)))
        tangent = jnp.asarray(rng.normal(size=eta.shape))

        def scalar_descriptor(value):
            field = eta_to_shsh(value, basis)
            correlations = fft_correlations(field, radius=2)
            variogram = hybrid_three_point_variogram(field, limit=3)
            variation = mean_variation(field)
            return (
                jnp.sum(correlations**2)
                + 0.1 * jnp.sum(variogram**2)
                + 0.5 * jnp.sum(variation**2)
            )

        _, jvp = jax.jvp(scalar_descriptor, (eta,), (tangent,))
        epsilon = 1.0e-5
        finite_difference = (
            scalar_descriptor(eta + epsilon * tangent)
            - scalar_descriptor(eta - epsilon * tangent)
        ) / (2.0 * epsilon)
        self.assertTrue(np.isfinite(float(jvp)))
        self.assertNotEqual(float(jvp), 0.0)
        np.testing.assert_allclose(
            np.asarray(jvp),
            np.asarray(finite_difference),
            rtol=1.0e-4,
            atol=2.0e-6,
        )

    def test_mlp_parameter_jvp_matches_finite_difference(self):
        basis = orientation_basis(QUATERNIONS[:3], dtype=jnp.float64)
        parameters = initialize_mlp(jax.random.PRNGKey(3), layers=(1, 5, 3))
        parameters = jax.tree_util.tree_map(
            lambda value: value.astype(jnp.float64), parameters
        )
        direction = jax.tree_util.tree_map(
            lambda value: jnp.ones_like(value) * 0.01, parameters
        )
        time_grid = jnp.linspace(0.0, 7.0e-4, 21)
        base = jnp.asarray(
            np.random.default_rng(13).uniform(
                0.3, 0.9, size=(17, 19, 3)
            )
        )
        spatial_direction = jnp.asarray(
            np.random.default_rng(17).normal(
                size=(17, 19, 3)
            )
        )

        def scalar_descriptor(current_parameters):
            power = mlp_power(current_parameters, time_grid)
            eta = base + 1.0e-4 * jnp.mean(power) * spatial_direction
            field = eta_to_shsh(eta, basis)
            return (
                jnp.sum(fft_correlations(field, radius=2) ** 2)
                + 0.1
                * jnp.sum(
                    hybrid_three_point_variogram(field, limit=3) ** 2
                )
                + jnp.sum(mean_variation(field) ** 2)
            )

        _, jvp = jax.jvp(
            scalar_descriptor, (parameters,), (direction,)
        )
        epsilon = 1.0e-4
        plus = jax.tree_util.tree_map(
            lambda value, delta: value + epsilon * delta,
            parameters,
            direction,
        )
        minus = jax.tree_util.tree_map(
            lambda value, delta: value - epsilon * delta,
            parameters,
            direction,
        )
        finite_difference = (
            scalar_descriptor(plus) - scalar_descriptor(minus)
        ) / (2.0 * epsilon)
        self.assertTrue(np.isfinite(float(jvp)))
        self.assertNotEqual(float(jvp), 0.0)
        np.testing.assert_allclose(
            np.asarray(jvp),
            np.asarray(finite_difference),
            rtol=3.0e-5,
            atol=2.0e-6,
        )

    def test_identical_descriptors_have_exactly_zero_loss(self):
        descriptor = Descriptor(
            correlations=jnp.asarray(self.field[..., 0]),
            variogram=jnp.asarray(self.field[..., 1]),
            variation=jnp.mean(jnp.asarray(self.field), axis=(0, 1)),
        )
        terms = descriptor_loss(descriptor, descriptor)
        self.assertEqual(float(terms.total), 0.0)

    def test_fixed_initial_loss_normalization(self):
        initial = jnp.asarray([2.0e-4, 3.0e-7, 5.0e-5])
        total, normalized, scales = normalize_loss_components(
            initial,
            initial,
        )
        np.testing.assert_allclose(
            np.asarray(normalized), np.ones(3), rtol=0.0, atol=0.0
        )
        self.assertEqual(float(total), 1.0)
        np.testing.assert_allclose(
            np.asarray(scales), np.asarray(initial), rtol=0.0, atol=0.0
        )

        gradient = jax.grad(
            lambda components: normalize_loss_components(
                components,
                initial,
            )[0]
        )(initial)
        self.assertTrue(np.all(np.isfinite(np.asarray(gradient))))
        self.assertTrue(np.all(np.asarray(gradient) > 0.0))

    def test_checkpoint_round_trips_adam_moments(self):
        parameters = {
            "weights": jnp.asarray([1.0, -2.0]),
        }
        optimizer = optax.adam(1.0e-2)
        optimizer_state = optimizer.init(parameters)
        gradients = jax.tree_util.tree_map(jnp.ones_like, parameters)
        updates, optimizer_state = optimizer.update(
            gradients,
            optimizer_state,
            parameters,
        )
        parameters = optax.apply_updates(parameters, updates)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pkl"
            save_checkpoint(
                path,
                parameters,
                iteration=7,
                loss=0.25,
                optimizer_state=optimizer_state,
            )
            loaded_parameters, loaded_state, metadata = (
                load_training_checkpoint(path)
            )

        self.assertEqual(metadata["checkpoint_version"], 2)
        self.assertEqual(metadata["iteration"], 7)
        self.assertEqual(metadata["loss"], 0.25)
        self.assertTrue(metadata["optimizer_state_available"])
        np.testing.assert_allclose(
            np.asarray(loaded_parameters["weights"]),
            np.asarray(parameters["weights"]),
            rtol=0.0,
            atol=0.0,
        )
        original_leaves = jax.tree_util.tree_leaves(optimizer_state)
        loaded_leaves = jax.tree_util.tree_leaves(loaded_state)
        self.assertEqual(len(original_leaves), len(loaded_leaves))
        for original, loaded in zip(original_leaves, loaded_leaves):
            np.testing.assert_allclose(
                np.asarray(loaded),
                np.asarray(original),
                rtol=0.0,
                atol=0.0,
            )

        next_original, _ = optimizer.update(
            gradients,
            optimizer_state,
            parameters,
        )
        next_loaded, _ = optimizer.update(
            gradients,
            loaded_state,
            loaded_parameters,
        )
        np.testing.assert_allclose(
            np.asarray(next_loaded["weights"]),
            np.asarray(next_original["weights"]),
            rtol=0.0,
            atol=0.0,
        )


class OrthogonalDescriptorTest(unittest.TestCase):
    def test_sampled_and_full_slice_counts(self):
        shape = (24, 32, 96, 20)
        roi = (3, 24, 0, 96)
        sampled = make_slice_indices(shape, roi, full=False)
        full = make_slice_indices(shape, roi, full=True)
        self.assertEqual(len(sampled.xz), 32)
        self.assertEqual(len(sampled.yz), 16)
        self.assertEqual(len(sampled.xy), 12)
        self.assertEqual(len(full.xz), 32)
        self.assertEqual(len(full.yz), 96)
        self.assertEqual(len(full.xy), 21)
        self.assertEqual(len(set(sampled.yz)), len(sampled.yz))
        self.assertEqual(len(set(sampled.xy)), len(sampled.xy))

    def test_plane_sections_follow_physical_axes(self):
        field = np.arange(5 * 6 * 7 * 2).reshape(5, 6, 7, 2)
        roi = (1, 5, 2, 7)
        xz = np.asarray(
            plane_sections(jnp.asarray(field), roi, "xz", (1, 4))
        )
        yz = np.asarray(
            plane_sections(jnp.asarray(field), roi, "yz", (0, 3))
        )
        xy = np.asarray(
            plane_sections(jnp.asarray(field), roi, "xy", (0, 2))
        )
        np.testing.assert_array_equal(
            xz,
            np.stack(
                (
                    field[1:5, 1, 2:7, :],
                    field[1:5, 4, 2:7, :],
                )
            ),
        )
        np.testing.assert_array_equal(
            yz,
            np.stack(
                (
                    field[1:5, :, 2, :],
                    field[1:5, :, 5, :],
                )
            ),
        )
        np.testing.assert_array_equal(
            xy,
            np.stack(
                (
                    field[1, :, 2:7, :],
                    field[3, :, 2:7, :],
                )
            ),
        )

    def test_identical_orthogonal_descriptors_have_zero_components(self):
        rng = np.random.default_rng(23)
        eta = jnp.asarray(
            rng.uniform(0.2, 1.0, size=(17, 17, 17, 3)),
            dtype=jnp.float64,
        )
        basis = orientation_basis(QUATERNIONS[:3], dtype=jnp.float64)
        descriptor = aggregate_orthogonal_descriptors(
            eta,
            basis,
            eta.shape,
            (0, 17, 0, 17),
            SliceIndices(xz=(8,), yz=(8,), xy=(8,)),
        )
        components = orthogonal_raw_components(descriptor, descriptor)
        np.testing.assert_array_equal(
            np.asarray(components),
            np.zeros((3, 3)),
        )

    def test_all_planes_contribute_finite_nonzero_gradient(self):
        rng = np.random.default_rng(29)
        eta = jnp.asarray(
            rng.uniform(0.2, 1.0, size=(5, 6, 7, 3)),
            dtype=jnp.float64,
        )
        basis = orientation_basis(QUATERNIONS[:3], dtype=jnp.float64)
        roi = (0, 5, 0, 7)

        def section_energy(value):
            field = eta_to_shsh(value, basis)
            total = jnp.asarray(0.0, dtype=value.dtype)
            for plane, indices in (
                ("xz", (1, 4)),
                ("yz", (1, 5)),
                ("xy", (1, 3)),
            ):
                total = total + jnp.sum(
                    plane_sections(field, roi, plane, indices) ** 2
                )
            return total

        gradient = jax.grad(section_energy)(eta)
        self.assertTrue(np.all(np.isfinite(np.asarray(gradient))))
        self.assertGreater(float(jnp.linalg.norm(gradient)), 0.0)


if __name__ == "__main__":
    unittest.main()
