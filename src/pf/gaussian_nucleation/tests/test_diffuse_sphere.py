import ast
from pathlib import Path
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.config import GaussianModelConfig
from src.pf.gaussian_nucleation.diffuse_sphere.config import (
    GaussianDiffuseSphereConfig,
)
from src.pf.gaussian_nucleation.diffuse_sphere.implantation import (
    apply_diffuse_sphere,
    scatter_event_contributions,
    smooth_norm_cap,
)
from src.pf.gaussian_nucleation.diffuse_sphere.stencil import (
    build_diffuse_sphere_stencil,
)
from src.pf.gaussian_nucleation.diffuse_sphere.threshold import (
    diffuse_sphere_event_step,
    initialize_lifecycle,
)
from src.pf.gaussian_nucleation.tests.helpers import manual_bank


class DiffuseSphereTests(unittest.TestCase):
    shape = (11, 11, 11)
    cells = int(np.prod(shape))
    config = GaussianModelConfig(
        grid_shape=shape,
        spacing=(0.002, 0.002, 0.002),
        dt=2e-7,
        num_orientations=3,
    )
    sphere = GaussianDiffuseSphereConfig(
        radius_um=5.0,
        interface_width_um=3.3973028517732513,
        closure_undercooling_K=67.0,
        site_chunk_size=2,
    )

    def index(self, z, y, x):
        return int(np.ravel_multi_index((z, y, x), self.shape))

    def stencil(self, sites, orientations=None, priorities=None):
        if orientations is None:
            orientations = list(range(1, len(sites) + 1))
        if priorities is None:
            priorities = [0.5] * len(sites)
        bank = manual_bank(
            self.shape,
            sites,
            [10.0] * len(sites),
            orientations,
            priorities,
        )
        return build_diffuse_sphere_stencil(
            self.config, bank, self.sphere, dtype=jnp.float64
        )

    def test_stencil_is_radial_and_boundary_does_not_wrap(self):
        center = self.index(5, 5, 5)
        stencil = self.stencil([center], [1])
        target = np.asarray(stencil.target_cell_indices[0])
        weight = np.asarray(stencil.kernel_weights[0])
        by_target = dict(zip(target.tolist(), weight.tolist()))
        self.assertAlmostEqual(by_target[center], 1.0)
        self.assertAlmostEqual(
            by_target[self.index(5, 5, 6)],
            by_target[self.index(5, 6, 5)],
        )

        corner = self.index(0, 0, 0)
        corner_stencil = self.stencil([corner], [1])
        valid_target = np.asarray(
            corner_stencil.target_cell_indices[0]
        )[np.asarray(corner_stencil.target_valid[0])]
        self.assertNotIn(self.index(10, 10, 10), valid_target.tolist())
        self.assertLess(valid_target.size, target.size)

    def test_stencil_is_canonical_and_priority_independent(self):
        left = self.index(5, 5, 4)
        right = self.index(5, 5, 6)
        first = self.stencil(
            [right, left], [2, 1], priorities=[0.1, 0.9]
        )
        second = self.stencil(
            [left, right], [1, 2], priorities=[0.7, 0.2]
        )
        for field in (
            "site_linear_indices",
            "raw_thresholds",
            "orientations",
            "target_cell_indices",
            "kernel_weights",
            "target_valid",
        ):
            np.testing.assert_array_equal(
                np.asarray(getattr(first, field)),
                np.asarray(getattr(second, field)),
            )

    def test_shifted_event_arms_reports_raw_and_implants_once(self):
        center = self.index(5, 5, 5)
        stencil = self.stencil([center], [1])
        eta = jnp.zeros((self.cells, 3), dtype=jnp.float64)
        hard, soft = initialize_lifecycle(stencil, eta.dtype)

        hard, soft, _, diagnostic = diffuse_sphere_event_step(
            eta,
            jnp.full((self.cells,), 1620.0),
            jnp.full((self.cells,), 1615.0),
            hard,
            soft,
            stencil,
            self.config,
            self.sphere,
        )
        self.assertTrue(bool(np.asarray(hard.armed)[0]))
        self.assertFalse(bool(np.asarray(diagnostic.implant_event_hard)[0]))

        hard, soft, _, diagnostic = diffuse_sphere_event_step(
            eta,
            jnp.full((self.cells,), 1615.0),
            jnp.full((self.cells,), 1598.0),
            hard,
            soft,
            stencil,
            self.config,
            self.sphere,
        )
        self.assertTrue(
            bool(np.asarray(diagnostic.raw_gaussian_trigger)[0])
        )
        self.assertFalse(bool(np.asarray(diagnostic.implant_event_hard)[0]))

        hard, soft, _, diagnostic = diffuse_sphere_event_step(
            eta,
            jnp.full((self.cells,), 1598.0),
            jnp.full((self.cells,), 1531.0),
            hard,
            soft,
            stencil,
            self.config,
            self.sphere,
        )
        self.assertTrue(bool(np.asarray(diagnostic.implant_event_hard)[0]))
        self.assertTrue(bool(np.asarray(hard.implanted)[0]))

        hard, soft, _, diagnostic = diffuse_sphere_event_step(
            eta,
            jnp.full((self.cells,), 1531.0),
            jnp.full((self.cells,), 1500.0),
            hard,
            soft,
            stencil,
            self.config,
            self.sphere,
        )
        self.assertFalse(bool(np.asarray(diagnostic.implant_event_hard)[0]))

    def test_linear_scatter_jvp_matches_reference(self):
        left = self.index(5, 5, 4)
        right = self.index(5, 5, 6)
        stencil = self.stencil([left, right], [1, 2])
        amplitude = jnp.asarray([0.2, 0.7], dtype=jnp.float64)
        tangent = jnp.asarray([0.3, -0.4], dtype=jnp.float64)

        def scatter(values):
            return scatter_event_contributions(
                values,
                jnp.ones_like(values),
                stencil,
                jnp.float64,
            )[0]

        _, jvp = jax.jvp(scatter, (amplitude,), (tangent,))
        expected = np.zeros((self.cells, 3), dtype=np.float64)
        for site in range(2):
            targets = np.asarray(stencil.target_cell_indices[site])
            weights = np.asarray(stencil.kernel_weights[site])
            valid = np.asarray(stencil.target_valid[site])
            np.add.at(
                expected[:, int(np.asarray(stencil.orientations[site]))],
                targets[valid],
                tangent[site] * weights[valid],
            )
        np.testing.assert_allclose(
            np.asarray(jvp), expected, rtol=1e-12, atol=1e-12
        )

    def test_norm_cap_jvp_matches_float64_centered_difference(self):
        contribution = jnp.asarray(
            [[0.8, 0.7, 0.0], [0.2, 0.0, 0.1]],
            dtype=jnp.float64,
        )
        direction = jnp.asarray(
            [[0.3, -0.2, 0.1], [-0.1, 0.2, 0.4]],
            dtype=jnp.float64,
        )

        def result(values):
            capped_mass, field, _, _ = smooth_norm_cap(
                values, self.sphere
            )
            return jnp.concatenate((capped_mass, jnp.ravel(field)))

        _, jvp = jax.jvp(result, (contribution,), (direction,))
        step = 1e-5
        finite_difference = (
            result(contribution + step * direction)
            - result(contribution - step * direction)
        ) / (2.0 * step)
        np.testing.assert_allclose(
            np.asarray(jvp),
            np.asarray(finite_difference),
            rtol=2e-8,
            atol=2e-8,
        )

    def test_hard_forward_matches_numpy_reference_and_q_is_bounded(self):
        left = self.index(5, 5, 4)
        right = self.index(5, 5, 6)
        stencil = self.stencil([left, right], [1, 2])
        eta = jnp.zeros((self.cells, 3), dtype=jnp.float64)
        event_hard = jnp.asarray([True, True])
        event_hard = jnp.pad(
            event_hard,
            (0, stencil.num_padded_sites - event_hard.size),
        )
        event_soft = jnp.full_like(event_hard, 0.37, dtype=jnp.float64)
        eta_next, diagnostic = apply_diffuse_sphere(
            eta, event_hard, event_soft, stencil, self.sphere
        )

        contribution = np.zeros((self.cells, 3), dtype=np.float64)
        for site in range(2):
            valid = np.asarray(stencil.target_valid[site])
            targets = np.asarray(stencil.target_cell_indices[site])[valid]
            weights = np.asarray(stencil.kernel_weights[site])[valid]
            np.add.at(
                contribution[:, int(np.asarray(stencil.orientations[site]))],
                targets,
                weights,
            )
        mass = contribution.sum(axis=1)
        norm = np.sqrt(
            np.sum(contribution**2, axis=1)
            + self.sphere.normalization_epsilon**2
        )
        denominator_mass = 1.0 + self.sphere.normalization_tau * np.logaddexp(
            0.0, (mass - 1.0) / self.sphere.normalization_tau
        )
        denominator_norm = 1.0 + self.sphere.normalization_tau * np.logaddexp(
            0.0, (norm - 1.0) / self.sphere.normalization_tau
        )
        expected = contribution / denominator_norm[:, None]
        np.testing.assert_allclose(
            np.asarray(eta_next), expected, rtol=2e-12, atol=2e-12
        )
        self.assertLessEqual(
            float(np.max(np.asarray(diagnostic.q_after))), 1.0 + 1e-10
        )
        self.assertGreater(
            int(np.count_nonzero(np.asarray(diagnostic.overlap_hard))), 0
        )

    def test_implantation_module_has_no_discrete_conflict_dependencies(self):
        source_path = (
            Path(__file__).parents[1]
            / "diffuse_sphere"
            / "implantation.py"
        )
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        forbidden = {
            "priority",
            "winner",
            "cube27",
            "conflict",
            "nucleus_strength",
        }
        identifiers = {
            node.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Name)
        }
        attributes = {
            node.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
        }
        imports = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.Import, ast.ImportFrom))
            for alias in node.names
        }
        self.assertFalse(forbidden & (identifiers | attributes | imports))


if __name__ == "__main__":
    unittest.main()
