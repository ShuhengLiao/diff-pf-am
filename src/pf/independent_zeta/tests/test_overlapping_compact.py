from math import prod
import unittest

import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.bank import (
    CompactSphereBank,
    build_compact_sphere_bank,
)
from src.pf.gaussian_nucleation.compact_sphere.config import CompactSphereConfig
from src.pf.gaussian_nucleation.config import GaussianModelConfig
from src.pf.independent_zeta.overlapping_compact import (
    apply_overlapping_compact_spheres,
    build_overlap_permitting_bank,
    build_overlap_permitting_stencil,
    overlapping_nucleus_owner_seed,
)


class OverlappingCompactTests(unittest.TestCase):
    shape = (17, 17, 17)
    cells = int(prod(shape))
    model = GaussianModelConfig(
        grid_shape=shape,
        spacing=(0.002, 0.002, 0.002),
        dt=2.0e-7,
        num_orientations=3,
        anisotropy_epsilon=0.0,
    )
    sphere = CompactSphereConfig(
        radius_um=5.0,
        interface_width_um=2.0,
        q_write_max=0.9,
        site_chunk_size=2,
    )

    def index(self, z, y, x):
        return int(np.ravel_multi_index((z, y, x), self.shape))

    def manual_bank(self):
        sites = jnp.asarray(
            [self.index(8, 8, 7), self.index(8, 8, 9)], dtype=jnp.int32
        )
        return CompactSphereBank(
            site_linear_indices=sites,
            threshold_uniform=jnp.asarray([0.2, 0.8]),
            orientations=jnp.asarray([1, 2], dtype=jnp.int32),
            priority=jnp.asarray([0.1, 0.9]),
            proposal_count=2,
            accepted_count=2,
            proposal_density_m3=1.0,
            reference_proposal_density_m3=1.0,
            effective_density_m3=1.0,
            minimum_center_spacing_um=0.0,
        )

    def test_overlapping_stencil_and_implantation_keep_both_orientations(self):
        stencil = build_overlap_permitting_stencil(
            self.model, self.manual_bank(), self.sphere, dtype=jnp.float64
        )
        eta = jnp.zeros((self.cells, 3), dtype=jnp.float64)
        events = jnp.asarray([True, True])
        eta_next, diagnostic = apply_overlapping_compact_spheres(
            eta, events, stencil, self.sphere
        )
        overlap = np.asarray(diagnostic.overlap_hard)
        self.assertGreater(int(np.count_nonzero(overlap)), 0)
        values = np.asarray(eta_next)[overlap]
        self.assertTrue(np.all(values[:, 1] > 0.0))
        self.assertTrue(np.all(values[:, 2] > 0.0))
        self.assertLessEqual(float(np.max(np.asarray(diagnostic.q_after))), 1.0)

    def test_overlap_bank_keeps_the_same_raw_proposals_before_hard_core(self):
        initial = np.arange(self.cells, dtype=np.int32) % 3
        density = 1.0e14
        overlap = build_overlap_permitting_bank(
            self.model,
            self.sphere,
            initial,
            density,
            seed=0,
            dtype=jnp.float64,
        )
        filtered = build_compact_sphere_bank(
            self.model,
            self.sphere,
            initial,
            density,
            seed=0,
            reference_proposal_density_m3=density,
            dtype=jnp.float64,
        )
        overlap_sites = set(np.asarray(overlap.site_linear_indices).tolist())
        filtered_sites = set(np.asarray(filtered.site_linear_indices).tolist())
        self.assertTrue(filtered_sites.issubset(overlap_sites))
        self.assertEqual(overlap.accepted_count, overlap.proposal_count)
        self.assertGreaterEqual(overlap.accepted_count, filtered.accepted_count)

    def test_owner_seed_follows_dominant_written_orientation_only(self):
        stencil = build_overlap_permitting_stencil(
            self.model, self.manual_bank(), self.sphere, dtype=jnp.float64
        )
        eta = jnp.zeros((self.cells, 3), dtype=jnp.float64)
        events = jnp.asarray([True, True])
        eta_next, diagnostic = apply_overlapping_compact_spheres(
            eta, events, stencil, self.sphere
        )
        dominant = jnp.argmax(eta_next, axis=1)
        owner = overlapping_nucleus_owner_seed(
            events,
            stencil,
            diagnostic.write_hard,
            dominant,
            jnp.asarray([101, 102], dtype=jnp.int32),
        )
        owner_host = np.asarray(owner)
        dominant_host = np.asarray(dominant)
        self.assertGreater(np.count_nonzero(owner_host), 0)
        np.testing.assert_array_equal(
            owner_host[owner_host == 101],
            np.full(np.count_nonzero(owner_host == 101), 101),
        )
        self.assertTrue(np.all(dominant_host[owner_host == 101] == 1))
        self.assertTrue(np.all(dominant_host[owner_host == 102] == 2))

    def test_lower_density_bank_is_a_nested_common_random_subset(self):
        initial = np.arange(self.cells, dtype=np.int32) % 3
        low = build_overlap_permitting_bank(
            self.model,
            self.sphere,
            initial,
            5.0e13,
            seed=0,
            dtype=jnp.float64,
        )
        high = build_overlap_permitting_bank(
            self.model,
            self.sphere,
            initial,
            1.0e14,
            seed=0,
            dtype=jnp.float64,
        )
        low_sites = np.asarray(low.site_linear_indices)
        high_sites = np.asarray(high.site_linear_indices)
        self.assertTrue(set(low_sites.tolist()).issubset(set(high_sites.tolist())))
        high_lookup = {
            int(site): index for index, site in enumerate(high_sites.tolist())
        }
        for low_index, site in enumerate(low_sites.tolist()):
            high_index = high_lookup[int(site)]
            self.assertEqual(
                int(np.asarray(low.orientations)[low_index]),
                int(np.asarray(high.orientations)[high_index]),
            )
            self.assertEqual(
                float(np.asarray(low.threshold_uniform)[low_index]),
                float(np.asarray(high.threshold_uniform)[high_index]),
            )


if __name__ == "__main__":
    unittest.main()
