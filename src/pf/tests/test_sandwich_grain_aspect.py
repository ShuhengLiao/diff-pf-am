"""Checks for native connected grains and centroid-only Center selection."""
import unittest
import numpy as np
from diagnostics.analyze_sandwich_2d_grain_aspect import (
    connected_grain_labels, grain_regionprops, select_grains_by_centroid, target_component_view,
)


class GrainAspectTest(unittest.TestCase):
    def test_components_and_full_shape_before_selection(self):
        orientation = np.zeros((20, 30), dtype=int)
        orientation[3:7, 3:7] = 1
        orientation[10:14, 20:24] = 1
        orientation[5:15, 10:14] = 2
        grains = connected_grain_labels(orientation)
        self.assertNotEqual(grains[4, 4], grains[11, 21])
        p = grain_regionprops(grains)
        j = np.flatnonzero(p['grain_id'] == grains[8, 11])[0]
        chosen, _, x = select_grains_by_centroid(p, [22., 26.])
        self.assertTrue(chosen[j])
        self.assertEqual(x[j], 24.)
        self.assertEqual(p['area_um2'][j], 160.)
        self.assertAlmostEqual(p['aspect_ratio'][j], np.sqrt(99 / 15))
        # Equivalent translated donor coordinates classify exactly the same grain.
        translated, _, _ = select_grains_by_centroid(p, [130., 134.], shift=108.)
        np.testing.assert_array_equal(chosen, translated)
        at_right, _, _ = select_grains_by_centroid(p, [20., 24.])
        self.assertFalse(at_right[j])

    def test_include_outer_boundary_only_relaxes_boundary_filter(self):
        orientation = np.zeros((12, 12), dtype=int)
        orientation[:6, 4:8] = 1
        orientation[8, 8] = 2
        p = grain_regionprops(connected_grain_labels(orientation))
        excluded, _, _ = select_grains_by_centroid(p, [0., 24.])
        included, center, _ = select_grains_by_centroid(
            p, [0., 24.], include_outer_boundary=True)
        np.testing.assert_array_equal(included, center & p['shape_valid'])
        np.testing.assert_array_equal(included & ~excluded,
                                      center & p['shape_valid'] & p['touches_outer_boundary'])
        self.assertGreater(included.sum(), excluded.sum())

    def test_target_display_uses_saved_mapping_only_in_center(self):
        grains = np.array([[1, 2, 2, 3], [1, 2, 3, 3]])
        original = grains.copy()
        colors = np.arange(12).reshape(4, 3) / 12
        reference = dict(donor_native_z_index=np.array([[0]*4, [1]*4]),
                         donor_native_x_index=np.array([3, 1, 2, 0]),
                         target_donor_index_x=np.array([0, 1, 1, 2]))
        rgb, visible = target_component_view(grains, [2], colors, reference)
        np.testing.assert_array_equal(visible, [[False, True, True, False],
                                               [False, True, False, False]])
        np.testing.assert_allclose(rgb[visible], np.tile(colors[2], (3, 1)))
        np.testing.assert_allclose(rgb[~visible], .93)
        np.testing.assert_array_equal(grains, original)

    def test_full_domain_pools_all_donors_without_candidate_roi(self):
        from diagnostics.analyze_sandwich_full_domain_grain_aspect import full_domain_properties
        stripes = np.tile(np.arange(260)//10, (50, 1))
        x = 2*np.arange(260)+1
        segment = np.searchsorted([166, 351], x, side='right')
        shifts = np.array([-74., 108., 116.])
        ref = dict(segment_boundaries_px=np.array([0,166,351,521]),
                   scale_factors_xz=np.ones((3,2)),
                   translations_xz_px=np.column_stack((shifts+8, np.zeros(3))),
                   donor_observation_extent_xz_um=np.array([8,506,0,100]),
                   target_donor_index_x=segment,
                   donor_native_x_index=((x-shifts[segment]-1)/2).astype(int),
                   donor_native_z_index=np.broadcast_to(np.arange(50)[:,None], (50,260)),
                   labels_xz=np.stack([stripes]*4))
        bundle = dict(roles=np.array(['mild_cosine','central_pulse','constant_300']),
                      labels_xz=np.stack([stripes]*3))
        tables, maps, donor_maps = full_domain_properties(ref, bundle)
        for p in tables[1:]:
            self.assertEqual(p['selected'].sum(), 26)
            self.assertTrue(p['selected'].all())  # all stripes touch outer boundary
        p = tables[0]
        self.assertEqual(len(np.unique(p['grain_id'])), len(p['grain_id']))
        for name, (lo,hi) in zip(bundle['roles'], [(0,166),(166,351),(351,520)]):
            selected = p['selected'] & (p['source']==name)
            self.assertTrue(selected.any())
            self.assertTrue(((p['centroid_x_um'][selected]>=lo) &
                             (p['centroid_x_um'][selected]<hi)).all())
        self.assertEqual(maps.shape, (3,50,260))
        self.assertGreater(donor_maps.min(), 0)

    def test_four_connectivity_and_filters(self):
        orientation = np.zeros((12, 12), dtype=int)
        orientation[2, 2] = orientation[3, 3] = 1
        orientation[5, 3:8] = 2
        grains = connected_grain_labels(orientation)
        self.assertNotEqual(grains[2, 2], grains[3, 3])
        p = grain_regionprops(grains)
        chosen, _, _ = select_grains_by_centroid(p, [0., 24.])
        self.assertFalse(chosen.any())  # singleton, zero minor axis, outer boundary


if __name__ == '__main__':
    unittest.main()
