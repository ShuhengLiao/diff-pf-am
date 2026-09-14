"""Beta20 selection and coordinate-explicit state contract; no PF or FD."""
import json
from pathlib import Path
import tempfile
import unittest
from petsc4py import PETSc
import numpy as np
from src.pf.tasks.run_in718_lower_beta import validate_selection
from src.pf.tasks.run_in718_beta20_xy import save_xy, material_from_xy
from src.pf.tasks.compare_in718_beta20 import direct_boundary


class Beta20Tests(unittest.TestCase):
    def test_denominator_and_frozen_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            archive = Path(folder)/'preview.json'
            archive.write_text(json.dumps({'rows': [dict(beta=20, reference_denominator=31.65679168701172)]}))
            selection = dict(beta=20., denominator=31.65679168701172,
                denominator_source=str(archive), frozen_config=dict(nucleation=dict(
                proposal_density_m3=7e13, accepted_count=156, mean_undercooling_K=9.5,
                std_undercooling_K=2., sphere=dict(single_cell=False))))
            self.assertEqual(validate_selection(selection)[1:], (20., 31.65679168701172))
            selection['denominator'] = 26.3300838470459
            with self.assertRaises(AssertionError):
                validate_selection(selection)

    def test_direct_boundary_ignores_amplitude(self):
        eta = np.zeros((100,100,30),np.float32)
        eta[:,:50,0] = 1.
        eta[:,50:,1] = 1.
        expected = direct_boundary(eta)
        self.assertTrue(expected.any())
        np.testing.assert_array_equal(direct_boundary(eta*.001),expected)
        self.assertTrue(np.all(expected[:,100-22]))

    def test_xy_state_roundtrip(self):
        eta = np.zeros((100,100,30), np.float32)
        eta[...,3] = .4
        xy = np.array([-.3,-.7],np.float32)
        gradient = np.array([2.,-1.],np.float32)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'best.npz'
            save_xy(path, eta, xy, .5, 15.8283958435, gradient, 'best', 3)
            with np.load(path,allow_pickle=False) as z:
                np.testing.assert_array_equal(z['eta_yz'],eta)
                np.testing.assert_array_equal(z['xy'],xy)
                np.testing.assert_array_equal(z['material'],material_from_xy(xy))
                np.testing.assert_array_equal(z['gradient_xy'],gradient)
                self.assertEqual(z['eta_yz'].dtype, np.float32)
                self.assertEqual(str(z['role']),'best')
                self.assertEqual(int(z['iteration']),3)
                self.assertNotIn('u',z.files)
            with self.assertRaises(ValueError):
                save_xy(path,eta.astype(np.float64),xy,.5,1.,gradient,'best',3)


if __name__ == '__main__':
    unittest.main()
