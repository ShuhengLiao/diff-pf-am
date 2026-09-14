"""The restart restores material coordinates, not a PF carry or optimizer history."""
import json
from pathlib import Path
import tempfile
import unittest
from petsc4py import PETSc
import numpy as np
from src.pf.tasks.run_in718_beta20_restart import load_restart, BOUNDS
from src.pf.tasks.run_in718_wd_tao import save_yz


class RestartTests(unittest.TestCase):
    def test_roundtrip_and_objective_mismatch(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'numpy').mkdir()
            config={'frozen_bank':'same'}
            (root/'config.json').write_text(json.dumps(dict(beta=20.,WD0=31.65679168701172,
                frozen_config=config,controller=dict(ratio_bounds=BOUNDS))))
            u=np.array([.61656636,.08184847],np.float32)
            eta=np.zeros((100,100,30),np.float32)
            gradient=np.array([.06299715,-.46822083],np.float32)
            save_yz(root/'numpy/final.npz',eta,u,.4458131,14.113012,gradient,'final',50)
            q,s=load_restart(root,config,20.,31.65679168701172)
            np.testing.assert_array_equal(q,u)
            np.testing.assert_array_equal(s['gradient_u'],gradient)
            self.assertEqual(int(s['iteration']),50)
            with self.assertRaises(AssertionError):
                load_restart(root,config,10.,31.65679168701172)
            with self.assertRaises(AssertionError):
                load_restart(root,{'frozen_bank':'different'},20.,31.65679168701172)


if __name__=='__main__':
    unittest.main()
