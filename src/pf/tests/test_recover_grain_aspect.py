"""Recover label extraction and full-domain selection, without a PF run."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from diagnostics.collect_recover_xz_labels import collect
from diagnostics.analyze_recover_full_domain_grain_aspect import run


class RecoverGrainAspectTest(unittest.TestCase):
    def test_extraction_and_full_domain_statistics(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            (root/'output/numpy').mkdir(parents=True)
            labels=np.tile((np.arange(260)//13)%20,(50,1))
            eta=np.eye(20,dtype=np.float32)[labels]
            common=dict(eta_xz=eta,shape_zyx=np.array([50,100,260]),
                        spacing_mm=np.array([.002]*3),xz_index=np.int32(50),
                        colors=np.zeros((20,3)))
            target=root/'target.npz'
            np.savez_compressed(target,**common,task='recover',target_locked=True,
                                boundary=np.zeros((101,521)),boundary_extent_xz_um=[0,520,0,100])
            for update in [0,54]:
                np.savez_compressed(root/f'output/numpy/u{update:02d}.npz',**common,update=update)
            (root/'output/summary.json').write_text(json.dumps(dict(
                task='recover',finished=True,best_update=54,target=str(target),experiment_commit='fixture')))
            bundle=root/'labels.npz'
            collect(root,bundle)
            with np.load(bundle) as a:
                np.testing.assert_array_equal(a['labels_xz'],np.stack([labels]*3))
                np.testing.assert_array_equal(a['states'],['Target','u0','u54'])
            with patch('diagnostics.analyze_recover_full_domain_grain_aspect.plot_outputs') as plot:
                run(bundle,root/'result')
                self.assertEqual(plot.call_args.kwargs['titles'],('Target','Initial u0','Best u54'))
                self.assertEqual(plot.call_args.kwargs['x_label'],'x (µm)')
            with np.load(root/'result/numpy/full_domain_grain_aspect.npz') as a:
                for state in ['Target','u0','u54']:
                    self.assertEqual(a[state+'_selected'].sum(),20)
                    self.assertTrue(a[state+'_touches_outer_boundary'].all())
                    self.assertTrue(a[state+'_selected'].all())
                np.testing.assert_allclose(a['histogram_probability'].sum(axis=1),1)


if __name__ == '__main__':
    unittest.main()
