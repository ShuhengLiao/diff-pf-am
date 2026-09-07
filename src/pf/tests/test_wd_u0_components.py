"""Check diagnostic accounting against the unchanged WD reduction, without VGG."""
import unittest
import json
from pathlib import Path
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

from src.pf.vgg_design._wasserstein_distortion_official import WassersteinDistortionFeature
from src.pf.vgg_design.local_wd_density_loss import LocalWassersteinDensity
from src.pf.tasks.stochastic_gradient.diagnose_300w300w_wd_u0_components import (
    LAYERS, closure, component_tensors, cosine, read_q_resume,
)


class ComponentsTest(unittest.TestCase):
    def test_accounting_and_gradient_against_production(self):
        torch.set_num_threads(2)
        torch.manual_seed(19)
        visual = LocalWassersteinDensity.__new__(LocalWassersteinDensity)
        visual.torch = torch
        visual.scales = dict(wd0=3.7, density0=.13)
        visual.feature_wd = WassersteinDistortionFeature(num_levels=5)
        # Known synthetic features include every indexing group and spatial size.
        shapes = [(101,499), (101,499),(50,249),(25,124),(12,62),(6,31),
                  (51,250),(25,125),(12,62),(6,31),(3,15),
                  (26,125),(13,62),(6,31),(3,15),(1,7)]
        visual.model = lambda x, num_scales=3: [F.adaptive_avg_pool2d(x, shape) for shape in shapes]
        target = torch.rand(1,101,499)
        visual.target_features = visual.model(visual.prepare(target))
        visual.target_stats = [visual.feature_wd.multi_level_stats(f) for f in visual.target_features]
        visual.target_density = visual.density_maps(target)
        visual.weights = []
        for f in visual.target_features:
            h,w = f.shape[-2:]
            ls = torch.full((1,1,h,w), max(0., 4-np.log2(np.sqrt(101*499/(h*w)))))
            weights = []
            for k in range(6):
                weights.append(torch.relu(1-torch.abs(ls-k)))
                if k: ls = visual.feature_wd.lowpass(ls,stride=2)
            visual.weights.append(weights)
        x = torch.rand(1,101,499,requires_grad=True)
        wd,density,_ = visual.raw_terms(x)
        official = wd/visual.scales['wd0']+density/visual.scales['density0']
        reference = torch.autograd.grad(official,x)[0].numpy()
        groups,leaves = component_tensors(visual,x)
        torch.testing.assert_close(groups['total'],official)
        total = torch.autograd.grad(groups['total'],x,retain_graph=True)[0].numpy()
        self.assertTrue(closure(total,reference,1e-4)['passed'])
        for names in (('raw','S0','S1','S2'),('raw',*LAYERS),
                      ('raw','shallow','middle','deep'),('mean','std','direct')):
            tensor = sum(groups[n] for n in names)
            torch.testing.assert_close(tensor,groups['WD'])
        torch.testing.assert_close(sum(groups[f'density_{k}'] for k in (5,15,31)),groups['density'])
        self.assertEqual(len(leaves),16*11+3)
        self.assertGreater(float(groups['direct'].detach()),0.)

    def test_zero_direction_and_sign(self):
        self.assertIsNone(cosine(np.zeros(3),np.ones(3)))
        self.assertAlmostEqual(cosine(-np.ones(3),np.ones(3)),-1.)
        self.assertTrue(closure(np.zeros(3),np.zeros(3),1e-4)['passed'])
        self.assertFalse(closure(np.ones(3),np.zeros(3),1e-4)['passed'])

    def test_completed_gradient_resume_preserves_dtype_and_requires_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            (root/'reports').mkdir()
            (root/'numpy').mkdir()
            g=np.linspace(-1,1,12,dtype=np.float32)
            path=root/'reports/q_report.json'
            report=dict(checks={'WD_boundary':{'passed':True}},pf_backward_calls=1)
            path.write_text(json.dumps(report))
            archive=root/'numpy/q_gradients.npz'
            np.savez_compressed(archive,historical_total=g,WD=g/2)
            restored,gradients=read_q_resume(root,g)
            self.assertEqual(restored['pf_backward_calls'],1)
            self.assertEqual(gradients['WD'].dtype,np.float32)
            np.testing.assert_array_equal(gradients['WD'],g/2)
            report['checks']['WD_boundary']['passed']=False
            path.write_text(json.dumps(report))
            with self.assertRaises(ValueError): read_q_resume(root,g)
            report['checks']['WD_boundary']['passed']=True
            path.write_text(json.dumps(report))
            np.savez_compressed(archive,historical_total=g,WD=(g/2).astype(np.float64))
            with self.assertRaises(ValueError): read_q_resume(root,g)


if __name__ == '__main__':
    unittest.main()
