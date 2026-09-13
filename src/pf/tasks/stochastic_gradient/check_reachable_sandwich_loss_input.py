"""Compare saved Sandwich observations through the actual production WD path; no PF."""
import argparse
import gc
import importlib
import inspect
import json
import sys
from pathlib import Path

import numpy as np


def tensor_record(value):
    value = value.detach()
    assert bool(value.isfinite().all())
    return dict(shape=list(value.shape), dtype=str(value.dtype),
                minimum=float(value.min()), maximum=float(value.max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-run', type=Path, required=True)
    parser.add_argument('--new-target', type=Path, required=True)
    parser.add_argument('--u0', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    production = (args.baseline_run/'production').resolve()
    sys.path.insert(0, str(production))
    run = importlib.import_module('src.pf.tasks.stochastic_gradient.run_mirror_morphology_design_2um')
    import sandwich_full_domain as sandwich
    from src.pf.vgg_design._wasserstein_distortion_official import MultiscaleTruncatedVGG16
    import torch

    assert Path(run.__file__).resolve().is_relative_to(production)
    assert Path(inspect.getfile(MultiscaleTruncatedVGG16)).resolve().is_relative_to(production)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    u0 = run.mirror.read(args.u0)
    np.testing.assert_array_equal(u0['q'], np.full(100, .1875, np.float32))
    np.testing.assert_allclose(u0['power_W'], 150., atol=1e-4, rtol=0)
    np.testing.assert_array_equal(u0['shape_zyx'], [50, 100, 260])
    np.testing.assert_allclose(u0['spacing_mm'], .002, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(u0['physical_extent_xz_um'], sandwich.EXTENT)
    candidate = u0['boundary_full']
    assert candidate.shape == (101, 521) and candidate.dtype == np.float32
    traces = {}
    active = None

    def observe(module, inputs):
        if isinstance(module, MultiscaleTruncatedVGG16):
            traces[active]['vgg_input'] = tensor_record(inputs[0])
            traces[active]['imagenet_mean'] = module.mean.flatten().tolist()
            traces[active]['imagenet_std'] = module.std.flatten().tolist()
        elif isinstance(module, torch.nn.Conv2d) and module.in_channels == 3:
            traces[active].setdefault('normalized_scale_inputs', []).append(tensor_record(inputs[0]))

    hook = torch.nn.modules.module.register_module_forward_pre_hook(observe)
    scores = {}
    paths = dict(old=args.baseline_run/'sandwich_target_full_domain_0_520.npz', new=args.new_target)
    try:
        for name, path in paths.items():
            target = run.mirror.read(path)
            sandwich.validate_target(target)
            active = name+'_target'
            traces[active] = dict(archive=str(path.resolve()),
                raw=tensor_record(torch.from_numpy(target['boundary'])),
                wd_input_shape=[1, *target['boundary'].shape],
                physical_extent_xz_um=target['boundary_extent_xz_um'].tolist())
            visual = sandwich.make_visual(run, target, args.output_dir/f'{name}_normalization.json')
            prepare_source = inspect.getfile(visual.prepare)
            assert Path(prepare_source).resolve().is_relative_to(production)
            active = name+'_candidate'
            traces[active] = dict(archive=str(args.u0.resolve()),
                raw=tensor_record(torch.from_numpy(candidate)),
                wd_input_shape=[1, *candidate.shape],
                physical_extent_xz_um=u0['physical_extent_xz_um'].tolist())
            boundary = torch.tensor(candidate[None], requires_grad=(name == 'new'))
            value, terms = visual.evaluate_torch(boundary)
            raw = float(terms['wd_raw'])
            assert np.isfinite(raw) and raw > 0
            np.testing.assert_allclose(float(value.detach()), 1., rtol=1e-6, atol=1e-7)
            assert visual.freeze_count == 1
            scores[name] = dict(raw_wd=raw, normalized_u0=float(value.detach()),
                freeze_count=visual.freeze_count, feature_count=len(visual.target_features))
            if name == 'old':
                np.testing.assert_allclose(raw, float(u0['wd_raw']), rtol=1e-5, atol=1e-5)
            else:
                gradient, = torch.autograd.grad(value, boundary)
                scores[name]['boundary_gradient'] = tensor_record(gradient)
            del value, terms, visual, boundary
            gc.collect()
    finally:
        hook.remove()

    first = traces['old_target']
    for record in traces.values():
        assert record['raw']['shape'] == [101, 521]
        assert record['wd_input_shape'] == [1, 101, 521]
        assert record['vgg_input']['shape'] == first['vgg_input']['shape'] == [1, 3, 101, 521]
        assert record['vgg_input']['dtype'] == 'torch.float32'
        assert record['imagenet_mean'] == first['imagenet_mean']
        assert record['imagenet_std'] == first['imagenet_std']
        assert [v['shape'] for v in record['normalized_scale_inputs']] == [
            v['shape'] for v in first['normalized_scale_inputs']]
    report = dict(passed=True, pf_calls=0, optimization_calls=0,
        production_import=str(Path(run.__file__).resolve()),
        prepare_import=prepare_source, vgg_import=inspect.getfile(MultiscaleTruncatedVGG16),
        torch_version=torch.__version__, traces=traces, scores=scores,
        normalization_role='check only; production freezes WD0 independently in its actual u0 callback')
    (args.output_dir/'loss_input_check.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
