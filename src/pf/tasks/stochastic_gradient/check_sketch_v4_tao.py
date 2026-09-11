"""CPU-only checks for replacement-target normalization and unconditional V4 figures."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

from run_full_domain_tao import configure_normalization, read_q0_checkpoint
from plot_full_domain_tao import plot_task
from sketch_full_domain import make_visual, validate_target


def normalization(target_path, q0_path, folder):
    import torch
    from src.pf.vgg_design import local_wd_density_loss as wd

    with np.load(target_path, allow_pickle=False) as saved:
        target = {k: saved[k].copy() for k in saved.files}
    validate_target(target)
    q = read_q0_checkpoint(q0_path, 21.077848434448242)
    np.testing.assert_array_equal(q, np.full(100, .1875, np.float32))
    run = SimpleNamespace(wd=wd, base=SimpleNamespace(
        _atomic_json=lambda p, v: Path(p).write_text(json.dumps(v))))
    visual = make_visual(run, target, folder/'normalization.json')
    configure_normalization(visual, 21.077848434448242, True)
    assert visual.scales is None and visual.freeze_count == 0
    x = torch.tensor(.2 + .6 * target['boundary'][None], requires_grad=True)
    value, terms = visual.evaluate_torch(x)
    scale = visual.scales['wd0']
    assert np.isfinite(scale) and scale > 0 and visual.freeze_count == 1
    np.testing.assert_allclose(float(value.detach()), 1., rtol=1e-6)
    gradient = torch.autograd.grad(value, x)[0]
    raw, _, _ = visual.raw_terms(x)
    expected = torch.autograd.grad(raw, x)[0] / scale
    torch.testing.assert_close(gradient, expected, rtol=1e-5, atol=1e-7)
    assert torch.isfinite(gradient).all() and bool(torch.any(gradient != 0))
    visual.evaluate_torch(x)
    assert visual.freeze_count == 1 and visual.scales['wd0'] == scale
    record = json.loads((folder/'normalization.json').read_text())
    assert record['extra_pf_calls'] == 0 and record['normalization_freeze_count'] == 1
    baseline = SimpleNamespace(scales=None, freeze_count=0)
    baseline.freeze_scales = lambda v: setattr(baseline, 'scales', v)
    configure_normalization(baseline, 21.077848434448242, False)
    assert baseline.scales['wd0'] == 21.077848434448242 and baseline.freeze_count == 1
    print('PASS: original q0; fresh WD0 and detached gradient scaling; legacy normalization')


def figures(target_path, folder):
    eta = np.zeros((50, 260, 20), np.float32)
    eta[..., 0] = 1
    state = dict(eta_xz=eta, maximum_temperature_xz=np.full((50,260), 1800., np.float32),
                 liquidus_temperature=np.float32(1700), colors=np.ones((20,3), np.float32))
    for name, end, best, fresh in [('early',4,2,True), ('no_late_best',100,20,True),
                                    ('initial_best',4,0,True), ('legacy',100,20,False)]:
        out = folder/name
        (out/'figures').mkdir(parents=True)
        (out/'numpy').mkdir()
        summary = dict(max_model_updates=100, best_update=best, fresh_target=fresh)
        (out/'summary.json').write_text(json.dumps(summary))
        with (out/'models.csv').open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=['model_update','raw_wd','normalized_wd'])
            writer.writeheader()
            for i in range(end+1):
                value = 8. if i == best else 10.
                writer.writerow(dict(model_update=i, raw_wd=value, normalized_wd=value/10))
        (out/'evaluations.csv').write_text('kind,cache_hit,evaluation,raw_wd,normalized_wd\n')
        for i in {0,best}:
            np.savez_compressed(out/f'numpy/u{i:02d}.npz', **state)
        plot_task(out, 'sketch', target_path)
        assert (out/'figures/wd_trajectory.png').exists()
        assert (out/'figures/ipf_comparison.png').exists() == fresh
    print('PASS: early stop, pre-u50 best, u0 best and legacy figure behavior')


def launcher(target_path, q0_path, folder):
    baseline = folder/'baseline'
    (baseline/'production').mkdir(parents=True)
    binaries = folder/'bin'
    binaries.mkdir()
    gpu_query = binaries/'nvidia-smi'
    gpu_query.write_text('#!/bin/sh\nexit 0\n')
    gpu_query.chmod(0o755)
    shell = Path(__file__).with_name('launch_full_domain_tao.sh')
    for fresh in (False, True):
        root = folder/('new_launch' if fresh else 'old_launch')
        (root/'code').mkdir(parents=True)
        (root/'code/run_full_domain_tao.py').write_text(
            'import json,sys\nprint(json.dumps(sys.argv[1:]))\n')
        command = ['bash', str(shell), str(root), str(baseline), sys.executable,
                   'fixture', 'sketch', '', '', str(folder), '0', '100', str(q0_path)]
        if fresh:
            command.append(str(target_path))
        result = subprocess.run(command, check=True, capture_output=True, text=True,
                                env=dict(os.environ, PATH=str(binaries)+':'+os.environ['PATH']))
        passed = json.loads(result.stdout)
        assert passed[passed.index('--max-updates')+1] == '100'
        assert passed[passed.index('--q0-checkpoint')+1] == str(q0_path)
        assert ('--target-archive' in passed) == fresh
        if fresh:
            assert passed[passed.index('--target-archive')+1] == str(target_path)
        assert (root/'logs/run.exit').read_text().strip() == '0'
    print('PASS: launcher passes the new target and preserves default arguments')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', type=Path, required=True)
    parser.add_argument('--q0', type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        normalization(args.target, args.q0, folder)
        figures(args.target, folder)
        launcher(args.target, args.q0, folder)
