"""CPU checks of the seven requested full-domain gates; no PF execution."""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import numpy as np


def main():
    import run_sandwich_best_restart_2um as restart
    from sandwich_full_domain import validate_target, full_boundary, make_visual, EXTENT

    p = argparse.ArgumentParser(description=__doc__)
    for name in ('production-code','source-dir','target-archive','output-dir'):
        p.add_argument('--'+name,type=Path,required=True)
    args = p.parse_args()
    run = restart.load_production(args.production_code)
    import jax
    import jax.numpy as jnp
    import torch
    assert not jax.config.jax_enable_x64 and jax.devices()[0].platform == 'cpu'
    args.output_dir.mkdir(parents=True,exist_ok=False)
    target = run.mirror.read(args.target_archive)
    validate_target(target)
    old = run.mirror.read(args.source_dir/'u00.npz')
    boundary = full_boundary(jnp.asarray(old['eta_xz']))
    assert boundary.shape == target['boundary'].shape == (101,521)
    visual = make_visual(run,target,args.output_dir/'normalization.json')
    value, gradient = jax.jit(jax.value_and_grad(lambda b: visual.loss(b)[0]))(boundary[None])
    np.testing.assert_allclose(value,1.,rtol=1e-6,atol=1e-7)
    frozen = visual.scales['wd0']
    x = torch.tensor(np.asarray(boundary[None]),requires_grad=True)
    raw,_,_ = visual.raw_terms(x)
    expected = torch.autograd.grad(raw/frozen,x)[0].detach().numpy()
    np.testing.assert_allclose(gradient,expected,rtol=1e-5,atol=1e-6)
    assert np.isfinite(gradient).all() and np.any(np.asarray(gradient))
    original = visual.raw_terms
    def altered_density(x):
        wd,density,components = original(x)
        return wd,density+100,components+100
    visual.raw_terms = altered_density
    changed = visual.evaluate(np.asarray(boundary[None]),need_grad=True)
    np.testing.assert_allclose(changed['total'],value,rtol=1e-6,atol=1e-7)
    np.testing.assert_allclose(changed['gradient'],expected,rtol=1e-5,atol=1e-6)
    assert visual.freeze_count == 1 and visual.scales['wd0'] == frozen
    report = dict(passed=True,pf_calls=0,production_backward_calls=0,
        target_shape=list(target['boundary'].shape),candidate_shape=list(boundary.shape),
        physical_extent_xz_um=list(EXTENT),retained_u0_WD_full=frozen,
        normalized_u0_loss=float(value),normalization_freeze_count=visual.freeze_count,
        image_gradient_shape=list(gradient.shape),gradient_only_wd=True,
        density_perturbation_invariant=True,
        observation_path='full native eta_xz -> soft_boundary_from_eta -> edge_centered -> WD',
        input_array_transforms='vertical flip and grayscale expansion only')
    run.base._atomic_json(args.output_dir/'checks.json',report)
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    main()
