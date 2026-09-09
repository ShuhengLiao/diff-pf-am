"""Focused CPU integration check; no PF forward or backward."""
import argparse
import importlib
import json
from pathlib import Path
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('production-code', 'source-dir', 'target-archive', 'output-dir', 'jaxopt-source'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    sys.path[:0] = [str(args.jaxopt_source.resolve()), str(args.production_code.resolve())]
    import jax
    import jax.numpy as jnp
    import jaxopt
    import torch
    from unified_full_domain import validate_target, full_boundary, initial_controls, make_visual
    from unified_target_figures import plot_initial_power
    from run_unified_full_domain_lbfgsb import make_solver

    assert jax.devices()[0].platform == 'cpu'
    assert Path(jaxopt.__file__).resolve().is_relative_to(args.jaxopt_source.resolve())
    run = importlib.import_module('src.pf.tasks.stochastic_gradient.run_mirror_morphology_design_2um')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    controls, q0, power = initial_controls(run)
    plot_initial_power(controls, power, args.output_dir/'initial_power_check.png')
    target = run.mirror.read(args.target_archive)
    validate_target(target)
    with np.load(args.source_dir/'initial_reference.npz', allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['q'], q0)
        eta_xz = saved['eta_xz'].copy()
    boundary = np.asarray(full_boundary(eta_xz))
    visual = make_visual(run, target, args.output_dir/'normalization_cpu_only.json')
    image = torch.tensor(boundary[None], requires_grad=True)
    value, terms = visual.evaluate_torch(image)
    assert abs(float(value.detach())-1.) < 1e-6 and visual.freeze_count == 1
    assert all(not v.requires_grad for v in terms.values())
    gradient, = torch.autograd.grad(value, image)
    assert torch.isfinite(gradient).all() and tuple(gradient.shape) == (1, 101, 521)
    before = dict(visual.scales)
    visual.evaluate_torch(torch.tensor(boundary[None]))
    assert visual.freeze_count == 1 and visual.scales == before

    calls = []
    reject = False
    fun = lambda q: jnp.sum((q-jnp.float32(.2))**2)

    def forward(q):
        calls.append('forward')
        return fun(q) + (100. if reject else 0.)

    def backward(q):
        calls.append('backward')
        return jax.value_and_grad(fun)(q)

    solver = make_solver(forward, backward)
    q = jnp.asarray(q0)
    bounds = jnp.zeros_like(q), jnp.ones_like(q)
    state = solver.init_state(q, bounds)
    assert calls == ['backward']
    calls.clear()
    q, state = solver.update(q, state, bounds)
    assert not bool(state.failed_linesearch)
    assert calls[-1] == 'backward' and calls.count('backward') == 1
    assert 1 <= calls.count('forward') <= 5
    reject = True
    calls.clear()
    failed_q, failed = solver.update(q, state, bounds)
    assert calls == ['forward']*5 and bool(failed.failed_linesearch)
    np.testing.assert_array_equal(q, failed_q)
    for field in ('value', 'grad', 's_history', 'y_history', 'theta', 'num_updates', 'iter_num', 'stepsize', 'error'):
        np.testing.assert_array_equal(getattr(state, field), getattr(failed, field))
    result = dict(passed=True, task=str(target['task']), candidate_shape=list(boundary.shape),
        target_shape=list(target['boundary'].shape), power_min_W=float(power.min()),
        power_max_W=float(power.max()), q_shape=list(q0.shape), mapping='P=800*(B@q)',
        image_gradient_finite=True, density_detached=True, normalization_freezes=1,
        five_forward_failure_preserves_state=True, pf_calls=0,
        jaxopt_import=str(jaxopt.__file__))
    (args.output_dir/'checks.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
