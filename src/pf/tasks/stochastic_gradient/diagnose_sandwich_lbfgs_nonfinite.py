"""Restore l1 history; one backward, then three fixed, forward-only probes."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np


def stats(value):
    a = np.asarray(value)
    finite = np.isfinite(a)
    return dict(finite=bool(finite.all()), nonfinite_count=int((~finite).sum()),
                min=float(a.min()) if a.size else None, max=float(a.max()) if a.size else None)


def restore_l1(entry, source):
    import jax.numpy as jnp
    import optax

    native_search = optax.scale_by_backtracking_linesearch(
        max_backtracking_steps=2, decrease_factor=.5, store_grad=False)
    solver = optax.lbfgs(memory_size=10, linesearch=native_search)
    q, state = entry.read_checkpoint(source/'best.npz', solver.init(jnp.zeros(100, jnp.float32)))
    with np.load(source/'l01.npz', allow_pickle=False) as z:
        np.testing.assert_array_equal(q, z['q'])
        loss = z['total_loss'].copy()
    with np.load(source/'step_l01.npz', allow_pickle=False) as z:
        np.testing.assert_array_equal(state[0].params, z['q'])
        np.testing.assert_array_equal(state[0].updates, z['gradient_q'])
        np.testing.assert_array_equal(q, z['proposed_q'])
        np.testing.assert_array_equal(np.asarray(state[0].params)+z['updates'], q)
    assert int(state[0].count) == 1 and float(state[-1].learning_rate) == 1.
    np.testing.assert_array_equal(state[-1].value, loss)
    return jnp.asarray(q), state, loss


def second_direction(gradient, state, q):
    """Same native L-BFGS transforms; intercept before its line-search transform."""
    import optax

    native_search = optax.scale_by_backtracking_linesearch(
        max_backtracking_steps=2, decrease_factor=.5, store_grad=False)
    identity_search = optax.GradientTransformationExtraArgs(
        native_search.init, lambda p, s, params, **kw: (p, s))
    solver = optax.lbfgs(memory_size=10, linesearch=identity_search)
    return solver.update(gradient, state, q)


def checked(value, stage, **context):
    import jax.numpy as jnp
    from jax.experimental import checkify

    a = jnp.asarray(value)
    template = stage + ' nonfinite min={lo} max={hi}'
    template += ''.join(' '+key+'={'+key+'}' for key in context)
    checkify.check(jnp.all(jnp.isfinite(a)), template,
                   lo=jnp.min(a), hi=jnp.max(a), **context)
    return value


def instrumented_forward(run, exp):
    """Instrument a module clone; original production and gradient stay untouched."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import checkify
    from src.pf.gaussian_nucleation.hard_v2 import backward_solver as original
    from src.pf.ss316l_design import roi_vgg_design as roi

    spec = importlib.util.spec_from_file_location('sandwich_finite_solver', original.__file__)
    clone = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(clone)

    def wrap(name, input_stage, output_stage):
        function = getattr(clone, name)
        def observed(*args, **kwargs):
            if input_stage:
                checked(args[0], input_stage)
            result = function(*args, **kwargs)
            if output_stage:
                for a in jax.tree.leaves(result):
                    checked(a, output_stage)
            return result
        setattr(clone, name, observed)

    wrap('truncated_gaussian_undercooling', 'nucleation_uniform_input', 'nucleation_critical_output')
    wrap('initialize_hard_state', 'nucleation_temperature_input', 'nucleation_initial_state')
    wrap('hard_fire_time_only_amplitude', 'nucleation_local_input', 'nucleation_amplitude_output')
    wrap('implant_nucleus', None, 'nucleation_implant_output')
    wrap('embed_hypothetical_event', None, 'nucleation_commit_output')
    original_crossing = clone.exact_crossing
    def crossing(g0, g1):
        checked(g0, 'nucleation_g0_input')
        checked(g1, 'nucleation_g1_input')
        return original_crossing(g0, g1)
    clone.exact_crossing = crossing

    original_factory = clone.make_fractional_subcycled_ac_custom_vjp_integrator
    def integrate_factory(*args, **kwargs):
        integrate = original_factory(*args, **kwargs)
        def observed(eta, previous, following, parameters, start, end):
            result = integrate(eta, previous, following, parameters, start, end)
            checked(result, 'phase_field', fraction_start=start, fraction_end=end,
                    temperature_min=jnp.minimum(jnp.min(previous), jnp.min(following)),
                    temperature_max=jnp.maximum(jnp.max(previous), jnp.max(following)))
            return result
        return observed
    clone.make_fractional_subcycled_ac_custom_vjp_integrator = integrate_factory

    temperature_factory = roi.make_differentiable_temperature
    def observed_temperature_factory(*args, **kwargs):
        temperature = temperature_factory(*args, **kwargs)
        def observed(step, power):
            value = temperature(step, power)
            return checked(value, 'thermal', step=jnp.asarray(step))
        return observed

    # The original builder supplies every physical/backward/rematerialization setting.
    with patch.object(original, 'make_hard_v2_backward_forward', clone.make_hard_v2_backward_forward), \
         patch.object(roi, 'make_differentiable_temperature', observed_temperature_factory):
        _, primal, _ = run.reference.build_forward(exp['problem'])
    roi_mask = np.zeros((50, 260), np.float32)
    z0, z1, x0, x1 = run.mirror.BBOX
    roi_mask[z0:z1, x0:x1] = 1

    def forward(power):
        result = primal(power)
        eta_xz = result['eta'].reshape((*exp['shape'], -1))[:, 50]
        boundary = roi.roi_soft_boundary(eta_xz, jnp.asarray(roi_mask), run.mirror.BBOX, beta=10.)
        checked(boundary, 'soft_boundary')
        return result, boundary
    return jax.jit(checkify.checkify(forward))


def diagnose(run, entry, args, visual, exp):
    import jax
    import jax.numpy as jnp
    import optax

    started = time.monotonic()
    q, state, expected_loss = restore_l1(entry, args.source_dir)
    run.base._atomic_json(args.output_dir/'reports/recovery.json', dict(
        complete_optax_state_restored=True, first_update_q_exact=True,
        previous_q_gradient_exact=True, first_step=1., history_count=int(state[0].count),
        expected_l1_loss=float(expected_loss)))
    summary = dict(stage='compiling_diagnostic_forward', complete=False, backward_calls=0,
                   image_backward_calls=0, candidate_forward_calls=0, candidate_image_backward_calls=0)
    def persist():
        summary['wall_seconds'] = time.monotonic()-started
        run.base._atomic_json(args.output_dir/'reports/summary.json', summary)
    original_grad = visual.torch.autograd.grad
    def counted_grad(*a, **kw):
        summary['image_backward_calls'] += 1
        return original_grad(*a, **kw)
    visual.torch.autograd.grad = counted_grad
    try:
        persist()
        compile_start = time.monotonic()
        power_l1 = run.mirror.power_from_q(exp['controls']['basis_matrix'], q)
        checked_forward = instrumented_forward(run, exp).lower(power_l1).compile()
        summary.update(stage='l1_backward', diagnostic_compile_seconds=time.monotonic()-compile_start)
        persist()
        summary['backward_calls'] += 1
        result, seconds = run.base._run_compiled(exp['gradient_compiled'], q)
        (value, aux), gradient = jax.device_get(result)
        run.base._atomic_savez(args.output_dir/'numpy/l1_gradient.npz', q=np.asarray(q),
                               gradient_q=gradient, total_loss=np.asarray(value))
        np.testing.assert_array_equal(value, expected_loss)
        with np.load(args.source_dir/'l01.npz', allow_pickle=False) as z:
            entry.check_source_boundary(aux['rectangular_boundary'], z['boundary'])
        assert summary['image_backward_calls'] == 1
        summary.update(l1_loss=float(value), l1_loss_exact=True, l1_backward_seconds=seconds)
        del aux, result

        direction, next_state = second_direction(jnp.asarray(gradient), state, q)
        direction = np.asarray(jax.device_get(direction))
        s0 = np.asarray(q-state[0].params)
        y0 = np.asarray(jnp.asarray(gradient)-state[0].updates)
        run.base._atomic_savez(args.output_dir/'numpy/second_direction.npz', q_l1=np.asarray(q),
                               gradient_q=gradient, direction=direction, s0=s0, y0=y0)
        s64, y64 = s0.astype(np.float64), y0.astype(np.float64)
        d64, g64 = direction.astype(np.float64), gradient.astype(np.float64)
        dot = float(np.vdot(s64, y64))
        info = dict(gradient_norm=float(np.linalg.norm(g64)), gradient_finite=bool(np.isfinite(gradient).all()),
                    direction_norm=float(np.linalg.norm(d64)), direction_finite=bool(np.isfinite(direction).all()),
                    g_dot_p=float(np.vdot(g64, d64)), q_l1_min=float(q.min()), q_l1_max=float(q.max()),
                    s0_dot_y0=dot, s0_norm=float(np.linalg.norm(s64)), y0_norm=float(np.linalg.norm(y64)),
                    native_s0_dot_y0=float(jnp.vdot(jnp.asarray(s0), jnp.asarray(y0))),
                    identity_scale=dot/float(np.vdot(y64, y64)) if np.vdot(y64,y64) != 0 else 1.,
                    history_count_after_direction=int(next_state[0].count))
        run.base._atomic_json(args.output_dir/'reports/direction.json', info)
        print(json.dumps(dict(stage='second_direction', **info)), flush=True)
        summary.update(stage='candidate_preflight', direction=info)
        persist()
        trial_q = jax.jit(lambda x, p, a: optax.tree.add_scale(x, a, p))
        candidates = []
        for alpha in (1., .5, .25):
            candidate = np.asarray(trial_q(q, jnp.asarray(direction), jnp.float32(alpha)))
            power = np.asarray(run.mirror.power_from_q(exp['controls']['basis_matrix'], candidate))
            row = dict(alpha=alpha, q_min=float(candidate.min()), q_max=float(candidate.max()),
                       q_below_zero=int((candidate<0).sum()), q_above_one=int((candidate>1).sum()),
                       q_finite=bool(np.isfinite(candidate).all()), power_min=float(power.min()),
                       power_max=float(power.max()), power_mean=float(power.mean()),
                       power_finite=bool(np.isfinite(power).all()))
            run.base._atomic_savez(args.output_dir/f'numpy/candidate_{alpha:g}.npz', q=candidate, power_W=power)
            candidates.append((row, power))
            print(json.dumps(dict(stage='before_simulation', **row)), flush=True)
        run.base._atomic_json(args.output_dir/'reports/candidates_before_forward.json', [r for r,p in candidates])
        rows = []
        for row, power in candidates:
            alpha = row['alpha']
            summary.update(stage='candidate_forward', active_alpha=alpha)
            summary['candidate_forward_calls'] += 1
            persist()
            t0 = time.monotonic()
            error, (physical, boundary) = checked_forward(jnp.asarray(power))
            jax.block_until_ready((error, physical, boundary))
            message = error.get()
            physical, boundary = jax.device_get((physical, boundary))
            stages = dict(thermal_final=stats(physical['temperature']),
                          nucleation_state_final=stats(physical['state'].melt_peak_margin_K),
                          phase_field_final=stats(physical['eta']), soft_boundary=stats(boundary))
            # Same production Torch formulas, read-only; do not invoke its raising callback.
            # This lets all three fixed probes report nonfinite terms without any optimizer action.
            torch = visual.torch
            before = summary['image_backward_calls']
            with torch.no_grad():
                total, terms = visual.evaluate_torch(torch.tensor(boundary[None], dtype=torch.float32))
            terms = {k:float(v.detach()) for k,v in terms.items()}
            total = float(total.detach())
            assert summary['image_backward_calls'] == before == 1
            stages.update(wd=stats(terms['wd_raw']), density=stats(terms['density_raw']), total=stats(total))
            first = ('q' if not row['q_finite'] else 'power' if not row['power_finite'] else
                     message.split(' nonfinite')[0] if message else
                     'WD' if not np.isfinite(terms['wd_raw']) else
                     'density' if not np.isfinite(terms['density_raw']) else
                     'total' if not np.isfinite(total) else 'none')
            row.update(first_nonfinite_stage=first, total_loss=total, wd=terms['wd_raw'],
                       density=terms['density_raw'], forward_seconds=time.monotonic()-t0)
            report = dict(**row, first_physics_check_error=message, stages=stages,
                          all_physics_checks_passed=message is None,
                          coverage='thermal every time step; critical/g0/g1/local nucleation inputs; '
                          'nucleation initialization/amplitude/implant/commit; each production PF integrate output; boundary',
                          stage_stats_scope='final arrays; first_physics_check_error covers the full trajectory',
                          loss_terms=terms, candidate_backward_calls=0)
            run.base._atomic_json(args.output_dir/f'reports/candidate_{alpha:g}.json', report)
            rows.append(row)
            run.base._atomic_csv(args.output_dir/'reports/candidates.csv', rows, tuple(rows[0]))
            print(json.dumps(row), flush=True)
            del physical, boundary
        summary.update(stage='complete', complete=True, candidates=rows,
                       alpha1_nonfinite_reproduced=not np.isfinite(rows[0]['total_loss']))
        persist()
    except Exception as e:
        summary.update(stage='error', error=f'{type(e).__name__}: {e}')
        persist()
        raise
    finally:
        visual.torch.autograd.grad = original_grad


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('production-code','source-dir','input-dir','target-archive','output-dir'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--physical-gpu', type=int, default=0)
    p.add_argument('--source-commit', required=True)
    args = p.parse_args()
    sys.path.insert(0, str(Path(__file__).parent))
    import run_sandwich_best_restart_2um as restart
    import run_sandwich_lbfgs_2um as entry
    run = restart.load_production(args.production_code)
    import jax, optax, torch, torchvision, os
    assert not jax.config.jax_enable_x64 and jax.devices()[0].platform == 'gpu'
    assert os.environ['CUDA_VISIBLE_DEVICES'] == str(args.physical_gpu)
    assert jax.__version__ == '0.6.2' and optax.__version__ == '0.2.8'
    assert torch.__version__ == '2.11.0+cu128' and torchvision.__version__ == '0.26.0+cu128'
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for folder in ('reports','numpy'):
        (args.output_dir/folder).mkdir()
    config = json.loads((args.source_dir/'config.json').read_text())
    assert config['physics'] == run.reference.PHYSICS
    assert config['optimizer'] == dict(kind='optax_lbfgs_backtracking', optax_version=optax.__version__, **entry.SETTINGS)
    target = run.mirror.read(args.target_archive)
    run.sandwich.validate_target(target)
    visual = run.production.InitialNormalizedLoss(target['boundary'][None], args.output_dir/'reports/normalization.json')
    visual.freeze_scales(config['loss']['normalization'])
    assert visual.metadata == config['visual_loss']
    run.base._atomic_json(args.output_dir/'reports/config.json', dict(
        diagnostic_commit=args.source_commit, production_commit=restart.PRODUCTION_COMMIT,
        source_config=config, source_dir=str(args.source_dir), alphas=[1.,.5,.25],
        physical_gpu=args.physical_gpu, jax=jax.__version__, optax=optax.__version__,
        torch=torch.__version__, torchvision=torchvision.__version__))
    try:
        exp = run.build_experiment(args, target, visual)
        saved = run.mirror.read(args.source_dir/'controller.npz')
        for k,v in exp['controls'].items(): np.testing.assert_array_equal(v,saved[k])
        diagnose(run, entry, args, visual, exp)
    except Exception as e:
        run.base._atomic_json(args.output_dir/'reports/runner_error.json', dict(error=f'{type(e).__name__}: {e}'))
        raise


if __name__ == '__main__':
    main()
