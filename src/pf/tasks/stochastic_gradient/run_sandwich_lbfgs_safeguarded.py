"""Five safeguarded Optax L-BFGS outer iterations from the frozen l1 state."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

L1_LOSS = 1.855802297592163
U8_LOSS = 1.8993297815322876
MEMORY = 10


def history_size(state):
    return min(max(int(state.count)-1, 0), MEMORY)


def history_direction(q, gradient, state):
    """Native good-pair update; skip bad pairs without evicting valid history."""
    import jax.numpy as jnp
    import optax
    from optax._src.transform import _precondition_by_lbfgs

    native = optax.scale_by_lbfgs(memory_size=MEMORY, scale_init_precond=True)
    sy = None if int(state.count) == 0 else float(jnp.vdot(q-state.params, gradient-state.updates))
    if sy is not None and not np.isfinite(sy):
        raise RuntimeError('Nonfinite curvature')
    kept = sy is not None and sy > 0
    if sy is None or kept:
        hg, new_state = native.update(gradient, state, q)
    else:
        # count indexes retained pairs, not outer iterations. The next secant
        # still uses the immediately preceding accepted q and gradient.
        if history_size(state):
            latest = (int(state.count)-2) % MEMORY
            s = state.diff_params_memory[latest]
            y = state.diff_updates_memory[latest]
            scale = jnp.vdot(s, y)/jnp.vdot(y, y)
        else:
            scale = jnp.minimum(1., 1./optax.tree.norm(gradient))
        hg = _precondition_by_lbfgs(gradient, state.diff_params_memory,
            state.diff_updates_memory, state.weights_memory, scale,
            (state.count-1) % MEMORY)
        new_state = state._replace(params=q, updates=gradient)
    return -hg, new_state, sy, kept


def descent_direction(q, gradient, direction, state):
    import jax.numpy as jnp
    import optax

    if not np.isfinite(np.asarray(direction)).all():
        raise RuntimeError('Nonfinite L-BFGS direction')
    raw_dot = float(jnp.vdot(gradient, direction))
    fallback = raw_dot >= 0
    if fallback:
        direction = -gradient
        state = optax.scale_by_lbfgs(memory_size=MEMORY).init(q)._replace(
            count=jnp.asarray(1, jnp.int32), params=q, updates=gradient)
    return direction, state, raw_dot, fallback


def feasible_step(q, direction):
    """Largest legal scalar step, rounded inward only when FP32 requires it."""
    import jax
    import jax.numpy as jnp
    import optax

    x, p = np.asarray(q), np.asarray(direction)
    assert np.isfinite(x).all() and np.isfinite(p).all() and ((x >= 0) & (x <= 1)).all()
    x64, p64 = x.astype(np.float64), p.astype(np.float64)
    limits = np.full(x.shape, np.inf)
    np.divide(1-x64, p64, out=limits, where=p64 > 0)
    np.divide(-x64, p64, out=limits, where=p64 < 0)
    maximum = float(limits.min())
    cap = min(1., maximum)
    alpha = np.asarray(cap, dtype=x.dtype)
    if float(alpha) > cap:
        alpha = np.nextafter(alpha, np.asarray(0, dtype=x.dtype))
    add = jax.jit(lambda a: optax.tree.add_scale(q, a, direction))
    adjustments = 0
    while True:
        trial = np.asarray(add(jnp.asarray(alpha)))
        if ((trial >= 0) & (trial <= 1)).all():
            break
        alpha = np.nextafter(alpha, np.asarray(0, dtype=x.dtype))
        adjustments += 1
        if adjustments > 16:
            raise RuntimeError('Cannot represent legal boundary step')
    return maximum, float(alpha), adjustments


def native_search(alpha0):
    import optax
    return optax.scale_by_backtracking_linesearch(max_backtracking_steps=2,
        decrease_factor=.5, max_learning_rate=alpha0, store_grad=False)


def allow_nonfinite_forward(visual):
    """Only forward callback returns NaN to native rejection; backward unchanged."""
    original = visual.evaluate
    def evaluate(boundary, need_grad=False):
        if need_grad:
            return original(boundary, need_grad=True)
        torch = visual.torch
        with torch.no_grad():
            value, components = visual.evaluate_torch(torch.tensor(np.asarray(boundary), dtype=torch.float32))
        return dict(total=np.asarray(value.detach(), np.float32),
                    **{k:np.asarray(v.detach(), np.float32) for k,v in components.items()})
    visual.evaluate = evaluate


def optimize(run, entry, args, visual, exp, config, old):
    import jax
    import jax.numpy as jnp
    import optax

    started = time.monotonic()
    q = jnp.asarray(old['q'])
    state = optax.scale_by_lbfgs(memory_size=MEMORY).init(q)
    counts = dict(backward=0, image_backward=0, trial_forward=0, trial_completed=0,
                  thermal_slice=0, thermal_full=0)
    rows, steps, trials = [], [], []
    observed = {}
    summary = dict(stage='starting', finished=False, accepted_updates=0, history_empty_at_start=True,
                   best_loss=L1_LOSS, best_iteration=0, stop_reason=None)
    thermal = run.wd.thermal_functions(exp)
    original_grad = visual.torch.autograd.grad
    def count_grad(*a, **kw):
        counts['image_backward'] += 1
        return original_grad(*a, **kw)
    visual.torch.autograd.grad = count_grad

    def persist():
        summary.update(counts=counts.copy(), wall_seconds=time.monotonic()-started,
                       final_history_size=history_size(state))
        run.base._atomic_json(args.output_dir/'reports/summary.json', summary)
        for name, data in [('trajectory',rows), ('outer_iterations',steps), ('trials',trials)]:
            if data:
                run.base._atomic_csv(args.output_dir/f'reports/{name}.csv', data, tuple(data[0]))

    def capture(index, value, aux, seconds, incoming=None):
        counts['thermal_slice'] += 1
        saved, row = run.capture(args, exp, visual, index, q, value, aux, seconds,
                                thermal, None, optimizer_state=None)
        saved.update(label=np.asarray(f's{index}'), state_role=np.asarray('accepted'))
        (args.output_dir/f'numpy/u{index:02d}.npz').replace(args.output_dir/f'numpy/s{index:02d}.npz')
        run.base._atomic_savez(args.output_dir/f'numpy/s{index:02d}.npz', **saved)
        improved = float(value) < summary['best_loss']
        if improved:
            summary.update(best_loss=float(value), best_iteration=index)
        row.update(iteration=f's{index}', q_min=float(q.min()), q_max=float(q.max()),
                   beats_l1=float(value)<L1_LOSS, beats_u8=float(value)<U8_LOSS,
                   accepted_alpha=None if incoming is None else incoming['accepted_alpha'],
                   forward_trials=0 if incoming is None else incoming['forward_trials'],
                   gradient_norm=None if incoming is None else incoming['gradient_norm'],
                   direction_norm=None if incoming is None else incoming['direction_norm'],
                   g_dot_p=None if incoming is None else incoming['g_dot_p'],
                   curvature_sy=None if incoming is None else incoming['curvature_sy'],
                   pair_kept=None if incoming is None else incoming['pair_kept'],
                   fallback=False if incoming is None else incoming['fallback'],
                   alpha_max=None if incoming is None else incoming['alpha_max'],
                   history_size=history_size(state), cumulative_forward=counts['trial_forward'],
                   cumulative_backward=counts['backward'], wall_seconds=time.monotonic()-started)
        rows.append(row)
        for name in ['latest'] + (['best'] if improved or index == 0 else []):
            entry.save_checkpoint(args.output_dir/f'checkpoints/{name}.npz', q, state, index, value, config)
        counts['thermal_full'] += 1
        maximum, _ = run.base._run_compiled(exp['full_maximum'], aux['power_W'])
        eta, maximum = np.asarray(aux['eta']), np.asarray(maximum).reshape(-1)
        assert eta.shape == (1300000,20) and eta.dtype == maximum.dtype == np.float32
        assert np.isfinite(eta).all() and np.isfinite(maximum).all()
        assert run.wd.geometry.temperature_parity(maximum.reshape(exp['shape'])[:,50], saved['maximum_temperature_xz'])['passed']
        full = dict(saved, eta=eta, maximum_temperature=maximum)
        for name in ['latest'] + (['s00'] if index == 0 else []) + (['best'] if improved or index == 0 else []):
            run.base._atomic_savez(args.output_dir/f'numpy/morphology/{name}.npz', **full)
        summary.update(accepted_updates=index, final_loss=float(value))
        persist()

    def begin(candidate):
        x = np.asarray(candidate)
        if not np.isfinite(x).all() or not ((x>=0)&(x<=1)).all():
            raise RuntimeError('Candidate outside bounds before simulation')
        counts['trial_forward'] += 1
        number = counts['trial_forward']-observed['forward_before']
        alpha = observed['alpha0'] * .5**(number-1)
        trials.append(dict(outer=observed['outer'], trial=number, alpha=alpha,
            q_min=float(x.min()), q_max=float(x.max()), total_loss=None, wd_raw=None,
            density_raw=None, finite=None, simulation_finite=None,
            cumulative_forward=counts['trial_forward'], cumulative_backward=counts['backward']))
        run.base._atomic_savez(args.output_dir/f'numpy/trial_s{observed["outer"]:02d}_{number}.npz', q=x)
        persist()
        return x

    def finish(candidate, value, aux):
        counts['trial_completed'] += 1
        # Check physical and loss representations without adding a PF evaluation.
        physical_finite = bool(np.isfinite(aux['eta']).all() and np.isfinite(aux['rectangular_boundary']).all())
        finite = bool(np.isfinite(value) and physical_finite and np.isfinite(aux['wd_raw']) and np.isfinite(aux['density_raw']))
        search_value = np.asarray(value if finite else np.inf, np.float32)
        observed['last'] = (np.asarray(candidate), np.asarray(value), aux)
        trials[-1].update(total_loss=float(value), wd_raw=float(aux['wd_raw']),
            density_raw=float(aux['density_raw']), finite=finite, simulation_finite=physical_finite)
        persist()
        return search_value

    value_fn = entry.trial_value_fn(exp['objective'], begin, finish)
    try:
        persist()
        for outer in range(1,6):
            summary.update(stage='gradient', active_outer=outer)
            persist()
            counts['backward'] += 1
            result, seconds = run.base._run_compiled(exp['gradient_compiled'], q)
            (value, aux), gradient = jax.device_get(result)
            assert counts['image_backward'] == counts['backward']
            if not np.isfinite(gradient).all():
                raise RuntimeError('Nonfinite production gradient')
            if outer == 1:
                np.testing.assert_array_equal(value, old['total_loss'])
                check = entry.check_source_boundary(aux['rectangular_boundary'], old['boundary'])
                run.base._atomic_json(args.output_dir/'reports/s0_check.json', dict(
                    loss_exact=True, q_exact=True, history_empty=history_size(state)==0,
                    normalization=visual.scales, **check))
                capture(0,value,aux,seconds)
            else:
                np.testing.assert_allclose(value, rows[-1]['total_loss'], rtol=1e-6, atol=1e-7)
            del aux, result
            gradient = jnp.asarray(gradient)
            p, next_state, sy, kept = history_direction(q,gradient,state)
            p, next_state, raw_dot, fallback = descent_direction(q,gradient,p,next_state)
            alpha_max, alpha0, ulps = feasible_step(q,p)
            step = dict(outer=outer, from_state=f's{outer-1}', start_loss=float(value),
                gradient_norm=float(np.linalg.norm(np.asarray(gradient,np.float64))),
                direction_norm=float(np.linalg.norm(np.asarray(p,np.float64))),
                raw_g_dot_p=raw_dot, g_dot_p=float(jnp.vdot(gradient,p)), curvature_sy=sy,
                pair_kept=kept, fallback=fallback, history_size=history_size(next_state),
                alpha_max=alpha_max, alpha0=alpha0, boundary_rounding_ulps=ulps,
                accepted_alpha=None, forward_trials=0, trial_loss=None, decrease_error=None,
                status='direction_ready', cumulative_forward=counts['trial_forward'],
                cumulative_backward=counts['backward'], wall_seconds=time.monotonic()-started)
            steps.append(step)
            run.base._atomic_savez(args.output_dir/f'numpy/direction_s{outer:02d}.npz',
                q=np.asarray(q), gradient=np.asarray(gradient), direction=np.asarray(p))
            print(json.dumps(step),flush=True)
            state = next_state  # Contains only pairs between accepted states.
            entry.save_checkpoint(args.output_dir/'checkpoints/latest.npz', q,state,outer-1,value,config)
            persist()
            if alpha0 <= 0 or not float(jnp.linalg.norm(p)) or np.array_equal(np.asarray(q+alpha0*p),np.asarray(q)):
                step['status']='no_positive_representable_feasible_step'
                summary['stop_reason']=step['status']
                break
            observed.update(outer=outer,alpha0=alpha0,forward_before=counts['trial_forward'],last=None)
            summary['stage']='line_search'
            persist()
            search=native_search(alpha0)
            updates, search_state=search.update(p,search.init(q),q,value=value,grad=gradient,value_fn=value_fn)
            jax.block_until_ready((updates,search_state));jax.effects_barrier()
            actual=counts['trial_forward']-observed['forward_before']
            assert actual == int(search_state.info.num_linesearch_steps) and 1<=actual<=3
            assert counts['image_backward']==counts['backward']
            accepted = np.isfinite(float(search_state.value)) and float(search_state.info.decrease_error)<=0
            step.update(accepted_alpha=float(search_state.learning_rate) if accepted else None,
                forward_trials=actual,trial_loss=float(search_state.value),
                decrease_error=float(search_state.info.decrease_error),status='accepted' if accepted else 'line_search_failed',
                cumulative_forward=counts['trial_forward'], wall_seconds=time.monotonic()-started)
            if not accepted:
                summary['stop_reason']='line_search_failed'
                persist()
                break
            trial_q, trial_value, trial_aux=observed['last']
            # Commit exactly the candidate evaluated inside native search (FMA rounding included).
            assert np.isfinite(trial_value) and ((trial_q>=0)&(trial_q<=1)).all()
            np.testing.assert_array_equal(trial_value,search_state.value)
            q=jnp.asarray(trial_q)
            capture(outer,trial_value,trial_aux,time.monotonic()-started,step)
            print(json.dumps(dict(state=f's{outer}',loss=float(trial_value),**step)),flush=True)
            observed['last']=None
        summary.update(stage='finished',finished=True,complete=summary['accepted_updates']==5)
        if summary['stop_reason'] is None:
            summary['stop_reason']='five_outer_iterations_completed'
        persist()
    except Exception as e:
        summary.update(stage='error',finished=True,error=f'{type(e).__name__}: {e}')
        persist()
        raise
    finally:
        visual.torch.autograd.grad=original_grad


def plot(run,args):
    import matplotlib.pyplot as plt
    from src.pf.tasks.stochastic_gradient import analyze_sandwich_100d_2um as plots
    plots.style()
    states=[run.mirror.read(p) for p in sorted((args.output_dir/'numpy').glob('s[0-9][0-9].npz'))]
    best=int(np.argmin([float(s['total_loss']) for s in states]))
    target=run.mirror.read(args.target_archive)
    initial=run.mirror.read(args.source_dir/'u00.npz')
    dest=args.output_dir/'figures'
    plots.plate([initial,states[0],states[best]],['Original Init','l1 / s0',f'New Best s{best}'],target,dest/'ipf_comparison.png')
    fig,ax=plt.subplots(figsize=(7,3.5))
    losses=[U8_LOSS]+[float(s['total_loss']) for s in states]
    ax.plot(range(len(losses)),losses,marker='o',label='L-BFGS')
    ax.axhline(U8_LOSS,color='0.4',ls='--',label='Old u8')
    ax.axhline(L1_LOSS,color='#D55E00',ls=':',label='l1 / s0')
    ax.set(xlabel='Accepted state',ylabel='Loss',xticks=range(len(losses)),
           xticklabels=['u8','l1/s0']+[f's{i}' for i in range(1,len(states))])
    ax.legend(frameon=False)
    plots.save_figure(fig,[ax],dest/'loss.png')
    control=run.mirror.read(args.output_dir/'numpy/controller.npz')
    fig,ax=plt.subplots(figsize=(8,3.5))
    for i in sorted({0,best,len(states)-1}|{i for i in (1,2,3,5) if i<len(states)}):
        ax.plot(control['time_active_s']*1e6,states[i]['power_W'],label=f's{i}')
    ax.set(xlabel='Scan time (µs)',ylabel='Power (W)',ylim=(0,800))
    ax.legend(frameon=False,ncol=6)
    plots.save_figure(fig,[ax],dest/'power.png')


def main():
    import run_sandwich_best_restart_2um as restart
    import run_sandwich_lbfgs_2um as entry
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('production-code','source-dir','input-dir','target-archive','output-dir'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--source-commit',required=True)
    p.add_argument('--physical-gpu',type=int,default=0)
    args=p.parse_args()
    started=time.monotonic()
    run=restart.load_production(args.production_code)
    import jax,optax,torch
    assert optax.__version__=='0.2.8' and not jax.config.jax_enable_x64
    assert jax.devices()[0].platform=='gpu' and os.environ['CUDA_VISIBLE_DEVICES']==str(args.physical_gpu)
    args.output_dir.mkdir(parents=True,exist_ok=False)
    for name in ('reports','numpy/morphology','checkpoints','figures'):
        (args.output_dir/name).mkdir(parents=True)
    config=json.loads((args.source_dir/'config.json').read_text())
    assert config['physics']==run.reference.PHYSICS
    old=run.mirror.read(args.source_dir/'l01.npz')
    assert old['q'].shape==(100,) and old['q'].dtype==np.float32 and float(old['total_loss'])==L1_LOSS
    target=run.mirror.read(args.target_archive)
    run.sandwich.validate_target(target)
    visual=run.production.InitialNormalizedLoss(target['boundary'][None],args.output_dir/'reports/normalization.json')
    visual.freeze_scales(config['loss']['normalization'])
    assert visual.metadata==config['visual_loss']
    allow_nonfinite_forward(visual)
    config.update(experiment_commit=args.source_commit,production_commit=restart.PRODUCTION_COMMIT,
        source_dir=str(args.source_dir),source_state='l1',physical_gpu=args.physical_gpu,
        runtime_versions=dict(jax=jax.__version__,optax=optax.__version__,torch=torch.__version__),
        optimizer=dict(kind='safeguarded_optax_lbfgs',memory_size=10,empty_history=True,outer_iterations=5,
            pair_rule='s_dot_y > 0',fallback='clear history; p=-g if g_dot_p>=0',
            alpha_rule='min(1,alpha_max); round scalar inward if needed',
            line_search=dict(max_backtracking_steps=2,actual_trial_limit=3,decrease_factor=.5,
                store_grad=False,slope_rtol=1e-4,atol=0.,rtol=0.)))
    run.base._atomic_json(args.output_dir/'reports/config.json',config)
    try:
        exp=run.build_experiment(args,target,visual)
        assert 'objective' in exp
        control=run.mirror.read(args.source_dir/'controller.npz')
        for k,v in exp['controls'].items(): np.testing.assert_array_equal(v,control[k])
        run.base._atomic_savez(args.output_dir/'numpy/controller.npz',**control)
        optimize(run,entry,args,visual,exp,config,old)
        plot(run,args)
        f=args.output_dir/'reports/summary.json'
        summary=json.loads(f.read_text())
        summary.update(figures_complete=True,total_wall_seconds=time.monotonic()-started)
        run.base._atomic_json(f,summary)
    except Exception as e:
        run.base._atomic_json(args.output_dir/'reports/runner_error.json',dict(error=f'{type(e).__name__}: {e}'))
        raise


if __name__=='__main__':
    main()
