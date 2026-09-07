"""Fixed Sandwich Target, normalized 100-DoF B-spline, ten Adam updates."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np

from src.pf.tasks.stochastic_gradient import sandwich_100d_2um as sandwich
from src.pf.tasks.stochastic_gradient import mirror_morphology_2um as mirror
from src.pf.tasks.stochastic_gradient import run_mirror_morphology_design_2um as production
from src.pf.tasks.stochastic_gradient import diagnose_600w200w_wd_forward_2um as reference
from src.pf.tasks.stochastic_gradient import run_local_wd_density_10step_2um as wd

base = wd.base
ADAM, LEARNING_RATE = production.ADAM, production.LEARNING_RATE


def build_experiment(args, target, visual):
    import jax
    import jax.numpy as jnp
    from src.pf.orientations import build_orientation_bank
    from src.pf.tasks.stochastic_gradient.run_hard_v2_fixed_bbox_different_init_50step_2um import build_different_init_problems
    from src.pf.ss316l_design.roi_vgg_design import roi_soft_boundary

    frozen = json.loads((args.input_dir / "forward/reports/run_config.json").read_text())
    if frozen["physics"] != reference.PHYSICS or frozen["roi"] != list(mirror.BBOX):
        raise RuntimeError("STOP: reference physics/ROI changed")
    for key, value in frozen["loss_settings"].items():
        if visual.metadata[key] != value:
            raise RuntimeError(f"STOP: visual setting changed: {key}")
    controls = sandwich.controls()
    candidate, _, provenance = build_different_init_problems(args.input_dir / "seed2_raster.tesr")
    for name in ("crn", "initial", "target"):
        actual = base._jsonable({k: v for k, v in provenance[name].items() if k != "path"})
        expected = {k: v for k, v in frozen["source_metadata"][name].items() if k != "path"}
        if actual != expected:
            raise RuntimeError(f"STOP: frozen candidate input changed: {name}")
    problem, primal, maximum = reference.build_forward(candidate)
    roi = np.zeros((50, 260), np.float32)
    z0, z1, x0, x1 = mirror.BBOX
    roi[z0:z1, x0:x1] = 1
    roi_device = jnp.asarray(roi)
    basis = jnp.asarray(controls["basis_matrix"])
    target_boundary = jnp.asarray(target["boundary"])

    def objective(q):
        power = mirror.power_from_q(basis, q)
        result = primal(power)
        eta_xz = result["eta"].reshape((*mirror.SHAPE, -1))[:, 50]
        boundary = roi_soft_boundary(eta_xz, roi_device, mirror.BBOX, beta=10.)
        total, terms = visual.loss(boundary[None])
        return total, dict(**terms, eta=result["eta"], power_W=power, rectangular_boundary=boundary,
                           objective_boundary_mse=jnp.mean((boundary - target_boundary) ** 2),
                           fired=result["state"].fired, blocked=result["blocked"],
                           maximum_opportunities=result["maximum_opportunities"],
                           **{key: result[key] for key in reference.HEALTH})

    q0 = jnp.asarray(sandwich.initial_q())
    wd.event("building", physical_gpu=args.physical_gpu, power_scale_W=mirror.POWER_SCALE_W)
    forward = jax.jit(objective).lower(q0).compile()
    gradient = jax.jit(jax.value_and_grad(objective, has_aux=True)).lower(q0).compile()
    colors = np.asarray(build_orientation_bank(int(problem["config"].num_orientations), seed=1).ipf_z_colors)
    return dict(problem=problem, shape=mirror.SHAPE, controls=controls,
                forward_compiled=forward, gradient_compiled=gradient, full_maximum=maximum,
                source_metadata=provenance, colors=colors,
                liquidus_temperature=problem["config"].nucleation.liquidus_temperature)



def capture(args, exp, visual, u, q, value, aux, seconds, thermal, gradient=None, optimizer_state=None):
    state, row = wd.capture(args, exp, visual, u, q, value, aux, seconds, thermal, gradient)
    state.update(schema_name=np.asarray('sandwich_100d_state'),
                 state_role=np.asarray('initial' if u==0 else 'final' if u==getattr(args,'total_updates',10) else 'candidate'),
                 eta_xz=np.asarray(aux['eta']).reshape((*sandwich.SHAPE, -1))[:,50].copy(),
                 colors=exp['colors'], liquidus_temperature=np.asarray(exp['liquidus_temperature']),
                 gradient_evaluated=np.asarray(gradient is not None), power_scale_W=np.asarray(800., np.float32))
    row.update(sandwich.power_diagnostics(state['power_W'], exp['controls']),
               boundary_mse=float(aux['objective_boundary_mse']), gradient_evaluated=gradient is not None,
               q_gradient_l2=None if gradient is None else float(np.linalg.norm(np.asarray(gradient,np.float64))),
               gradient_positive_fraction=None if gradient is None else float(np.mean(np.asarray(gradient)>0)),
               q_at_zero_count=int(np.count_nonzero(np.asarray(q)==0)),
               q_at_one_count=int(np.count_nonzero(np.asarray(q)==1)))
    row['zero_power_sample_count'] = int(np.count_nonzero(state['power_W']==0))
    if optimizer_state is not None:
        state.update(adam_mu=np.asarray(optimizer_state[0].mu), adam_nu=np.asarray(optimizer_state[0].nu),
                     adam_count=np.asarray(optimizer_state[0].count))
        row['adam_count'] = int(optimizer_state[0].count)
    if gradient is not None:
        state['gradient_q'] = np.asarray(gradient)
        state['minus_gradient_power_direction'] = 800.*exp['controls']['basis_matrix'] @ (-np.asarray(gradient))
    if state['eta_xz'].dtype != np.float32 or not np.isfinite(state['eta_xz']).all():
        raise RuntimeError('STOP: invalid actual morphology projection')
    np.testing.assert_allclose(state['power_W'], np.asarray(mirror.power_from_q(exp['controls']['basis_matrix'],q)),
                               rtol=0, atol=mirror.POWER_ATOL_W)
    base._atomic_savez(args.output_dir / f'numpy/u{u:02d}.npz', **state)
    return state, row


def physical_u0_check(state, reference_state):
    old_boundary = wd.shared.boundary_from_xz(reference_state['eta_xz'], sandwich.BBOX, 10.)
    thermal = wd.geometry.temperature_parity(state['maximum_temperature_xz'], reference_state['maximum_temperature_xz'])
    boundary_delta = np.asarray(state['boundary']-old_boundary)
    checks = dict(power=np.allclose(state['power_W'],reference_state['power_W'],rtol=0,atol=mirror.POWER_ATOL_W),
        fired=np.array_equal(state['fired'],reference_state['fired']),
        blocked=np.array_equal(state['blocked'],reference_state['blocked']), thermal=thermal['passed'])
    return dict(passed=bool(all(checks.values())), checks={k:bool(v) for k,v in checks.items()},
                boundary_max_abs=float(np.max(np.abs(boundary_delta))),
                boundary_rms=float(np.sqrt(np.mean(boundary_delta**2))),
                boundary_within_1e_6=bool(np.max(np.abs(boundary_delta)) <= 1e-6),
                boundary_report_only=True, thermal=thermal)


def checkpoint(path, q, optimizer_state, u, value, config):
    production.save_checkpoint(path,q,optimizer_state,u,value,config,kind='sandwich_100d_adam')


def run_updates(args, exp, visual, config, summary, u0, *, resume=None, total_updates=10):
    import jax
    import jax.numpy as jnp
    import optax
    from src.pf.tasks.stochastic_gradient.analyze_sandwich_100d_2um import state_plots
    optimizer = optax.adam(LEARNING_RATE, **ADAM)
    q = jnp.asarray(sandwich.initial_q())
    optimizer_state = optimizer.init(q)
    thermal = wd.thermal_functions(exp)
    rows, updates = [], []
    best_loss, best_update = float('inf'), 0
    start = 0
    if resume is not None:
        q, optimizer_state = resume['q'], resume['optimizer_state']
        start = resume['update']
        rows, updates = resume['rows'][:start], resume['updates'][:start]
        best_loss, best_update = resume['best_loss'], resume['best_update']
    for u in range(start,total_updates+1):
        terminal = u == total_updates
        summary.update(active_update=u, stage='terminal_forward' if terminal else 'optimizing')
        summary['terminal_forward_calls' if terminal else 'pf_value_gradient_calls'] += 1
        persist(args, summary)
        wd.event('state_started', update=u, terminal=terminal)
        result, seconds = base._run_compiled(exp['forward_compiled'] if terminal else exp['gradient_compiled'], q)
        result = jax.device_get(result)
        if terminal:
            (value, aux), gradient = result, None
        else:
            (value, aux), gradient = result
        state, row = capture(args,exp,visual,u,q,value,aux,seconds,thermal,gradient,optimizer_state)
        if u == 0:
            np.testing.assert_allclose(state['boundary'],u0['boundary'],rtol=0,atol=1e-6)
            np.testing.assert_allclose(value,u0['total_loss'],rtol=1e-5,atol=1e-6)
        if resume is not None and u == start:
            np.testing.assert_allclose(state['boundary'],resume['state']['boundary'],rtol=0,atol=1e-6)
            np.testing.assert_allclose(value,resume['state']['total_loss'],rtol=1e-5,atol=1e-6)
            base._atomic_json(args.output_dir/'reports/resume_check.json',dict(passed=True,update=u,
                boundary_max_abs=float(np.max(np.abs(state['boundary']-resume['state']['boundary']))),
                loss_abs=float(abs(value-resume['state']['total_loss'])),adam_count=int(state['adam_count'])))
        if int(state['adam_count']) != u:
            raise RuntimeError('STOP: state/Adam count mismatch')
        is_best = float(value)<best_loss
        if is_best:
            best_loss,best_update=float(value),u
            checkpoint(args.output_dir/'checkpoints/best.npz',q,optimizer_state,u,value,config)
        checkpoint(args.output_dir/'checkpoints/latest.npz',q,optimizer_state,u,value,config)
        milestone = u % 10 == 0 and not (resume is not None and u == start)
        if milestone or is_best:
            production.save_morphology(args,exp,state,aux['eta'],milestone=milestone,best=is_best,terminal_update=total_updates)
        state_plots(args.output_dir,u,args.target_archive)
        row.update(best_loss_so_far=best_loss,best_update_so_far=best_update)
        rows.append(row)
        base._atomic_csv(args.output_dir/'reports/trajectory.csv',rows,tuple(rows[0]))
        summary.update(evaluated_states=len(rows),completed_updates=u,last_state=row,best_update=best_update,
                       best_loss=best_loss,software_valid=True)
        persist(args,summary)
        wd.event('state',update=u,**{k:row[k] for k in ('total_loss','wd_raw','density_raw','P_min','P_mean','P_max',
                    'P_std','P_peak_to_peak','P_left_mean','P_middle_mean','P_right_mean','q_gradient_l2')})
        if sandwich.at_common_bound(state['power_W']):
            raise RuntimeError('STOP: all active power samples reached the same bound')
        if terminal:
            break
        raw, optimizer_state = optimizer.update(jnp.asarray(gradient),optimizer_state,q)
        next_q = jnp.clip(optax.apply_updates(q,raw),0.,1.)
        if not all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves((raw,next_q,optimizer_state))):
            raise RuntimeError('STOP: nonfinite Adam update')
        arrays, update = production.update_record(u,np.asarray(q),np.asarray(gradient),np.asarray(raw),np.asarray(next_q),optimizer_state[0])
        next_power = np.asarray(mirror.power_from_q(exp['controls']['basis_matrix'],next_q))
        arrays['actual_power_change_W'] = next_power-state['power_W']
        arrays['minus_gradient_power_direction'] = state['minus_gradient_power_direction']
        base._atomic_savez(args.output_dir/f'numpy/update_{u:02d}.npz',**arrays)
        updates.append(update)
        base._atomic_csv(args.output_dir/'reports/updates.csv',updates,tuple(updates[0]))
        if sandwich.at_common_bound(next_power):
            raise RuntimeError('STOP: proposed power curve entirely at the same bound; saved update, no further PF')
        q = next_q
        summary.update(completed_updates=u+1,active_update=u+1)
        persist(args,summary)
        del result,aux
    if len(rows)!=total_updates+1 or len(updates)!=total_updates:
        raise RuntimeError('STOP: unexpected state/update count')
    summary.update(complete=True,stage='complete')
    persist(args,summary)


def persist(args, summary):
    summary['updated_at_unix']=time.time()
    base._atomic_json(args.output_dir/'reports/summary.json',summary)


def run(args):
    import jax
    import jax.numpy as jnp
    import torch
    import optax
    from src.pf.tasks.stochastic_gradient.analyze_sandwich_100d_2um import state_plots
    if jax.config.jax_enable_x64 or jax.devices()[0].platform!='gpu' or not jax.devices('cpu'):
        raise RuntimeError('STOP: FP32 GPU plus CPU backend required')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(args.physical_gpu):
        raise RuntimeError('STOP: physical GPU selection mismatch')
    target=mirror.read(args.target_archive)
    sandwich.validate_target(target)
    wd.event('target_loaded',shape=target['boundary'].shape,dtype=str(target['boundary'].dtype),finite=True,
             min=float(target['boundary'].min()),max=float(target['boundary'].max()),final_feathered=True)
    visual=production.InitialNormalizedLoss(target['boundary'][None],args.output_dir/'reports/normalization.json')
    config=dict(source_commit=args.source_commit,production_base='d02d963',target_archive=str(args.target_archive),
        target_provenance=json.loads(str(target['provenance_json'])),target_kind='locked synthetic observation only',
        input_dir=str(args.input_dir),physics=reference.PHYSICS,physical_gpu=args.physical_gpu,
        initial=dict(seed=2,q=sandwich.initial_q().tolist(),power_W=190.),
        controller=dict(dof=100,bins=134,degree=3,power_scale_W=800.,mapping='P=800*(B@q)',clip=[0.,1.],
                        knots='production clamped uniform',basis_tau='linspace(0,1,134)',tau_active='midpoints (i+0.5)/134'),
        optimizer=dict(name='Adam',learning_rate_q=LEARNING_RATE,**ADAM,updates=10,fresh=True,retain_moments_after_clip=True),
        loss=dict(fixed_bbox=list(sandwich.BBOX),boundary_beta=10.,vertical_flip=True,formula='WD/WD0+density/density0'),
        visual_loss=visual.metadata,full_morphology_updates=[0,10,'best'],
        stop_policy='hard numerical/PF/archive failures or all active powers at same bound; finite loss rises report only',
        environment={k:os.environ.get(k) for k in ('JAX_ENABLE_X64','JAX_PLATFORMS','CUDA_VISIBLE_DEVICES',
                     'XLA_PYTHON_CLIENT_PREALLOCATE','XLA_PYTHON_CLIENT_MEM_FRACTION','TF_GPU_ALLOCATOR')},
        versions=dict(jax=jax.__version__,torch=torch.__version__,optax=optax.__version__))
    summary=dict(complete=False,stage='building',software_valid=False,evaluated_states=0,completed_updates=0,
                 active_update=0,pf_value_gradient_calls=0,terminal_forward_calls=0,normalization_forward_calls=0)
    base._atomic_json(args.output_dir/'reports/config.json',config)
    persist(args,summary)
    exp=build_experiment(args,target,visual)
    config['candidate_inputs']=exp['source_metadata']
    base._atomic_savez(args.output_dir/'numpy/controller.npz',**exp['controls'])
    summary.update(stage='u0_forward',normalization_forward_calls=1)
    persist(args,summary)
    result,seconds=base._run_compiled(exp['forward_compiled'],jnp.asarray(sandwich.initial_q()))
    value,aux=jax.device_get(result)
    u0,row=capture(args,exp,visual,0,jnp.asarray(sandwich.initial_q()),value,aux,seconds,wd.thermal_functions(exp))
    state_plots(args.output_dir,0,args.target_archive)
    check=physical_u0_check(u0,mirror.read(args.reference_u0))
    base._atomic_json(args.output_dir/'reports/u0_check.json',check)
    base._atomic_json(args.output_dir/'reports/u0_forward.json',row)
    if not check['passed']:
        raise RuntimeError(f'STOP: u0 physical parity failed: {check}')
    np.testing.assert_allclose([value,row['wd_normalized'],row['density_normalized']],[2,1,1],rtol=1e-5,atol=1e-6)
    self_score=visual.evaluate(target['boundary'][None])
    if any(float(self_score[k])!=0 for k in ('total','wd_raw','density_raw')):
        raise RuntimeError('STOP: nonzero target self score')
    config['loss']['normalization']=visual.scales
    base._atomic_json(args.output_dir/'reports/config.json',config)
    wd.event('u0_forward_passed',loss=float(value),**visual.scales)
    # Only the compact u0 boundary is needed by the gradient closure check.
    u0={'boundary':u0['boundary'],'total_loss':u0['total_loss']}
    del result,aux
    run_updates(args,exp,visual,config,summary,u0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir',type=Path,required=True)
    parser.add_argument('--target-archive',type=Path,required=True)
    parser.add_argument('--reference-u0',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--source-commit',required=True)
    parser.add_argument('--physical-gpu',type=int,choices=(0,1),default=1)
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=False)
    for sub in ('reports','numpy/morphology','checkpoints','figures'):
        (args.output_dir/sub).mkdir(parents=True)
    try:
        run(args)
    except Exception as error:
        reason=f'{type(error).__name__}: {error}'
        base._atomic_json(args.output_dir/'reports/runner_error.json',dict(error=reason,source_commit=args.source_commit))
        status_path=args.output_dir/'reports/summary.json'
        status=json.loads(status_path.read_text()) if status_path.exists() else {}
        status.update(complete=False,stage='stopped',stop_reason=reason)
        persist(args,status)
        raise


if __name__=='__main__':
    main()
