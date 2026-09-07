"""Continue a completed ten-update Sandwich run from its full latest Adam state."""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import numpy as np

from src.pf.tasks.stochastic_gradient import run_sandwich_100d_10step_2um as run


def restore_latest(parent):
    import jax.numpy as jnp
    import optax
    summary=json.loads((parent/'reports/summary.json').read_text())
    if not summary['complete'] or summary['completed_updates']!=10:
        raise RuntimeError('STOP: parent must have completed all ten updates')
    saved=run.mirror.read(parent/'checkpoints/latest.npz')
    state=run.mirror.read(parent/'numpy/u10.npz')
    if str(saved['checkpoint_kind'])!='sandwich_100d_adam' or int(saved['update'])!=10 or int(saved['adam_count'])!=10:
        raise RuntimeError('STOP: latest checkpoint is not u10 Adam state')
    schema=json.loads(str(saved['field_schema_json']))
    for key,shape,dtype in [('q',(100,),np.float32),('adam_mu',(100,),np.float32),
                           ('adam_nu',(100,),np.float32),('adam_count',(),np.int32)]:
        value=saved[key]
        if value.shape!=shape or value.dtype!=dtype or not np.isfinite(value).all():
            raise RuntimeError(f'STOP: invalid restored field {key}')
        if schema[key]!=dict(shape=list(shape),dtype=np.dtype(dtype).name):
            raise RuntimeError(f'STOP: checkpoint schema mismatch: {key}')
        np.testing.assert_array_equal(value,state[key])
    if np.any(saved['q']<0) or np.any(saved['q']>1) or np.any(saved['adam_nu']<0):
        raise RuntimeError('STOP: invalid q bounds or Adam second moment')
    config=json.loads((parent/'reports/config.json').read_text())
    if json.loads(str(saved['configuration_json']))!=config:
        raise RuntimeError('STOP: checkpoint/config mismatch')
    if config['optimizer']!=dict(name='Adam',learning_rate_q=run.LEARNING_RATE,**run.ADAM,
                                 updates=10,fresh=True,retain_moments_after_clip=True):
        raise RuntimeError('STOP: parent optimizer configuration mismatch')
    q=jnp.asarray(saved['q'])
    optimizer=optax.adam(run.LEARNING_RATE,**run.ADAM)
    template=optimizer.init(q)
    optimizer_state=(template[0]._replace(count=jnp.asarray(saved['adam_count']),
        mu=jnp.asarray(saved['adam_mu']),nu=jnp.asarray(saved['adam_nu'])),*template[1:])
    with (parent/'reports/trajectory.csv').open() as f:
        rows=list(csv.DictReader(f))
    with (parent/'reports/updates.csv').open() as f:
        updates=list(csv.DictReader(f))
    if [int(r['update']) for r in rows]!=list(range(11)) or [int(r['from_update']) for r in updates]!=list(range(10)):
        raise RuntimeError('STOP: parent trajectory is incomplete')
    for row in rows:
        s=run.mirror.read(parent/f"numpy/u{int(row['update']):02d}.npz")
        row['zero_power_sample_count']=int(np.count_nonzero(s['power_W']==0))
    best=min(rows,key=lambda row:float(row['total_loss']))
    return dict(q=q,optimizer_state=optimizer_state,update=10,state=state,rows=rows,updates=updates,
                best_loss=float(best['total_loss']),best_update=int(best['update']),config=config,summary=summary)


def prepare_output(parent, output, resume):
    output.mkdir(parents=True,exist_ok=False)
    for name in ('reports','numpy/morphology','checkpoints','figures'):
        (output/name).mkdir(parents=True)
    # Compact files are copied; large milestone arrays stay at their original paths.
    for path in (parent/'numpy').glob('*.npz'):
        shutil.copy2(path,output/'numpy'/path.name)
    for u in (0,10):
        (output/f'numpy/morphology/u{u:02d}.npz').symlink_to((parent/f'numpy/morphology/u{u:02d}.npz').resolve())
    shutil.copy2(parent/'numpy/morphology/best.npz',output/'numpy/morphology/best.npz')
    for name in ('best.npz','latest.npz'):
        shutil.copy2(parent/'checkpoints'/name,output/'checkpoints'/name)
    for name in ('normalization.json','u0_check.json','u0_forward.json'):
        shutil.copy2(parent/'reports'/name,output/'reports'/name)
    # u10 is republished after its continuation gradient closes against original u10.
    run.base._atomic_csv(output/'reports/trajectory.csv',resume['rows'][:10],tuple(resume['rows'][0]))
    run.base._atomic_csv(output/'reports/updates.csv',resume['updates'],tuple(resume['updates'][0]))


def continue_run(args,resume):
    import jax
    import torch
    import optax
    config=json.loads(json.dumps(resume['config']))
    if jax.config.jax_enable_x64 or jax.devices()[0].platform!='gpu' or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(args.physical_gpu):
        raise RuntimeError('STOP: original FP32 GPU runtime required')
    if config['versions']!=dict(jax=jax.__version__,torch=torch.__version__,optax=optax.__version__):
        raise RuntimeError('STOP: continuation package versions changed')
    args.input_dir=Path(config['input_dir'])
    args.target_archive=Path(config['target_archive'])
    args.total_updates=50
    target=run.mirror.read(args.target_archive)
    run.sandwich.validate_target(target)
    visual=run.production.InitialNormalizedLoss(target['boundary'][None],args.output_dir/'reports/normalization.json')
    scales=json.loads((args.output_dir/'reports/normalization.json').read_text())['scales']
    visual.freeze_scales(scales)
    if scales!=config['loss']['normalization'] or visual.metadata!=config['visual_loss']:
        raise RuntimeError('STOP: original loss configuration/normalization mismatch')
    config.update(source_commit=args.source_commit,parent_run=str(args.parent_run),
        parent_source_commit=resume['config']['source_commit'],full_morphology_updates=[0,10,20,30,40,50,'best'])
    config['optimizer'].update(updates=50,fresh=False)
    config['continuation']=dict(start_update=10,additional_updates=40,adam_state_inherited=True,
        normalization_source=str(args.parent_run/'reports/normalization.json'))
    run.base._atomic_json(args.output_dir/'reports/config.json',config)
    summary=dict(resume['summary'])
    summary.pop('last_state',None)
    summary.update(complete=False,stage='building_continuation',active_update=10,
        evaluated_states=10,completed_updates=10,total_updates=50,parent_run=str(args.parent_run))
    run.persist(args,summary)
    exp=run.build_experiment(args,target,visual)
    if run.base._jsonable(exp['source_metadata'])!=config['candidate_inputs']:
        raise RuntimeError('STOP: continuation physical inputs changed')
    old_control=run.mirror.read(args.parent_run/'numpy/controller.npz')
    for key,value in exp['controls'].items():
        np.testing.assert_array_equal(value,old_control[key])
    run.wd.event('adam_restored',update=10,adam_count=int(resume['optimizer_state'][0].count),
                 inherited_normalization=scales,additional_updates=40)
    run.run_updates(args,exp,visual,config,summary,None,resume=resume,total_updates=50)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-run',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--source-commit',required=True)
    parser.add_argument('--physical-gpu',type=int,default=0)
    args=parser.parse_args()
    resume=restore_latest(args.parent_run)
    prepare_output(args.parent_run,args.output_dir,resume)
    try:
        continue_run(args,resume)
    except Exception as error:
        reason=f'{type(error).__name__}: {error}'
        run.base._atomic_json(args.output_dir/'reports/runner_error.json',dict(error=reason,source_commit=args.source_commit))
        path=args.output_dir/'reports/summary.json'
        summary=json.loads(path.read_text()) if path.exists() else {}
        summary.update(complete=False,stage='stopped',stop_reason=reason)
        run.persist(args,summary)
        raise


if __name__=='__main__':
    main()
