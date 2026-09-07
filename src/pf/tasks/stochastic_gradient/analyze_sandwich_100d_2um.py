"""Offline figures and Adam/state audit for the fixed Sandwich diagnostic."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

from src.pf.tasks.stochastic_gradient import sandwich_100d_2um as sandwich
from src.pf.tasks.stochastic_gradient import mirror_morphology_2um as mirror
from src.pf.tasks.stochastic_gradient.analyze_mirror_morphology_design_2um import validate_run
from src.pf.tasks.stochastic_gradient.analyze_300w300w_wd_50step_2um import style, save_figure


def expressivity_plot(data, path):
    import matplotlib.pyplot as plt
    style()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8,3))
    ax.plot(data['basis_tau'],data['reference_power_W'],color='0.25',label='Reference',lw=1.5)
    ax.plot(data['basis_tau'],data['fit_12_W'],label='12 controls',color='#D55E00')
    ax.plot(data['basis_tau'],data['fit_100_W'],label='100 controls',color='#0072B2')
    ax.set(xlabel='Spline coordinate',ylabel='Power (W)',xlim=(0,1),ylim=(0,800))
    ax.legend(frameon=False,ncol=3)
    save_figure(fig,[ax],path)


def target_panel(ax,target):
    ax.imshow(target['morphology_rgb_feathered'],origin='lower',extent=mirror.EXTENT,
              interpolation='nearest',aspect='equal')
    ax.set(xlim=(0,520),ylim=(0,100),xlabel=r'$x$ (µm)',ylabel=r'$z$ (µm)',xticks=(0,260,520),yticks=(0,50,100))
    ax.set_title('Target',loc='left',fontsize=9)


def candidate_panel(ax,state,label):
    fields=dict(dominant_xz=state['eta_xz'].argmax(-1),
                melted_xz=state['maximum_temperature_xz']>=float(state['liquidus_temperature']),colors=state['colors'])
    mirror.draw_morphology(ax,fields,label)


def plate(states,labels,target,path,boundary=False):
    import matplotlib.pyplot as plt
    fig, axes=plt.subplots(len(states)+1,1,figsize=(8,1.8*(len(states)+1)),squeeze=False)
    for ax,state,label in zip(axes[:-1,0],states,labels,strict=True):
        if boundary:
            ax.imshow(state['boundary'],origin='lower',cmap='gray_r',vmin=0,vmax=1,
                      extent=mirror.EXTENT,aspect='equal',interpolation='nearest')
            ax.set(xlim=(8,506),ylim=(0,100),xlabel=r'$x$ (µm)',ylabel=r'$z$ (µm)',xticks=(8,257,506),yticks=(0,50,100))
            ax.set_title(label,loc='left',fontsize=9)
        else:
            candidate_panel(ax,state,label)
    ax=axes[-1,0]
    if boundary:
        ax.imshow(target['boundary'],origin='lower',cmap='gray_r',vmin=0,vmax=1,
                  extent=mirror.EXTENT,aspect='equal',interpolation='nearest')
        ax.set(xlim=(8,506),ylim=(0,100),xlabel=r'$x$ (µm)',ylabel=r'$z$ (µm)',xticks=(8,257,506),yticks=(0,50,100))
        ax.set_title('Target',loc='left',fontsize=9)
    else:
        target_panel(ax,target)
    save_figure(fig,axes[:,0],path)


def state_plots(run_dir,u,target_archive):
    """Render only reloaded actual projections, never live PF arrays."""
    import matplotlib.pyplot as plt
    style()
    state=mirror.read(run_dir/f'numpy/u{u:02d}.npz')
    target=mirror.read(target_archive)
    sandwich.validate_target(target)
    destination=run_dir/'figures/states'
    destination.mkdir(parents=True,exist_ok=True)
    plate([state],[f'u{u}'],target,destination/f'u{u:02d}_morphology.png')
    plate([state],[f'u{u}'],target,destination/f'u{u:02d}_boundary.png',True)
    if u==0:
        fig,ax=plt.subplots(figsize=(8,1.8))
        target_panel(ax,target)
        save_figure(fig,[ax],run_dir/'figures/target.png')


def analyze(run_dir,target_archive,snapshot_dir=None):
    import matplotlib.pyplot as plt
    style()
    summary=json.loads((run_dir/'reports/summary.json').read_text())
    total_updates=summary.get('total_updates',10)
    milestones=tuple(range(0,total_updates+1,10))
    states,rows,control=validate_run(run_dir,complete=summary['complete'],n_updates=total_updates,
        initial_q=sandwich.initial_q(),milestones=milestones,trajectory_name='trajectory.csv')
    analysis_root=run_dir if snapshot_dir is None else snapshot_dir
    destination=analysis_root/'figures'
    destination.mkdir(parents=True,exist_ok=True)
    target=mirror.read(target_archive)
    sandwich.validate_target(target)
    n=len(states)
    u=np.arange(n)
    best=int(np.argmin([float(r['total_loss']) for r in rows]))
    last=n-1
    if total_updates>10:
        chosen=[i for i in milestones if i<n]
        if best not in chosen:
            chosen.append(best)
        plate([states[i] for i in chosen],[f'Best u{i}' if i==best else f'u{i}' for i in chosen],target,
              destination/'milestones_target_morphology.png')
    plate([states[0],states[best],states[-1]],['Initial u0',f'Best u{best}',f'u{last}'],target,
          destination/('u0_best_u10_target_morphology.png' if last==10 else 'u0_best_current_target_morphology.png'))
    plate([states[0],states[best],states[-1]],['Initial u0',f'Best u{best}',f'u{last}'],target,
          destination/'boundary_comparison.png',True)
    fig,axes=plt.subplots(2,1,figsize=(7,5))
    for key,label in [('total_loss','Total'),('wd_normalized','WD / WD0'),('density_normalized','Density / density0')]:
        axes[0].plot(u,[float(r[key]) for r in rows],label=label)
    for size in (5,15,31):
        axes[1].plot(u,[float(r[f'density_{size}px']) for r in rows],label=f'{size} px')
    for ax,label in zip(axes,('Normalized loss','Density loss'),strict=True):
        ax.set(xlabel='Update',ylabel=label,xlim=(0,total_updates));ax.legend(frameon=False,ncol=3)
    save_figure(fig,axes,destination/'loss.png')
    colors=plt.get_cmap('viridis')(np.linspace(0,.9,n))
    t=control['time_active_s']*1e6
    def seams(ax):
        for value,label in zip(control['seam_time_s']*1e6,('Left / middle','Middle / right'),strict=True):
            ax.axvline(value,color='.35',lw=.9,ls='--')
            ax.text(value,1.02,label,transform=ax.get_xaxis_transform(),ha='center',va='bottom',fontsize=7)
        ax.set(xlabel='Scan time (µs)',xlim=(0,float(control['emission_dt_s'])*134*1e6))
    fig,ax=plt.subplots(figsize=(8,3.4))
    for i,(s,color) in enumerate(zip(states,colors,strict=True)):
        ax.plot(t,s['power_W'],label=f'u{i}' if n<=11 or i in milestones or i in (best,last) else None,color=color)
    seams(ax);ax.set(ylabel='Power (W)',ylim=(0,800));ax.legend(frameon=False,ncol=6,fontsize=7,loc='upper center')
    save_figure(fig,[ax],destination/'P_trajectory.png')
    fig,ax=plt.subplots(figsize=(7,3.5))
    image=ax.imshow(np.stack([s['q'] for s in states]).T,origin='lower',aspect='auto',vmin=0,vmax=1,
                    extent=(-.5,n-.5,.5,100.5),cmap='viridis',interpolation='nearest')
    ax.set(xlabel='Update',ylabel='Control point',xticks=u if n<=11 else np.arange(0,n,5))
    fig.colorbar(image,ax=ax,label=r'$q$')
    save_figure(fig,[ax],destination/'q_trajectory.png')
    fig,ax=plt.subplots(figsize=(7,3))
    for name in sandwich.SEGMENTS:
        ax.plot(u,[float(r[f'P_{name}_mean']) for r in rows],label=name.capitalize())
    ax.set(xlabel='Update',ylabel='Mean power (W)',xlim=(0,total_updates),ylim=(0,800));ax.legend(frameon=False,ncol=3)
    save_figure(fig,[ax],destination/'segment_power_evolution.png')
    fig,axes=plt.subplots(3,1,figsize=(8,7))
    diagnostics=[]
    for i,s in enumerate(states):
        if not bool(s['gradient_evaluated']):
            continue
        gradient=s['gradient_q']
        axes[0].plot(np.arange(1,101),gradient,color=colors[i],label=f'u{i}' if n<=11 or i in milestones or i in (best,last) else None)
        axes[1].plot(t,s['minus_gradient_power_direction'],color=colors[i])
        update_path=run_dir/f'numpy/update_{i:02d}.npz'
        if update_path.exists():
            update=mirror.read(update_path)
            axes[2].plot(t,update['actual_power_change_W'],color=colors[i])
        diagnostics.append(dict(update=i,gradient_positive_fraction=float(np.mean(gradient>0)),
            gradient_negative_fraction=float(np.mean(gradient<0)),gradient_l2=float(np.linalg.norm(gradient.astype(np.float64))),
            projected_direction=sandwich.power_diagnostics(s['minus_gradient_power_direction'],control)))
    axes[0].set(xlabel='Control point',ylabel=r'$\partial L/\partial q$',xlim=(1,100))
    axes[0].legend(frameon=False,ncol=5,fontsize=7)
    axes[1].set(ylabel='Descent direction (W)');seams(axes[1])
    axes[2].set(ylabel='Adam power change (W)');seams(axes[2])
    save_figure(fig,axes,destination/'grad_q.png')
    summary['analysis']=dict(evaluated_through=last,best_update=best,gradient_diagnostics=diagnostics,
        current_power=sandwich.power_diagnostics(states[-1]['power_W'],control),
        loss_reduction_fraction=1-float(rows[-1]['total_loss'])/float(rows[0]['total_loss']),
        morphology_assessment='Review the retained images by segment; scalar loss is not scientific success',pf_calls=0)
    # Runner alone owns summary.json while active; offline analysis owns this file.
    from src.pf.tasks.stochastic_gradient.run_sandwich_100d_10step_2um import base
    base._atomic_json(analysis_root/'reports/analysis.json',summary['analysis'])
    print(json.dumps(summary['analysis']),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--target-archive',type=Path,required=True)
    parser.add_argument('--snapshot-dir',type=Path)
    args=parser.parse_args()
    analyze(args.run_dir,args.target_archive,args.snapshot_dir)
