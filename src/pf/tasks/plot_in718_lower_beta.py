"""Offline lower-beta calibration comparison and renderer-gradient history."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from src.pf.calibration import in718_wd as case
from src.pf.tasks.plot_in718_wd_tao import panel,style
from src.pf.tasks.analyze_in718_nucleation_baseline import boundary_metrics
from src.pf.vgg_design.local_wd_density_loss import LocalWassersteinDensity


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    args=p.parse_args()
    root=args.run
    cfg=json.loads((root/'config.json').read_text())
    summary=json.loads((root/'summary.json').read_text())
    selection=json.loads(Path(cfg['selection']).read_text())
    old=Path(selection['previous_best_run'])
    old_metrics=json.loads((old/'preview/metrics.json').read_text())['rows'][1]
    beta,dref=cfg['beta'],cfg['WD0']
    with (root/'models.csv').open() as f:
        history=list(csv.DictReader(f))
    fixed,_=case.load_frozen(cfg['frozen_config']['fixed_inputs'])
    mask,target=fixed['mask'],fixed['target_boundary']
    visual=LocalWassersteinDensity(target[None],scales=dict(wd0=dref,density0=1.),density_enabled=False,vertical_flip=False)
    out=root/'preview'
    out.mkdir(exist_ok=False)
    arrays=dict(mask=mask,target=target)
    states=[]
    for role,folder,file_role in [('Initial',root,'initial'),('Previous Best',old,'best'),('New Best',root,'best'),('Final',root,'final')]:
        with np.load(folder/'numpy'/f'{file_role}.npz',allow_pickle=False) as z:
            eta=z['eta_yz'].copy(); iteration=int(z['iteration'])
        assert eta.shape==(100,100,30) and eta.dtype==np.float32 and np.isfinite(eta).all()
        displayed_beta=50. if role=='Previous Best' else beta
        soft=np.asarray(case.observation(eta,mask,beta=displayed_beta))
        hard=np.asarray(case.observation(eta,mask,hard=True))
        scored=np.asarray(case.observation(eta,mask,beta=beta))
        raw=float(visual.evaluate(scored[None],need_grad=False)['wd_raw'])
        q=np.sum(eta*eta,axis=-1)
        metrics,_=boundary_metrics(hard,mask)
        if role=='Previous Best':
            mr,kr=old_metrics['m_ratio'],old_metrics['kappa_ratio']
            logged_raw=old_metrics['raw_wd']
        else:
            row=next(r for r in history if int(r['model_update'])==iteration)
            mr,kr=float(row['m_ratio']),float(row['kappa_ratio'])
            logged_raw=float(row['raw_wd'])
            np.testing.assert_allclose(raw,logged_raw,rtol=1e-6,atol=1e-7)
        states.append(dict(role=role,iteration=iteration,m_ratio=mr,kappa_ratio=kr,
            displayed_beta=displayed_beta,original_objective_raw_wd=logged_raw,
            raw_wd_at_selected_beta=raw,q_median=float(np.median(q)),q_below_0p1=float(np.mean(q<.1)),**metrics))
        arrays.update({f'{role}_soft':soft,f'{role}_hard':hard,f'{role}_q':q})
    for kind in ('soft','hard'):
        fig,axes=plt.subplots(1,4,figsize=(13.6,4),layout='constrained')
        images=[target]+[arrays[f'{r}_{kind}'] for r in ('Initial','Previous Best','New Best')]
        labels=['Experiment',f'Initial, β = {int(beta)}','Previous Best, β = 50',f'New Best, β = {int(beta)}'] if kind=='soft' else ['Experiment','Initial','Previous Best','New Best']
        for ax,img,label in zip(axes,images,labels):panel(ax,img,label)
        style(axes);fig.savefig(out/f'comparison_{kind}.png',dpi=600);plt.close(fig)
    it=[int(r['model_update']) for r in history]
    fig,axes=plt.subplots(2,2,figsize=(9,7),layout='constrained')
    for ax,key,label in zip(axes.flat,('raw_wd','best_so_far_wd','m_ratio','kappa_ratio'),
        ('Raw WD','Best-so-far WD',r'$m_g/m_0$',r'$\kappa_g/\kappa_0$')):
        ax.plot(it,[float(r[key]) for r in history],'o-',color='#245D8B');ax.set(xlabel='Accepted iteration',ylabel=label)
    style(axes);fig.savefig(out/'history.png',dpi=600);plt.close(fig)
    norms=np.array([float(r['renderer_gradient_l2']) for r in history])
    fig,ax=plt.subplots(figsize=(6,4),layout='constrained')
    ax.plot(it,norms,'o-',color='#245D8B')
    if np.all(norms>0):ax.set_yscale('log')
    else:ax.set_yscale('symlog',linthresh=1e-20)
    ax.set(xlabel='Accepted iteration',ylabel=r'$\|\mathrm{d}WD/\mathrm{d}\eta_{YZ}\|_2$')
    style([ax]);fig.savefig(out/'renderer_gradient.png',dpi=600);plt.close(fig)
    np.savez_compressed(out/'images.npz',**arrays)
    case.write_json(out/'metrics.json',dict(completed=True,beta=beta,denominator=dref,states=states,
        summary=summary,renderer_gradient_min=float(norms.min()),renderer_gradient_max=float(norms.max())))


if __name__=='__main__':main()
