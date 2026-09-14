"""Offline beta20 A/B comparison from accepted YZ states; never invokes PF."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from src.pf.calibration import in718_wd as case
from src.pf.tasks.plot_in718_wd_tao import panel, style
from src.pf.tasks.analyze_in718_nucleation_baseline import boundary_metrics
from src.pf.vgg_design.local_wd_density_loss import LocalWassersteinDensity


def direct_boundary(eta):
    labels = np.argmax(eta, axis=-1)
    nz, ny = labels.shape
    edges = np.zeros((2*nz+1, 2*ny+1), bool)
    z, y = np.nonzero(labels[:, 1:] != labels[:, :-1])
    for dz in (0, 1, 2):
        edges[2*z+dz, 2*y+2] = True
    z, y = np.nonzero(labels[1:, :] != labels[:-1, :])
    for dy in (0, 1, 2):
        edges[2*z+2, 2*y+dy] = True
    a,b,c,d = case.BBOX
    return edges[::-1][a:b,c:d]


def history(root):
    with (root/'models.csv').open() as f:
        return list(csv.DictReader(f))


def trajectories(root, rows):
    out = root/'preview'
    out.mkdir(exist_ok=True)
    keys = [('raw_wd','Raw WD20'),('best_so_far_wd','Best-so-far WD20'),
        ('m_ratio',r'$m_g/m_0$'),('kappa_ratio',r'$\kappa_g/\kappa_0$'),
        ('accepted_line_search_step','Accepted step'),
        ('renderer_gradient_l2',r'$\|\mathrm{d}WD/\mathrm{d}\eta\|_2$')]
    fig, axes = plt.subplots(3,2,figsize=(9,10),layout='constrained')
    for ax,(key,label) in zip(axes.flat,keys):
        valid = [r for r in rows if r.get(key) not in ('',None)]
        values = [float(r[key]) for r in valid]
        ax.plot([int(r['model_update']) for r in valid],values,'o-',color='#245D8B')
        ax.set(xlabel='Accepted iteration',ylabel=label)
        if key in ('renderer_gradient_l2','accepted_line_search_step') and values and min(values)>0:
            ax.set_yscale('log')
    style(axes);fig.savefig(out/'history.png',dpi=600);plt.close(fig)
    if 'x' in rows[0]:
        fig,axes=plt.subplots(1,3,figsize=(12,3.5),layout='constrained')
        for ax,key,label in zip(axes,('x','y','ratio'),('$x$','$y$',r'$(\kappa/m)/(\kappa_0/m_0)$')):
            ax.plot([int(r['model_update']) for r in rows],[float(r[key]) for r in rows],'o-',color='#245D8B')
            ax.set(xlabel='Accepted iteration',ylabel=label)
        style(axes);fig.savefig(out/'xy_history.png',dpi=600);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('direct-run','xy-run','beta10-run','previous-best-run'):
        p.add_argument('--'+arg,type=Path,required=True)
    args=p.parse_args()
    roots=[args.direct_run,args.xy_run]
    configs=[json.loads((r/'config.json').read_text()) for r in roots]
    for cfg in configs:
        assert cfg['beta']==20
    assert configs[0]['WD0']==configs[1]['WD0']
    assert configs[0]['frozen_config']==configs[1]['frozen_config']
    dref=configs[0]['WD0']
    fixed,_=case.load_frozen(configs[0]['frozen_config']['fixed_inputs'])
    mask,target=fixed['mask'],fixed['target_boundary']
    visual=LocalWassersteinDensity(target[None],scales=dict(wd0=dref,density0=1.),density_enabled=False,vertical_flip=False)
    out=args.direct_run/'preview/comparison'
    out.mkdir(parents=True,exist_ok=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.grid':False,
        'figure.facecolor':'white','savefig.facecolor':'white','mathtext.fontset':'custom',
        'mathtext.rm':'DejaVu Sans','mathtext.it':'DejaVu Sans:italic','mathtext.bf':'DejaVu Sans:bold'})
    states=[]; arrays=dict(mask=mask,target=target); table=[]
    specifications=[('Initial',roots[0],'initial'),('Direct Best',roots[0],'best'),
        ('XY Best',roots[1],'best'),('Direct Final',roots[0],'final'),('XY Final',roots[1],'final'),
        ('Beta50 Previous Best',args.previous_best_run,'best'),('Beta10 Direct Best',args.beta10_run,'best')]
    for label,root,role in specifications:
        with np.load(root/'numpy'/f'{role}.npz',allow_pickle=False) as z:
            eta=z['eta_yz'].copy(); iteration=int(z['iteration'])
        assert eta.shape==(100,100,30) and eta.dtype==np.float32 and np.isfinite(eta).all()
        row=next(r for r in history(root) if int(r['model_update'])==iteration)
        soft=np.asarray(case.observation(eta,mask,beta=20.))
        hard=np.asarray(case.observation(eta,mask,hard=True))
        raw=float(visual.evaluate(soft[None],need_grad=False)['wd_raw'])
        if root in roots:
            np.testing.assert_allclose(raw,float(row['raw_wd']),rtol=1e-6,atol=1e-7)
        q=np.sum(eta*eta,axis=-1)
        metrics,_=boundary_metrics(hard,mask)
        states.append(dict(role=label,iteration=iteration,raw_wd20=raw,
            original_raw_wd=float(row['raw_wd']),m_ratio=float(row['m_ratio']),
            kappa_ratio=float(row['kappa_ratio']),q_median=float(np.median(q)),
            q_below_0p1=float(np.mean(q<.1)),fired=int(row['fired']),blocked=int(row['blocked']),**metrics))
        arrays.update({f'{label}_soft':soft,f'{label}_hard':hard,
            f'{label}_direct':direct_boundary(eta),f'{label}_q':q[::-1]})
    for kind in ('direct','soft'):
        fig,axes=plt.subplots(1,4,figsize=(13.6,4),layout='constrained')
        names=['Initial','Direct Best','XY Best']
        for ax,img,label in zip(axes,[target]+[arrays[f'{r}_{kind}'] for r in names],['Experiment']+names):
            panel(ax,img,label)
        style(axes);fig.savefig(out/f'comparison_{kind}.png',dpi=600);plt.close(fig)
    for name,root in zip(('Direct','XY'),roots):
        rows=history(root); trajectories(root,rows)
        summary=json.loads((root/'summary.json').read_text())
        best=min(rows,key=lambda r:float(r['raw_wd']));final=rows[-1]
        table.append(dict(method=name,termination=summary['native']['reason_name'],stop_reason=summary['stop_reason'],
            accepted_updates=len(rows)-1,best_iteration=int(best['model_update']),
            best_raw_wd20=float(best['raw_wd']),final_raw_wd20=float(final['raw_wd']),
            best_m_ratio=float(best['m_ratio']),best_kappa_ratio=float(best['kappa_ratio']),
            best_ratio=float(best['kappa_ratio'])/float(best['m_ratio']),
            final_m_ratio=float(final['m_ratio']),final_kappa_ratio=float(final['kappa_ratio']),
            renderer_gradient_min=min(float(r['renderer_gradient_l2']) for r in rows),
            F_only=summary['total_F_only'],F_plus_G=summary['total_F_plus_G'],
            total_pf_forwards=summary['total_pf_forwards'],total_pf_gradients=summary['total_F_plus_G'],
            total_wall_seconds=summary['total_wall_seconds'],tao_wall_seconds=summary['wall_seconds']))
    experiment,_=boundary_metrics(target,mask)
    np.savez_compressed(out/'images.npz',**arrays)
    case.write_json(out/'metrics.json',dict(completed=True,beta=20,denominator=dref,
        physical_domains_identical=False,table=table,states=states,experiment=experiment))
    with (out/'comparison.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)


if __name__=='__main__':
    main()
