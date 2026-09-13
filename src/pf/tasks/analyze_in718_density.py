"""Compare one retained higher-density forward; no PF or image backward."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.pf.calibration import in718_wd as case
from src.pf.gaussian_nucleation.compact_sphere.stencil import build_compact_sphere_stencil
from src.pf.tasks.analyze_in718_nucleation_baseline import boundary_metrics, plot_comparison
from src.pf.tasks.plot_in718_direct_argmax import panel
from src.pf.vgg_design.local_wd_density_loss import LocalWassersteinDensity
from figures.icces_figs.plot_style import apply_relative_frame_style


def read(root):
    cfg=json.loads((root/'config.json').read_text())
    fixed,bank=case.load_frozen(cfg['fixed_inputs'])
    with np.load(root/'reference_yz.npz',allow_pickle=False) as z:
        eta=z['eta_yz']; fired=z['fired']; resolved=z['resolved']; blocked=z['blocked']; eligible=z['eligible']
    assert eta.shape==(100,100,30) and eta.dtype==np.float32 and np.isfinite(eta).all()
    full=np.asarray(case.boundary.hard_boundary_from_eta(eta,
        boundary_renderer=case.boundary.EDGE_CENTERED_RENDERER))[::-1]>0
    a,b,c,d=case.BBOX
    direct=full[a:b,c:d]
    hard=np.asarray(case.observation(eta,fixed['mask'],hard=True))
    metrics,_=boundary_metrics(hard,fixed['mask'])
    sphere=case.SPHERE._replace(**cfg['nucleation']['sphere'])
    stencil=build_compact_sphere_stencil(case.model_config(),bank,sphere)
    n=int(bank.accepted_count)
    support_x=np.asarray(stencil.target_cell_indices[:n])%100
    touching=fired[:n]&np.any((support_x==50)&np.asarray(stencil.target_valid[:n]),axis=1)
    z,y,x=np.unravel_index(np.asarray(bank.site_linear_indices)[touching],(100,)*3)
    q=np.sum(eta*eta,axis=-1)[::-1]
    fullmask=np.zeros((201,201),bool);fullmask[a:b,c:d]=fixed['mask']
    def describe(v):
        return dict(min=float(v.min()),median=float(np.median(v)),max=float(v.max()),below_0p1_fraction=float(np.mean(v<.1)))
    visual=LocalWassersteinDensity(fixed['target_boundary'][None],density_enabled=False,vertical_flip=False)
    image=np.asarray(case.observation(eta,fixed['mask'],beta=50))
    with torch.no_grad():
        wd=float(visual.raw_terms(torch.tensor(image[None],dtype=torch.float32))[0])
    metrics.update(proposal_count=int(bank.proposal_count),total_candidates=n,
        effective_density_m3=float(bank.effective_density_m3),eligible=int(eligible.sum()),resolved=int(resolved.sum()),
        fired=int(fired.sum()),blocked=int(blocked.sum()),center_yz_fired_supports=int(touching.sum()),
        finite=bool(np.isfinite(eta).all()),q_full_yz=describe(q),q_fixed_mask=describe(q[fullmask[1:200:2,1:200:2]]),
        raw_wd_beta50=wd,forward_seconds=cfg['reference_run']['forward_seconds'],
        health={k:cfg['reference_run'][k] for k in ('overflow_count','invalid_time_count','ordering_error_count','eta_min','eta_max')})
    history_path=root/'site_history.npz'
    if history_path.exists():
        with np.load(history_path,allow_pickle=False) as history:
            amplitude=history['amplitude']; history_fired=history['fired']
        fired_ids=np.flatnonzero(fired[:n])
        first=np.argmax(history_fired[:,fired_ids],axis=0)
        samples=amplitude[np.minimum(first[:,None]+np.array([0,10,100]),amplitude.shape[0]-1),fired_ids[:,None]]
        assert np.isfinite(samples).all()
        metrics['seed_center_amplitude']={
            'observation':'end of insertion macrostep, then +10/+100 steps (dt=0.2 us)',
            'quantile_order':['min','median','max'],
            'samples':np.quantile(samples,[0,.5,1],axis=0).T.tolist(),
            'final':np.quantile(amplitude[-1,fired_ids],[0,.5,1]).tolist()}
    return metrics,dict(direct=direct,hard=hard,q=q,points=np.column_stack((2*y+1,199-2*z)),target=fixed['target_boundary'],soft50=image)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--old-reference',type=Path,required=True)
    p.add_argument('--candidate',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--reference-label',default='Current reference, N₀ = 7e13')
    p.add_argument('--candidate-label',default='Higher density, N₀ = 2e14')
    p.add_argument('--filename-prefix',default='density')
    args=p.parse_args()
    old,a=read(args.old_reference);new,b=read(args.candidate)
    out=args.output_dir;out.mkdir(parents=True,exist_ok=False)
    figdir=out/'figures';figdir.mkdir()
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.grid':False,'figure.facecolor':'white'})
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for ax,values,label in zip(axes,(b['target'],a['direct'],b['direct']),
            ('a  Experiment','b  '+args.reference_label,'c  '+args.candidate_label)):
        panel(ax,values,label)
    axes[2].scatter(b['points'][:,0],b['points'][:,1],s=15,c='#0072B2',edgecolors='white',linewidths=.4,zorder=5)
    apply_relative_frame_style(axes)
    fig.savefig(figdir/f'{args.filename_prefix}_direct_argmax_compare.png',dpi=600);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(8.5,4),layout='constrained')
    for ax,data,label in zip(axes,(a,b),('a  '+args.reference_label,'b  '+args.candidate_label)):
        im=panel(ax,data['q'],label,q=True)
    fig.colorbar(im,ax=list(axes),shrink=.8,label='q = sum(eta²)')
    apply_relative_frame_style(axes)
    fig.savefig(figdir/f'{args.filename_prefix}_q_compare.png',dpi=600);plt.close(fig)
    plot_comparison(figdir,dict(experiment=b['target'],old_hard_boundary=a['hard'],candidate_hard_boundary=b['hard']),4.,9.5,2.,
        labels=('a  Experiment','b  '+args.reference_label,'c  '+args.candidate_label))
    plot_comparison(figdir,dict(experiment=b['target'],old_hard_boundary=a['soft50'],candidate_hard_boundary=b['soft50']),4.,9.5,2.,
        labels=('a  Experiment','b  '+args.reference_label,'c  '+args.candidate_label),
        filename='soft_boundary_beta50_compare.png')
    summary=dict(reference=old,candidate=new,old_reference=str(args.old_reference.resolve()),candidate_path=str(args.candidate.resolve()),
        marker_definition='Fired nuclei whose actual compact support intersects center YZ; center projected onto YZ',
        full_pf_F=0,full_pf_G=0,image_gradients_computed=False)
    case.write_json(out/'config.json',summary)
    np.savez_compressed(out/f'{args.filename_prefix}_comparison.npz',old_direct=a['direct'],new_direct=b['direct'],old_q=a['q'],new_q=b['q'],
        old_hard=a['hard'],new_hard=b['hard'],old_soft_beta50=a['soft50'],new_soft_beta50=b['soft50'],new_fired_points_y_depth_um=b['points'])
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    main()
