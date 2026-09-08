"""Offline three-figure design summary; consumes collect_0907_plot_data archives.

Template: Recover c3a82e9 analyze_old_local_wd_continuation_2um and its
render_full_ipf_triptych.py. Style/save follow analyze_bspline_dists_region_vgg_2um.
Sandwich canvas/affine composition follow collect_sandwich_donors_2um and
refine_sandwich_target_2um (76017e5). Only display colors change, never loss data.
"""
import argparse
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('JAX_PLATFORMS','cpu')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.pf.calibration.boundary import render_boundary_edges, EDGE_CENTERED_RENDERER
from figures.icces_figs.plot_style import apply_relative_frame_style
from collect_0907_plot_data import read

EXTENT=(8.,506.,0.,100.)
FIGURES=('ipf_triptych_init_best_target.png','loss_curve.png','power_trajectories.png')


def outline(ids):
    # Same all-domain eligibility and edge-centered renderer as the reference.
    import jax.numpy as jnp
    return np.asarray(render_boundary_edges(jnp.asarray(ids[:,1:] != ids[:,:-1],jnp.float32),
        jnp.asarray(ids[1:,:] != ids[:-1,:],jnp.float32),renderer=EDGE_CENTERED_RENDERER))


def canvas(dominant,colors,melted=None):
    """Existing categorical donor canvas, with optional historical mask for parity."""
    rgb=colors[dominant].copy()
    if melted is not None:
        rgb[~melted]=1
    zi=np.clip((np.arange(101)-1)//2,0,49)
    xi=np.clip((np.arange(521)-1)//2,0,259)
    return (rgb[zi[:,None],xi[None,:]]*(1-outline(dominant)[...,None]))[:,8:507].astype(np.float32)


def sandwich_target(target_path,donors):
    """Replay saved affine display operations; verify against locked masked RGB first."""
    from scipy.ndimage import map_coordinates
    t=read(target_path)
    cuts=t['segment_boundaries_px']; feather=int(t['feather_width_px']); half=feather//2
    def compose(masked):
        strips=[]
        for name,window,lo,hi in zip(t['donor_names'],t['source_windows_xz_px'],cuts[:-1],cuts[1:]):
            d=read(donors[str(name)])
            image=canvas(d['dominant'],d['colors'],d['melted'] if masked else None)
            x0,x1,z0,z1=window
            sx=(hi-lo)/(x1-x0); sz=100/(z1-z0)
            xs=x0+(np.arange(lo-half,hi+half,dtype=np.float64)-lo)/sx
            zs=z0+np.arange(101,dtype=np.float64)/sz
            coords=np.array(np.meshgrid(zs,xs,indexing='ij'))
            strips.append(np.stack([map_coordinates(image[...,c],coords,order=0,mode='nearest',prefilter=False)
                                    for c in range(3)],axis=-1))
        hard=np.concatenate([a[:,half:half+hi-lo] for a,lo,hi in zip(strips,cuts[:-1],cuts[1:])],axis=1)
        for i,seam in enumerate(cuts[1:-1]):
            weight=np.linspace(0,1,feather,dtype=np.float32)[None,:,None]
            hard[:,seam-half:seam+half]=(1-weight)*strips[i][:,-feather:]+weight*strips[i+1][:,:feather]
        return hard
    np.testing.assert_array_equal(compose(True),t['morphology_rgb_feathered'])
    return compose(False)


def style():
    import matplotlib as mpl
    mpl.use('Agg')
    from matplotlib import font_manager
    font=font_manager.FontProperties(fname=font_manager.findfont('Arial',fallback_to_default=True)).get_name()
    mpl.rcParams.update({'font.family':font,'font.size':9,'mathtext.fontset':'custom',
        'mathtext.rm':font,'mathtext.it':font+':italic','mathtext.bf':font+':bold',
        'mathtext.fallback':'stix','axes.grid':False,'axes.facecolor':'white',
        'pdf.fonttype':42,'svg.fonttype':'none'})


def save(fig,axes,path):
    import matplotlib.pyplot as plt
    fig.tight_layout()
    apply_relative_frame_style(np.ravel(axes))
    fig.savefig(path,dpi=600,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def plot_job(spec,root):
    import matplotlib.pyplot as plt
    a=read(root/spec['archive'])
    u=a['updates']; total=a['total_loss']; best=int(total.argmin()); final=int(u[-1])
    np.testing.assert_array_equal(u,np.arange(final+1))
    if int(a['best']) != best or a['power_W'].shape != (len(u),134):
        raise ValueError('Best or saved thermal schedule mismatch')
    if not np.isfinite(a['power_W']).all():
        raise ValueError('Nonfinite saved power')
    dest=root/spec['slug']; dest.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,3,figsize=(13.5,2.0))
    for ax,role,label in zip(axes,['init','best','target'],['Init','Best','Target']):
        if role=='target' and 'sandwich_target' in spec:
            target_path=Path(spec['sandwich_target'])
            if not target_path.is_absolute():target_path=root/target_path
            rgb=sandwich_target(target_path,{k:root/v for k,v in spec['donors'].items()})
            ax.imshow(rgb,origin='lower',extent=EXTENT,interpolation='nearest',aspect='equal')
        else:
            ids=a[f'{role}_dominant']; rgb=a[f'{role}_colors'][ids]
            extent=(0,520,0,100) if ids.shape==(50,260) else EXTENT
            if ids.shape not in [(50,260),(50,249)]:
                raise ValueError('Unexpected morphology projection shape')
            ax.imshow(rgb,origin='lower',extent=extent,interpolation='nearest',aspect='equal')
            alpha=outline(ids); rgba=np.zeros((*alpha.shape,4),np.float32);rgba[...,3]=alpha
            ax.imshow(rgba,origin='lower',extent=extent,interpolation='nearest',aspect='equal')
        ax.set(xlim=EXTENT[:2],ylim=EXTENT[2:],xlabel=r'$x$ (µm)',ylabel=r'$z$ (µm)',
               xticks=(8,257,506),yticks=(0,50,100))
        ax.set_title(label,fontsize=11,pad=7)
    save(fig,axes,dest/FIGURES[0])
    title=spec['label']+f' | u0–u{final}'
    if not bool(a['complete']):title+=' (in progress)'
    fig,ax=plt.subplots(figsize=(6.5,3.8))
    for key,label,color,lw,ls in [('total_loss','Total','#202124',1.8,'-'),
        ('wd_normalized','WD / WD0','#2166AC',1.3,'-'),
        ('density_normalized','Density / density0','#D55E00',1.3,'-'),
        ('boundary_mse','Boundary MSE','#009E73',1.1,'--')]:
        if key in a:ax.plot(u,a[key],label=label,color=color,lw=lw,ls=ls)
    ax.axvline(best,color='0.45',lw=.8,ls=':')
    ax.scatter([best],[total[best]],s=32,color='#202124',marker='*',zorder=5,label=f'Best u{best}')
    ax.set(xlabel='Update',ylabel='Loss',xlim=(0,max(1,final)),ylim=(0,None),title=title)
    ax.set_title(title,pad=43)
    ax.legend(frameon=False,ncol=3,fontsize=8,loc='lower left',bbox_to_anchor=(0,1.01))
    save(fig,[ax],dest/FIGURES[1])
    chosen=sorted(set([i for i in [0,1,10,20,30,40,50] if i<=final]+[best,final]))
    fig,ax=plt.subplots(figsize=(6.5,3.8))
    colors=plt.get_cmap('viridis')(np.linspace(.05,.9,len(chosen)))
    for i,color in zip(chosen,colors):
        if i==best:continue
        ax.plot(np.arange(134),a['power_W'][i],label=f'u{i}',color=color,lw=1.4)
    ax.plot(np.arange(134),a['power_W'][best],label=f'Best (u{best})',color='#202124',ls='--',lw=2,zorder=5)
    ax.set(xlabel='Active step',ylabel='Power (W)',xlim=(0,133),ylim=(0,820),title=title)
    ax.set_title(title,pad=43)
    ax.legend(frameon=False,ncol=4,fontsize=8,loc='lower left',bbox_to_anchor=(0,1.01))
    save(fig,[ax],dest/FIGURES[2])
    return dict(spec,best=best,final=final,best_total=float(total[best]),final_total=float(total[-1]),
                complete=bool(a['complete']),selected_power_updates=chosen,source_run=str(a['source_run']))


def main(args):
    style(); specs=json.loads(args.manifest.read_text());rows=[]
    for s in specs:
        if args.job and s['slug']!=args.job:continue
        result=plot_job(s,args.output);rows.append(result);print(json.dumps(result),flush=True)
    # Keep pilot and batch index coherent by recording only the rendered selection.
    text=['# 0907 Design results aggregate','',
          'Display: full IPF, black argmax outlines, common center-XZ x=8–506 µm / z=0–100 µm; 600 dpi PNG.',
          'Best = minimum saved total. Power = saved 134 active thermal-solver samples. No PF reruns.',
          'Landscape entry summarizes its original 300/300 design trajectory, not the 2D grid evaluation order.','',
          '| Job | Best | Final / latest | Best total | Final / latest total | Complete | Figures |',
          '|---|---:|---:|---:|---:|---|---|']
    for r in rows:
        links=' · '.join(f'[{label}]({r["slug"]}/{name})' for label,name in zip(['IPF','Loss','Power'],FIGURES))
        text.append(f'| {r["label"]} | u{r["best"]} | u{r["final"]} | {r["best_total"]:.8g} | {r["final_total"]:.8g} | {r["complete"]} | {links} |')
    for r in rows:
        text+=['',f'**{r["label"]}**',f'- Result directory: `{r.get("local_result",r["source_run"])}`',
               f'- Original archive: `{r["source_run"]}`',f'- Plot data: `{r["archive"]}`']
        if r.get('note'):text.append('- '+r['note'])
    (args.output/'index.md').write_text('\n'.join(text)+'\n')
    (args.output/'debug/rendered_index.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--job')
    main(p.parse_args())
