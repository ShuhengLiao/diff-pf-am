"""CPU image derivatives and STOP-A figures from one retained IN718 YZ state."""
import argparse
import json
from pathlib import Path
import shutil

import jax
import jax.numpy as jnp
import numpy as np
import torch

from src.pf.calibration import in718_wd as case
from src.pf.vgg_design.local_wd_density_loss import LocalWassersteinDensity


def plot_previews(output, data, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from figures.icces_figs.plot_style import apply_relative_frame_style

    installed = {font.name for font in font_manager.fontManager.ttflist}
    font = next(name for name in ('Arial','Helvetica','DejaVu Sans') if name in installed)
    plt.rcParams.update({'font.family':font,'font.size':12,'axes.labelsize':13,
        'mathtext.fontset':'custom','mathtext.rm':font,'mathtext.it':font+':italic',
        'mathtext.bf':font+':bold','mathtext.fallback':'stix','axes.grid':False,
        'axes.edgecolor':'#202020','text.color':'#202020','figure.facecolor':'white',
        'savefig.facecolor':'white','pdf.fonttype':42,'svg.fonttype':'none'})
    output.mkdir(parents=True,exist_ok=True)

    def panel(ax, values, label, *, full=False, cmap='gray_r', vmin=0, vmax=1):
        extent = (0,200,200,0) if full else (22,178,150,0)
        artist = ax.imshow(values, origin='upper', extent=extent, interpolation='nearest',
                           cmap=cmap, vmin=vmin, vmax=vmax)
        ax.text(.01,1.035,label,transform=ax.transAxes,ha='left',va='bottom',fontsize=12)
        ax.set_xlabel('y (µm)');ax.set_ylabel('Depth (µm)')
        ax.tick_params(direction='in',top=False,right=False)
        return artist

    fig, axes = plt.subplots(2,3,figsize=(10.5,7.3),constrained_layout=True)
    panels = [(data['target_boundary'],'a  Experiment'), (data['mask'],'b  Fixed mask'),
        (data['hard_boundary'],'c  Reference hard boundary')]
    panels += [(data[f'boundary_beta{beta}'],f'{letter}  β = {beta}')
               for letter,beta in zip('def',(20,50,100))]
    for ax,(values,label) in zip(axes.flat,panels):panel(ax,values,label)
    apply_relative_frame_style(axes.flat)
    fig.savefig(output/'boundary_preview.png',dpi=600);plt.close(fig)

    fig, axes = plt.subplots(1,2,figsize=(7.2,3.8),constrained_layout=True)
    panel(axes[0],data['target_boundary'],'a  Experiment')
    panel(axes[1],data['boundary_beta50'],'b  Reference, β = 50')
    apply_relative_frame_style(axes)
    fig.savefig(output/'wd_inputs_beta50.png',dpi=600);plt.close(fig)

    fig, axes = plt.subplots(2,3,figsize=(10.5,7.7),constrained_layout=True)
    for row,key in enumerate(('gradient_boundary_beta','gradient_eta_beta')):
        maps=[]
        for beta in (20,50,100):
            values=data[f'{key}{beta}']
            maps.append(np.abs(values) if row==0 else np.linalg.norm(values,axis=-1)[::-1])
        maximum=max(float(a.max()) for a in maps)
        floor=max(maximum*1e-8,1e-30)
        for col,(beta,values) in enumerate(zip((20,50,100),maps)):
            artist=panel(axes[row,col],np.log10(np.maximum(values,floor)),
                f'{chr(97+3*row+col)}  β = {beta}',full=row==1,cmap='magma',
                vmin=np.log10(floor),vmax=np.log10(maximum) if maximum>floor else np.log10(floor)+1)
        label='log₁₀ |∂WD/∂B|' if row==0 else 'log₁₀ ‖∂WD/∂η‖'
        fig.colorbar(artist,ax=list(axes[row]),shrink=.82,label=label)
    apply_relative_frame_style(axes.flat)
    fig.savefig(output/'image_gradients.png',dpi=600);plt.close(fig)
    shutil.copyfile('data/ambench/grain/grain.jpg',output/'experiment_source.jpg')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    config=json.loads(args.config.read_text())
    fixed,_=case.load_frozen(config['fixed_inputs'])
    with np.load(args.reference,allow_pickle=False) as z:
        if int(z['schema_version'])!=1 or str(z['role'])!='reference':
            raise ValueError('Unexpected reference archive')
        eta=z['eta_yz'].copy();temperature=z['temperature_yz'].copy()
    if eta.shape!=(100,100,30) or eta.dtype!=np.float32 or not np.isfinite(eta).all():
        raise ValueError('Invalid retained YZ state')
    out=args.output_dir
    out.mkdir(parents=True,exist_ok=False)
    target=fixed['target_boundary']
    mask=fixed['mask']
    visual=LocalWassersteinDensity(target[None],density_enabled=False,vertical_flip=False)
    data=dict(schema_version=np.int32(1),eta_yz=eta,temperature_yz=temperature,
        target_boundary=target,mask=mask,experiment_full=fixed['experiment_full'],
        experiment_melt=fixed['experiment_melt'],bbox=np.asarray(case.BBOX,np.int32),
        hard_boundary=np.asarray(case.observation(eta,mask,hard=True)))
    rows=[]
    for beta in (20,50,100):
        image,pullback=jax.vjp(lambda e:case.observation(e,mask,beta=beta),jnp.asarray(eta))
        image=np.asarray(image)
        leaf=torch.tensor(image[None],dtype=torch.float32,requires_grad=True)
        raw=visual.raw_terms(leaf)[0]
        gradient=torch.autograd.grad(raw,leaf)[0].detach().numpy()[0]
        eta_gradient=np.asarray(pullback(jnp.asarray(gradient))[0])
        denominator=float(raw.detach())
        if not np.isfinite(denominator) or denominator<=0 or not np.isfinite(eta_gradient).all():
            raise RuntimeError('Unusable reference WD or image gradient')
        row=dict(beta=beta,raw_wd=denominator,reference_denominator=denominator,
            normalized_reference_loss=1.,shape=list(image.shape),dtype=str(image.dtype),
            minimum=float(image.min()),maximum=float(image.max()),
            hard_boundary_mae=float(np.mean(np.abs(image-data['hard_boundary']))),
            soft_boundary_sum=float(image.sum()),hard_boundary_sum=float(data['hard_boundary'].sum()),
            gradient_boundary_l2=float(np.linalg.norm(gradient.astype(np.float64))),
            gradient_eta_l2=float(np.linalg.norm(eta_gradient.astype(np.float64))),
            gradient_eta_nonzero_fraction=float(np.mean(eta_gradient!=0)),
            gradient_eta_max_absolute=float(np.abs(eta_gradient).max()))
        print(json.dumps(row),flush=True);rows.append(row)
        data.update({f'boundary_beta{beta}':image,f'gradient_boundary_beta{beta}':gradient,
                     f'gradient_eta_beta{beta}':eta_gradient,f'denominator_beta{beta}':np.float32(denominator)})
    np.savez_compressed(out/'wd_inputs_and_gradients.npz',**data)
    case.write_json(out/'config.json',dict(source_config=str(args.config.resolve()),
        reference=str(args.reference.resolve()),runtime=case.runtime_metadata(),
        beta_candidate=50,beta_selection_confirmed=False,rows=rows,
        target=dict(shape=list(target.shape),dtype=str(target.dtype),minimum=float(target.min()),
                    maximum=float(target.max()),pixel_spacing_um=1.),
        completed=True,full_pf_F=0,full_pf_G=0))
    plot_previews(out/'figures',data,rows)
    print(json.dumps(dict(stage='STOP_A_preview_ready',output=str(out))),flush=True)


if __name__=='__main__':
    main()
