"""Local, gradient-free views of archived IN718 YZ arrays."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from figures.icces_figs.plot_style import apply_relative_frame_style

BBOX = (0, 151, 22, 179)


def load(root):
    with np.load(root/'preview/wd_inputs_and_gradients.npz', allow_pickle=False) as z:
        data = {k: z[k].copy() for k in ('eta_yz', 'hard_boundary', 'target_boundary', 'mask')}
    eta = data['eta_yz']
    # Decide labels over the entire native plane before any crop or display flip.
    labels = np.argmax(eta, axis=-1)
    nz, ny = labels.shape
    edges = np.zeros((2*nz+1, 2*ny+1), bool)
    # Exact cell-face line segments; no softmax, phase gate, or smoothing.
    z, y = np.nonzero(labels[:, 1:] != labels[:, :-1])
    for dz in (0, 1, 2):
        edges[2*z+dz, 2*y+2] = True
    z, y = np.nonzero(labels[1:, :] != labels[:-1, :])
    for dy in (0, 1, 2):
        edges[2*z+2, 2*y+dy] = True
    data.update(labels=labels[::-1], direct_full=edges[::-1], q=np.sum(eta*eta, axis=-1)[::-1])
    a,b,c,d = BBOX
    data['direct_crop'] = data['direct_full'][a:b,c:d]
    return data


def free_regions(boundary):
    return int(ndimage.label(~np.asarray(boundary, bool), ndimage.generate_binary_structure(2,1))[1])


def panel(ax, values, title, *, q=False, full=False):
    extent = (0,200,200,0) if q else ((-.5,200.5,200.5,-.5) if full else (21.5,178.5,150.5,-.5))
    im = ax.imshow(values, origin='upper', extent=extent, interpolation='nearest',
                   cmap='viridis' if q else 'gray_r', vmin=0, vmax=1)
    ax.set_title(title, fontsize=12, pad=10)
    ax.set(xlabel='y (µm)', ylabel='Depth (µm)',
           xlim=(0,200) if full else (22,178), ylim=(200,0) if full else (150,0))
    ax.tick_params(direction='in', top=False, right=False)
    return im


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--latest', type=Path, required=True)
    p.add_argument('--previous', type=Path, required=True)
    args = p.parse_args()
    new, old = load(args.latest), load(args.previous)
    figures = args.latest/'preview/figures'
    paths = [figures/name for name in ('direct_argmax_compare.png','alpha_argmax_q_compare.png','full_yz_direct_argmax_compare.png')]
    if any(path.exists() for path in paths):
        raise FileExistsError('Requested figure already exists')
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':11, 'axes.grid':False,
                         'figure.facecolor':'white', 'savefig.facecolor':'white'})
    fig, axes = plt.subplots(2,2,figsize=(9,8),layout='constrained')
    panel(axes[0,0],new['target_boundary'],'Experiment')
    panel(axes[0,1],new['hard_boundary'],'Reference hard boundary')
    panel(axes[1,0],new['direct_crop'],'Direct argmax (no solid/liquid split)')
    im=panel(axes[1,1],new['q'],'q = sum(eta²)',q=True)
    fig.colorbar(im,ax=axes[1,1],shrink=.8)
    apply_relative_frame_style(axes.flat)
    fig.savefig(paths[0],dpi=600);plt.close(fig)
    fig, axes = plt.subplots(2,2,figsize=(9,8),layout='constrained')
    for col,(data,alpha) in enumerate(((old,1.),(new,.4))):
        panel(axes[0,col],data['direct_crop'],f'alpha = {alpha:.1f}')
        im=panel(axes[1,col],data['q'],f'alpha = {alpha:.1f}',q=True)
    fig.colorbar(im,ax=list(axes[1]),shrink=.8,label='q = sum(eta²)')
    apply_relative_frame_style(axes.flat)
    fig.savefig(paths[1],dpi=600);plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(9,4.5),layout='constrained')
    for ax,data,alpha in zip(axes,(old,new),(1.,.4)):
        panel(ax,data['direct_full'],f'alpha = {alpha:.1f}',full=True)
    apply_relative_frame_style(axes)
    fig.savefig(paths[2],dpi=600);plt.close(fig)
    stats={}
    for name,data in [('alpha1',old),('alpha04',new)]:
        q=data['q']
        centers=np.arange(1,200,2)
        crop=q[np.ix_(centers<=150,(centers>=22)&(centers<=178))]
        def describe(a):
            return dict(min=float(a.min()),median=float(np.median(a)),max=float(a.max()),below_0p1=float(np.mean(a<.1)))
        direct=data['direct_crop']
        hard=data['hard_boundary']>0
        stats[name]=dict(eta_shape=list(data['eta_yz'].shape),eta_dtype=str(data['eta_yz'].dtype),
            full_yz_q=describe(q),bbox_q=describe(crop),
            bbox_direct_boundary_free_regions=free_regions(direct),
            bbox_hard_boundary_free_regions=free_regions(hard),
            boundary_location_disagreements_inside_mask=int(np.count_nonzero((direct!=hard)&data['mask'].astype(bool))),
            boundary_pixels_outside_mask=int(np.count_nonzero(direct&~data['mask'].astype(bool))))
    stats['region_definition']='4-connected boundary-free image regions on the same 151x157 bbox; hard includes blank outside-mask regions; not grain counts'
    stats['sources']=[str(args.previous.resolve()),str(args.latest.resolve())]
    (args.latest/'preview/direct_argmax_stats.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(json.dumps(stats,indent=2))


if __name__=='__main__':
    main()
