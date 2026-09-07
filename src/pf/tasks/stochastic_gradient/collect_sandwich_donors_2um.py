"""Collect retained real donor observations; no PF simulation or differentiation."""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import numpy as np
from src.pf.tasks.stochastic_gradient import mirror_morphology_2um as mirror


def write_csv(path, rows):
    with path.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(fig, axes, path):
    from figures.icces_figs.plot_style import apply_relative_frame_style
    import matplotlib.pyplot as plt
    fig.tight_layout()
    apply_relative_frame_style(np.ravel(axes))
    fig.savefig(path, dpi=600, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def style():
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import font_manager
    font = font_manager.FontProperties(fname=font_manager.findfont('Arial', fallback_to_default=True)).get_name()
    matplotlib.rcParams.update({'font.family':font, 'font.size':10, 'mathtext.fontset':'custom',
        'mathtext.rm':font, 'mathtext.it':font+':italic', 'mathtext.bf':font+':bold',
        'mathtext.fallback':'stix', 'axes.grid':False, 'xtick.direction':'in', 'ytick.direction':'in'})


def show(ax, image, label, gray=False):
    ax.imshow(1-image if gray else image, origin='lower', extent=mirror.EXTENT,
              interpolation='nearest', aspect='equal', **({'cmap':'gray','vmin':0,'vmax':1} if gray else {}))
    ax.set(xlabel=r'$x$ (µm)', ylabel=r'$z$ (µm)', xticks=(8,150,300,450,506), yticks=(0,50,100))
    ax.text(0,1.04,label,transform=ax.transAxes,va='bottom')


def morphology_canvas(state):
    # Paint native cell colors on the existing edge-centered rendering lattice.
    # This is a categorical renderer, never interpolation/resizing of an observation.
    rgb, rgba = mirror.morphology_fields(state['dominant_xz'], state['melted_xz'], state['colors'])
    zi = np.clip((np.arange(101)-1)//2,0,49)
    xi = np.clip((np.arange(521)-1)//2,0,259)
    canvas = rgb[zi[:,None],xi[None,:]] * (1-rgba[...,3,None])
    return canvas[:,8:507].astype(np.float32)


def grain_metrics(dominant, melted, start, width):
    from scipy.ndimage import label
    # All windows share the same physical top band, so depth alone cannot set this score.
    selected = np.zeros_like(melted)
    x = 2*np.arange(260)+1-8
    selected[35:49] = ((x>=start)&(x<start+width))[None,:]
    selected &= melted
    eq = elongated = counted = 0
    for identity in np.unique(dominant):
        components,n = label((dominant==identity)&melted)
        for k in range(1,n+1):
            z,c = np.where(components==k)
            overlap = np.count_nonzero(selected & (components==k))
            if len(z)<4 or not overlap:
                continue
            eig = np.linalg.eigvalsh(np.cov(np.array([z,c]),bias=True)+np.eye(2)/12)
            aspect = np.sqrt(eig[1]/eig[0])
            counted += overlap
            eq += overlap*(aspect<=2)
            elongated += overlap*(aspect>=3)
    return dict(top_band_melt_fraction=float(selected.sum()/(14*np.count_nonzero((x>=start)&(x<start+width)))),
                equiaxed_area_fraction=eq/max(counted,1), elongated_area_fraction=elongated/max(counted,1))


def collect(input_dir, output):
    output.mkdir(parents=True,exist_ok=False)
    for sub in ['numpy','figures','reports']:(output/sub).mkdir()
    paths=sorted(input_dir.glob('[0-9][0-9]_*.npz'))
    if len(paths)!=9: raise ValueError('Expected all nine donor archives')
    metadata=[]; candidates=[]; previews=[]
    for path in paths:
        state=mirror.load_source({'archive':str(path)},full=True)
        boundary=mirror.boundary_from_eta_xz(state['eta_xz'])
        error=float(np.max(np.abs(boundary-state['roi_boundary'])))
        np.testing.assert_allclose(boundary,state['roi_boundary'],rtol=0,atol=1e-6)
        canvas=morphology_canvas(state)
        name=str(state['profile_name']); slug=str(state['profile_slug'])
        np.savez_compressed(output/'numpy'/f'{slug}.npz',boundary=boundary,morphology_rgb=canvas,
            eta_xz=state['eta_xz'],dominant_xz=state['dominant_xz'],melted_xz=state['melted_xz'],
            colors=state['colors'],schema_version=np.int32(1),state_role='donor_observation',
            source_archive=str(path),shape_zyx=state['shape_zyx'],spacing_mm=state['spacing_mm'],
            xz_index=state['xz_index'],boundary_beta=np.float32(10),boundary_extent_xz_um=mirror.EXTENT)
        metadata.append(dict(slug=slug,name=name,archive=str(path),raw_boundary_max_error=error,
            boundary_density=float(boundary.mean()),eta_dtype=str(state['eta_xz'].dtype)))
        for width in (150,199):
            for start in range(20,499-width-9,2):
                candidates.append(dict(slug=slug,start=start,width=width,**grain_metrics(state['dominant_xz'],state['melted_xz'],start,width)))
        previews.append((name,canvas,boundary))
        print(f'collected {slug}: boundary parity {error}',flush=True)
    style()
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(9,2,figsize=(14,16))
    for row,(name,rgb,boundary) in enumerate(previews):
        show(axes[row,0],rgb,name); show(axes[row,1],boundary,name+' — boundary',True)
    save(fig,axes,output/'figures/donor_overview.png')
    write_csv(output/'reports/donors.csv',metadata)
    write_csv(output/'reports/window_candidates.csv',candidates)
    (output/'reports/collection.json').write_text(json.dumps(dict(donors=metadata,
        base_commit='b0a482d',bbox=mirror.BBOX,extent=mirror.EXTENT,beta=10,vertical_flip=True,
        morphology_proxy='Connected 2D melted grain components with >=4 native cells, full-component PCA aspect <=2 / >=3; area in common z=70–98 µm band. Screening proxy, not definitive CET classification.',
        pf_calls=0,backward_calls=0),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();collect(a.input_dir,a.output_dir)
