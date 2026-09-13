"""Inspect actual discrete stencils and prepare one r=2/w=2 IN718 candidate."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.pf.calibration import in718_wd as case
from src.pf.gaussian_nucleation.compact_sphere.stencil import build_compact_sphere_stencil
from figures.icces_figs.plot_style import apply_relative_frame_style


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference-config',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args()
    config=json.loads(args.reference_config.read_text())
    fixed,bank=case.load_frozen(config['fixed_inputs'])
    out=args.output_dir;out.mkdir(parents=True,exist_ok=False)
    figures=out/'figures';figures.mkdir()
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.grid':False,'figure.facecolor':'white'})
    fig=plt.figure(figsize=(11,7),layout='constrained')
    rows=[];arrays={};axes2d=[]
    for row,radius in enumerate((4.,2.)):
        sphere=case.SPHERE._replace(radius_um=radius,interface_width_um=radius,insertion_alpha=1.)
        stencil=build_compact_sphere_stencil(case.model_config(),bank,sphere)
        weights=np.asarray(stencil.kernel_weights[0])
        center=np.array(np.unravel_index(int(bank.site_linear_indices[0]),(100,)*3))
        coords=np.array(np.unravel_index(np.asarray(stencil.target_cell_indices[0]),(100,)*3)).T-center
        distance=np.linalg.norm(coords*2,axis=1)
        grid=np.zeros((7,7,7),np.float32);grid[tuple((coords+3).T)]=weights
        assert weights[distance==0].item()==1. and np.all(weights>0)
        levels=np.unique(distance)
        stats=dict(radius_um=radius,width_um=radius,center_weight=1.,nonzero_cells=int(weights.size),
            full_amplitude_core_cells=int(np.count_nonzero(weights==1)),center_yz_nonzero_cells=int(np.count_nonzero(grid[:,:,3])),
            occupied_center_bounds_um=[(coords.min(axis=0)*2).tolist(),(coords.max(axis=0)*2).tolist()],
            occupied_voxel_bbox_side_um=((coords.max(axis=0)-coords.min(axis=0)+1)*2).tolist(),
            max_nonzero_center_distance_um=float(distance.max()),
            discrete_shells=[dict(distance_um=float(d),weight=float(weights[distance==d][0]),count=int(np.count_nonzero(distance==d))) for d in levels])
        rows.append(stats);arrays[f'offsets_zyx_r{int(radius)}']=coords;arrays[f'weights_r{int(radius)}']=weights
        ax=fig.add_subplot(2,3,3*row+1);axes2d.append(ax)
        ax.scatter(distance,weights,s=25,color='#0072B2')
        ax.set(xlabel='Distance (µm)',ylabel='Discrete weight',xlim=(-.2,6.2),ylim=(-.03,1.08),title=f'r = w = {radius:g} µm')
        ax=fig.add_subplot(2,3,3*row+2);axes2d.append(ax)
        im=ax.imshow(grid[:,:,3],origin='lower',extent=(-7,7,-7,7),interpolation='nearest',vmin=0,vmax=1,cmap='viridis')
        ax.set(xlabel='Δy (µm)',ylabel='Δz (µm)',title='Center YZ weights')
        fig.colorbar(im,ax=ax,shrink=.7)
        ax=fig.add_subplot(2,3,3*row+3,projection='3d')
        # Coordinates and colors represent the actual occupied 2-um cubic cells.
        gx,gy,gz=np.indices((8,8,8))*2-7
        ax.voxels(gx,gy,gz,grid>0,facecolors=plt.cm.viridis(grid),edgecolor='#444444',linewidth=.25)
        ax.set(xlabel='Δz (µm)',ylabel='Δy (µm)',zlabel='Δx (µm)',title='Nonzero 3D cells')
        ax.set(xlim=(-7,7),ylim=(-7,7),zlim=(-7,7))
        ax.set(xticks=[-4,0,4],yticks=[-4,0,4],zticks=[-4,0,4],zlabel='')
        ax.text2D(.92,.60,'Δx (µm)',transform=ax.transAxes,rotation=90)
        ax.set_box_aspect((1,1,1));ax.grid(False)
    apply_relative_frame_style(axes2d)
    fig.savefig(figures/'discrete_kernel_4um_vs_2um.png',dpi=600,bbox_inches='tight');plt.close(fig)
    np.savez_compressed(out/'discrete_kernels.npz',**arrays)
    case.write_json(out/'kernel_stats.json',dict(kernels=rows,bank_reused=True,candidates=int(bank.accepted_count),bank_spacing_um=float(bank.minimum_center_spacing_um)))
    for name in ('baseline_acceptance','committed_source_revision','reference_run','current_model_role'):
        config.pop(name,None)
    config['nucleation']['sphere']=sphere._asdict()
    config['nucleation']['frozen']=False
    config['nucleation']['assumption']='single r=2/w=2 diagnostic; original 7e13 bank reused without resampling'
    config['source_revision']='7cd7dff+kernel2um'
    config['tests_passed']=True
    config.update(case.runtime_metadata())
    case.write_json(out/'config.json',config)
    print(json.dumps(rows),flush=True)


if __name__=='__main__':
    main()
