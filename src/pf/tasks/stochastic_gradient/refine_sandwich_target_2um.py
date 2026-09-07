"""Refine retained sandwich observations, with visual selection before scoring."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from src.pf.tasks.stochastic_gradient.collect_sandwich_donors_2um import save, show, style, write_csv
from src.pf.tasks.stochastic_gradient.build_sandwich_target_2um import plot_density_archive
from src.pf.tasks.stochastic_gradient import mirror_morphology_2um as observation


def transformed_strip(array, spec, segment, feather):
    """Sample one affine observation strip, including real donor overlap pixels."""
    from scipy.ndimage import map_coordinates
    start, stop = segment
    x0, x1, z0, z1 = spec['source_window_xz_px']
    sx = (stop-start)/(x1-x0)
    sz = 100/(z1-z0)
    if not .8 <= sx <= 1.2 or not .8 <= sz <= 1.2:
        raise ValueError('Only mild scaling within 20 percent is supported')
    x = np.arange(start-feather//2, stop+feather//2, dtype=np.float64)
    xs = x0 + (x-start)/sx
    zs = z0 + np.arange(101, dtype=np.float64)/sz
    if xs.min()<0 or xs.max()>498 or zs.min()<0 or zs.max()>100:
        raise ValueError('Transform needs pixels outside the real retained observation')
    coordinates=np.array(np.meshgrid(zs,xs,indexing='ij'))
    if array.ndim==2:
        out=map_coordinates(array,coordinates,order=1,mode='nearest',prefilter=False)
    else:
        out=np.stack([map_coordinates(array[...,c],coordinates,order=0,mode='nearest',prefilter=False) for c in range(3)],axis=-1)
    return out.astype(np.float32), dict(scale_x=sx,scale_z=sz,translation_x_px=start-sx*x0,
        translation_z_px=-sz*z0,source_window_xz_px=[x0,x1,z0,z1],target_segment_px=[start,stop],
        source_z_end_inclusive=True,interpolation='linear boundary, nearest categorical IPF',
        coordinate_map='x_target=scale_x*x_source+translation_x_px; z_target=scale_z*z_source+translation_z_px')


def compose(strips, segments, feather):
    half=feather//2
    hard=np.concatenate([a[:,half:half+hi-lo] for a,(lo,hi) in zip(strips,segments,strict=True)],axis=1)
    mixed=hard.copy()
    for i,(_,seam) in enumerate(segments[:-1]):
        weight=np.linspace(0,1,feather,dtype=np.float32).reshape((1,feather)+(1,)*(hard.ndim-2))
        mixed[:,seam-half:seam+half]=(1-weight)*strips[i][:,-feather:]+weight*strips[i+1][:,:feather]
    outside=np.ones(499,bool)
    for _,s in segments[:-1]:outside[s-half:s+half]=False
    np.testing.assert_array_equal(hard[:,outside],mixed[:,outside])
    return hard,mixed


def prepare(donors,config,output):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    style()
    output.mkdir(parents=True,exist_ok=False)
    for sub in ('numpy','figures','reports'):(output/sub).mkdir()
    data={p.stem:observation.read(p) for p in (donors/'numpy').glob('*.npz')}
    for d in data.values():
        if d['boundary'].shape!=(101,499) or d['boundary'].dtype!=np.float32 or float(d['boundary_beta'])!=10:
            raise ValueError('Invalid donor observation')
        if not np.isfinite(d['boundary']).all():raise ValueError('Nonfinite donor')
    fig,axes=plt.subplots(3,3,figsize=(16,10))
    for ax,(name,d) in zip(axes.flat,data.items(),strict=True):show(ax,d['morphology_rgb'],name.replace('_',' '))
    save(fig,axes,output/'figures/donor_candidate_overview.png')
    rows=[]; archives=[]
    for name,candidate in config['candidates'].items():
        cuts=candidate['segment_boundaries_px'];segments=list(zip(cuts[:-1],cuts[1:]))
        if len(cuts)!=4 or cuts[0]!=0 or cuts[-1]!=499 or any(b<=a for a,b in segments):raise ValueError('Invalid segments')
        feather=candidate['feather_width_px']
        if feather not in (6,8,10):raise ValueError('Narrow even feather required')
        arrays=[];colors=[];transforms=[]
        for role,spec,segment in zip(('left','middle','right'),candidate['donors'],segments,strict=True):
            donor=data[spec['donor']]
            a,t=transformed_strip(donor['boundary'],spec,segment,feather)
            rgb,_=transformed_strip(donor['morphology_rgb'],spec,segment,feather)
            arrays.append(a);colors.append(rgb);transforms.append(t)
            rows.append(dict(candidate=name,role=role,donor=spec['donor'],**t,archive=str(donor['source_archive'])))
        hard,soft=compose(arrays,segments,feather);rgb_hard,rgb_soft=compose(colors,segments,feather)
        fields=dict(schema_version=np.int32(2),state_role='synthetic_sandwich_observation_target',
            boundary=soft,hard_boundary=hard,morphology_rgb_hard=rgb_hard,morphology_rgb_feathered=rgb_soft,
            shape=np.asarray(soft.shape,np.int32),fixed_observation_bbox=np.asarray(observation.BBOX,np.int32),
            boundary_beta=np.float32(10),boundary_extent_xz_um=np.asarray(observation.EXTENT),vgg_vertical_flip=np.bool_(True),
            segment_boundaries_px=np.asarray(cuts,np.int32),donor_names=np.asarray([d['donor'] for d in candidate['donors']]),
            source_windows_xz_px=np.asarray([t['source_window_xz_px'] for t in transforms]),
            translations_xz_px=np.asarray([[t['translation_x_px'],t['translation_z_px']] for t in transforms]),
            scale_factors_xz=np.asarray([[t['scale_x'],t['scale_z']] for t in transforms]),feather_width_px=np.int32(feather),
            source_archives=np.asarray([str(data[d['donor']]['source_archive']) for d in candidate['donors']]),
            provenance_json=json.dumps(dict(candidate=name,configuration=candidate,transforms=transforms)),
            observation_note='Affine operations on real rendered observations only; no reconstructed physical state. Beta refers to donor rendering before affine sampling.')
        path=output/'numpy'/f'{name}.npz';np.savez_compressed(path,**fields)
        restored=observation.read(path)
        for key in ('boundary','hard_boundary','scale_factors_xz'):
            np.testing.assert_array_equal(restored[key],fields[key]);assert restored[key].dtype==fields[key].dtype
        archives.append((name,restored))
        for kind,keys,gray in [('morphology',('morphology_rgb_hard','morphology_rgb_feathered'),False),('boundary',('hard_boundary','boundary'),True)]:
            fig,axes=plt.subplots(2,1,figsize=(11,4.6))
            for ax,key,label in zip(axes,keys,('Hard splice',f'{feather} px feather'),strict=True):show(ax,restored[key],name+': '+label,gray)
            save(fig,axes,output/'figures'/f'{name}_{kind}.png')
        fig,axes=plt.subplots(3,1,figsize=(11,7))
        for ax,role,spec in zip(axes,('CET left','Columnar','CET right'),candidate['donors'],strict=True):
            show(ax,data[spec['donor']]['morphology_rgb'],name+' '+role+': '+spec['donor'].replace('_',' '))
            x0,x1,z0,z1=spec['source_window_xz_px']
            ax.add_patch(Rectangle((8+x0,z0),x1-x0,z1-z0,fill=False,edgecolor='#ad1919',linewidth=1.5))
        save(fig,axes,output/'figures'/f'{name}_donor_windows.png')
    for kind,key,gray in [('morphology','morphology_rgb_feathered',False),('boundary','boundary',True)]:
        fig,axes=plt.subplots(len(archives),1,figsize=(12,2.4*len(archives)))
        for ax,(name,d) in zip(np.atleast_1d(axes),archives,strict=True):show(ax,d[key],name,gray)
        save(fig,axes,output/'figures'/f'{kind}_comparison.png')
    fig,axes=plt.subplots(len(archives),1,figsize=(12,2.4*len(archives)))
    for ax,(name,d) in zip(np.atleast_1d(axes),archives,strict=True):
        show(ax,d['morphology_rgb_feathered'],name)
        for seam in d['segment_boundaries_px'][1:-1]:ax.axvline(8+seam,color='#ad1919',linestyle='--',linewidth=.8)
        for lo,hi,label in zip(d['segment_boundaries_px'][:-1],d['segment_boundaries_px'][1:],d['donor_names'],strict=True):
            ax.text(8+(lo+hi)/2,-36,label.replace('_',' '),ha='center',fontsize=9)
    save(fig,axes,output/'figures/provenance_overlay.png')
    write_csv(output/'reports/transforms.csv',rows)
    (output/'reports/config.json').write_text(json.dumps(config,indent=2))
    print('Visual candidates saved; no loss evaluated',flush=True)


def score_selected(donors,output,winners):
    from src.pf.vgg_design.local_wd_density_loss import LocalWassersteinDensity
    if not 1<=len(winners)<=2:raise ValueError('Score only one or two visually selected targets')
    style();rows=[]
    if (output/'reports/metrics.csv').exists():
        import csv
        with (output/'reports/metrics.csv').open() as stream:
            rows=[r for r in csv.DictReader(stream) if r['candidate'] not in winners]
    if len(set(winners)|{r['candidate'] for r in rows})>2:
        raise ValueError('At most two visual candidates may be scored in this preparation')
    for name in winners:
        d=observation.read(output/'numpy'/f'{name}.npz');target=d['boundary']
        visual=LocalWassersteinDensity(target[None])
        with visual.torch.no_grad():
            for ref in ('constant_300','mild_cosine','low_to_high','target_self'):
                a=target if ref=='target_self' else observation.read(donors/'numpy'/f'{ref}.npz')['boundary']
                wd,density,scales=visual.raw_terms(visual.torch.tensor(a[None]))
                row=dict(candidate=name,reference=ref,wd=float(wd),density=float(density),boundary_mse=float(np.mean((a.astype(np.float64)-target)**2)))
                row.update({f'density_{s}px':float(v) for s,v in zip((5,15,31),scales,strict=True)})
                if not all(np.isfinite(v) for v in list(row.values())[2:]):raise ValueError('Nonfinite score')
                if ref=='target_self' and max(abs(v) for v in list(row.values())[2:])>1e-6:raise ValueError('Nonzero self score')
                rows.append(row)
            maps=np.stack([m.numpy()[0,0] for m in visual.density_maps(visual.torch.tensor(target[None]))])
        np.savez_compressed(output/'numpy'/f'{name}_density.npz',maps=maps,sizes_px=np.array([5,15,31]))
        plot_density_archive(output/'numpy'/f'{name}_density.npz',output/'figures'/f'{name}_density.png',name)
    write_csv(output/'reports/metrics.csv',rows)
    import shutil
    shutil.copy2(output/'numpy'/f'{winners[0]}.npz', output/'numpy/winner_target.npz')
    (output/'reports/checks.json').write_text(json.dumps(dict(visual_winner=winners[0], scored_candidates=list(dict.fromkeys(r['candidate'] for r in rows)),
        checks=['source observation shape/dtype/beta','affine crop coordinate test','no out-of-domain sampling',
                'outside feather bands unchanged','NPZ roundtrip values and dtype','finite scores','zero self score'],
        pf_calls=0,backward_calls=0,optimizer_calls=0),indent=2))
    print('Selected-target cheap checks complete',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--donors',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--config',type=Path);group.add_argument('--score-selected',nargs='+')
    a=p.parse_args()
    if a.config:prepare(a.donors,json.loads(a.config.read_text()),a.output_dir)
    else:score_selected(a.donors,a.output_dir,a.score_selected)
