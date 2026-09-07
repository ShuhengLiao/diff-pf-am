"""Splice real observation windows and evaluate raw losses, without backward/PF."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from src.pf.tasks.stochastic_gradient import mirror_morphology_2um as mirror
from src.pf.tasks.stochastic_gradient.collect_sandwich_donors_2um import save,show,style,write_csv

SEGMENTS=((0,150),(150,349),(349,499))


def splice(arrays, starts, band=8):
    if band<2 or band>10 or band%2: raise ValueError('Use an even feather width from 2 to 10')
    hard=np.concatenate([a[:,s:s+b-e] for a,s,(e,b) in zip(arrays,starts,SEGMENTS,strict=True)],axis=1)
    feather=hard.copy(); half=band//2
    for i,seam in enumerate((150,349)):
        x=np.arange(seam-half,seam+half)
        li=starts[i]+x-SEGMENTS[i][0];ri=starts[i+1]+x-SEGMENTS[i+1][0]
        if li.min()<0 or ri.min()<0 or li.max()>=499 or ri.max()>=499:
            raise ValueError('Donor windows need real overlap pixels for feathering')
        weight=np.linspace(0,1,band,dtype=np.float32).reshape((1,band)+(1,)*(hard.ndim-2))
        feather[:,x]=(1-weight)*arrays[i][:,li]+weight*arrays[i+1][:,ri]
    outside=np.ones(499,bool)
    for seam in (150,349):outside[seam-half:seam+half]=False
    np.testing.assert_array_equal(feather[:,outside],hard[:,outside])
    return hard,feather


def plot_density_archive(path, destination, version):
    import matplotlib.pyplot as plt
    maps=mirror.read(path)['maps']
    fig=plt.figure(figsize=(11,7.5))
    grid=fig.add_gridspec(4,1,height_ratios=(1,1,1,.08))
    axes=[fig.add_subplot(grid[i]) for i in range(3)]
    for ax,size,dmap in zip(axes,(5,15,31),maps,strict=True):
        im=ax.imshow(dmap,origin='lower',extent=mirror.EXTENT,cmap='viridis',vmin=0,vmax=.5,interpolation='nearest')
        ax.set(xlabel=r'$x$ (µm)',ylabel=r'$z$ (µm)')
        ax.text(0,1.04,f'Version {version}: {size} px density',transform=ax.transAxes)
    fig.colorbar(im,cax=fig.add_subplot(grid[3]),orientation='horizontal')
    save(fig,axes,destination)


def build(donors, config, output):
    from src.pf.vgg_design.local_wd_density_loss import LocalWassersteinDensity
    output.mkdir(parents=True,exist_ok=False)
    for sub in ['numpy','figures','reports']:(output/sub).mkdir()
    loaded={p.stem:mirror.read(p) for p in (donors/'numpy').glob('*.npz')}
    for d in loaded.values():
        if d['boundary'].shape!=(101,499) or d['boundary'].dtype!=np.float32:
            raise ValueError('Invalid donor boundary')
        if not np.isfinite(d['boundary']).all():raise ValueError('Nonfinite donor')
    style()
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig,axes=plt.subplots(3,1,figsize=(11,7))
    for ax,(role,spec) in zip(axes,config['windows'].items(),strict=True):
        d=loaded[spec['donor']];show(ax,d['morphology_rgb'],role+': '+spec['donor'].replace('_',' '))
        ax.add_patch(Rectangle((8+spec['start'],0),spec['width'],100,fill=False,edgecolor='#b40000',linewidth=1.5))
    save(fig,axes,output/'figures/donor_windows.png')
    all_scores=[]; segment_rows=[]; summaries={}
    for version,roles in [('A',['cet1','columnar','cet1']),('B',['cet1','columnar','cet2'])]:
        specs=[config['windows'][r] for r in roles];starts=[s['start'] for s in specs]
        ds=[loaded[s['donor']] for s in specs]
        hard,feather=splice([d['boundary'] for d in ds],starts,config['feather_width_px'])
        rgb_hard,rgb_feather=splice([d['morphology_rgb'] for d in ds],starts,config['feather_width_px'])
        if version=='A':np.testing.assert_array_equal(hard[:,:150],hard[:,349:])
        archive=dict(schema_version=np.int32(1),state_role=np.asarray('synthetic_sandwich_observation_target'),
            boundary=feather,hard_boundary=hard,morphology_rgb_hard=rgb_hard,morphology_rgb_feathered=rgb_feather,
            fixed_observation_bbox=np.asarray(mirror.BBOX),boundary_extent_xz_um=np.asarray(mirror.EXTENT),
            boundary_beta=np.float32(10),vgg_vertical_flip=np.bool_(True),
            config_json=np.asarray(json.dumps(dict(version=version,roles=roles,**config))),
            source_archives=np.asarray([str(d['source_archive']) for d in ds]),
            morphology_semantics=np.asarray('Illustrative categorical donor render and narrow crossfade; no physical eta or grain-boundary reconstruction'))
        path=output/'numpy'/f'version_{version}.npz';np.savez_compressed(path,**archive)
        restored=mirror.read(path)
        for k in ('boundary','hard_boundary','morphology_rgb_hard'):
            np.testing.assert_array_equal(restored[k],archive[k]);assert restored[k].dtype==archive[k].dtype
        for kind,key_h,key_f,gray in [('morphology','morphology_rgb_hard','morphology_rgb_feathered',False),('boundary','hard_boundary','boundary',True)]:
            fig,axes=plt.subplots(2,1,figsize=(11,4.6))
            for ax,k,label in zip(axes,(key_h,key_f),('Hard splice','8 px feather'),strict=True):
                show(ax,restored[k],f'Version {version}: {label}',gray)
            save(fig,axes,output/'figures'/f'version_{version}_{kind}.png')
        visual=LocalWassersteinDensity(feather[None])
        refs=list(dict.fromkeys(['constant_300']+[s['donor'] for s in specs]))
        with visual.torch.no_grad():
            for ref in refs+['hard_splice','target_self']:
                image=hard if ref=='hard_splice' else feather if ref=='target_self' else loaded[ref]['boundary']
                wd,density,scales=visual.raw_terms(visual.torch.tensor(image[None]))
                row=dict(version=version,reference=ref,wd=float(wd),density=float(density),boundary_mse=float(np.mean((image.astype(np.float64)-feather)**2)))
                row.update({f'density_{s}px':float(v) for s,v in zip((5,15,31),scales,strict=True)})
                if not all(np.isfinite(v) for v in list(row.values())[2:]):raise ValueError('Nonfinite score')
                if ref=='target_self' and max(abs(v) for v in list(row.values())[2:])>1e-6:raise ValueError('Nonzero self loss')
                all_scores.append(row)
            maps=np.stack([x.numpy()[0,0] for x in visual.density_maps(visual.torch.tensor(feather[None]))])
        np.savez_compressed(output/'numpy'/f'version_{version}_density.npz',maps=maps,sizes_px=np.array([5,15,31]))
        plot_density_archive(output/'numpy'/f'version_{version}_density.npz', output/'figures'/f'version_{version}_density.png', version)
        for (lo,hi),spec in zip(SEGMENTS,specs,strict=True):
            segment_rows.append(dict(version=version,target_start_px=lo,target_stop_px=hi,
                target_start_x_um=8+lo,target_last_sample_x_um=8+hi-1,donor=spec['donor'],
                donor_start_px=spec['start'],donor_stop_px=spec['start']+hi-lo,
                translation_px=lo-spec['start'],boundary_mean=float(feather[:,lo:hi].mean()),
                interior_top_band_density=float(feather[70:99,lo+5:hi-5].mean())))
        summaries[version]=dict(feather_vs_hard_mse=float(np.mean((feather-hard)**2)),
            seam_mean_adjacent_difference_hard=[float(np.abs(np.diff(hard[:,s-4:s+4],axis=1)).mean()) for s in (150,349)],
            seam_mean_adjacent_difference_feathered=[float(np.abs(np.diff(feather[:,s-4:s+4],axis=1)).mean()) for s in (150,349)],
            loss_settings=visual.metadata)
        print(f'completed version {version}',flush=True)
    write_csv(output/'reports/cheap_scores.csv',all_scores);write_csv(output/'reports/segments.csv',segment_rows)
    (output/'reports/splice_config.json').write_text(json.dumps(config,indent=2))
    (output/'reports/checks.json').write_text(json.dumps(dict(versions=summaries,pf_calls=0,backward_calls=0,optimizer_calls=0,
        checks=['exact hard-window copies','outside feather bands unchanged','A left/right identical','NPZ roundtrip shape/dtype/value','finite raw scores','zero self score'],
        baseline='Constant 300 retained donor; not a newly simulated optimizer u0',
        seam_note='Crossfade reduces pixel discontinuity; it cannot guarantee connected physical grains across a synthetic interface.'),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--donors',type=Path,required=True);p.add_argument('--config',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();build(a.donors,json.loads(a.config.read_text()),a.output_dir)
