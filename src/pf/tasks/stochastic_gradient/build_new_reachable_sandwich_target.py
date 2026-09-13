"""Native donor crops for the 200/120/200 um Sandwich; no PF evaluations."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import numpy as np

EXTENT = (0., 520., 0., 100.)
CUTS = (0, 200, 320, 520)
SOURCES = ('mild_cosine', 'constant_600', 'mild_cosine')
WINDOWS = ((20, 220), (60, 180), (20, 220))
SAMPLING_WINDOWS = (WINDOWS[0], WINDOWS[1], (300, 500))


def read_donor(path):
    with np.load(path, allow_pickle=False) as data:
        shape = tuple(data['shape_zyx'])
        assert shape == (50, 100, 260)
        np.testing.assert_allclose(data['spacing_mm'], .002, rtol=0, atol=1e-12)
        index = int(data['xz_index'])
        assert index == 50
        eta = data['eta_xz'].copy() if 'eta_xz' in data else data['eta'].reshape((*shape, 20))[:, index].copy()
        labels = data['dominant_xz'].copy()
        np.testing.assert_array_equal(labels, eta.argmax(-1))
        colors = data['orientation_colors'].copy()
        melted = data['melted_xz'].copy()
        source = str(data['source_archive']) if 'source_archive' in data else str(path.resolve())
    assert eta.shape == (50,260,20) and eta.dtype == np.float32 and np.isfinite(eta).all()
    return dict(eta_xz=eta, labels=labels, colors=colors, melted=melted, source=source)


def render(donor):
    from src.pf.calibration.boundary import soft_boundary_from_eta, hard_boundary_from_ids, EDGE_CENTERED_RENDERER
    boundary = np.asarray(soft_boundary_from_eta(donor['eta_xz'], beta=10., eps=1e-3,
                                                boundary_renderer=EDGE_CENTERED_RENDERER))
    edges = np.asarray(hard_boundary_from_ids(donor['labels'], boundary_renderer=EDGE_CENTERED_RENDERER))
    native = np.ones((50,260,3), np.float32)
    native[donor['melted']] = donor['colors'][donor['labels'][donor['melted']]]
    z = np.clip((np.arange(101)-1)//2, 0, 49)
    x = np.clip((np.arange(521)-1)//2, 0, 259)
    rgb = native[z[:,None], x[None,:]] * (1-edges[...,None])
    return boundary.astype(np.float32), rgb.astype(np.float32)


def compose(arrays, windows=SAMPLING_WINDOWS, feather=4):
    """Translate donor samples; include x=520 exactly once in the last strip."""
    hard = np.concatenate([a[:,lo:hi+(i==2)] for i,(a,(lo,hi)) in
                           enumerate(zip(arrays, windows, strict=True))], axis=1)
    mixed = hard.copy()
    half = feather//2
    for i,seam in enumerate(CUTS[1:-1]):
        left = arrays[i][:,windows[i][1]-half:windows[i][1]+half]
        right = arrays[i+1][:,windows[i+1][0]-half:windows[i+1][0]+half]
        weight = np.linspace(0,1,feather,dtype=np.float32).reshape((1,feather)+(1,)*(hard.ndim-2))
        mixed[:,seam-half:seam+half] = (1-weight)*left+weight*right
    return hard, mixed


def construct(donors, center_window=WINDOWS[1]):
    assert center_window[1]-center_window[0] == 120
    assert all(x % 2 == 0 for x in center_window)
    names = SOURCES
    windows = (WINDOWS[0], center_window, WINDOWS[2])
    sampling = (WINDOWS[0], center_window, SAMPLING_WINDOWS[2])
    left = donors['mild_cosine']
    # Reflect native eta/labels/melt support before rendering. The full donor
    # supplies real seam guard cells; [150:250] below is exactly [10:110][::-1].
    right = dict(left, **{key:left[key][:,::-1].copy() for key in ('eta_xz','labels','melted')})
    segments = (left, donors['constant_600'], right)
    rendered = [render(d) for d in segments]
    hard, boundary = compose([a[0] for a in rendered], sampling)
    hard_rgb, rgb = compose([a[1] for a in rendered], sampling)
    labels = np.concatenate([d['labels'][:,lo//2:hi//2] for d,(lo,hi) in zip(segments,sampling,strict=True)],axis=1)
    melted = np.concatenate([d['melted'][:,lo//2:hi//2] for d,(lo,hi) in zip(segments,sampling,strict=True)],axis=1)
    np.testing.assert_array_equal(labels[:,160:], labels[:,:100][:,::-1])
    np.testing.assert_array_equal(melted[:,160:], melted[:,:100][:,::-1])
    mapping = [dict(donor=n, source=donors[n]['source'], source_x_um=[lo,hi],
                    target_x_um=[a,b], translation_x_um=a-lo) for n,(lo,hi),a,b in
               zip(names,windows,CUTS[:-1],CUTS[1:],strict=True)]
    mapping[2].update(horizontal_mirror=True, mirror_layer='native eta, labels and melt support',
                      translation_x_um=540, coordinate_map='x_target=540-x_source',
                      source_native_columns=[10,110])
    result = dict(schema_version=np.int32(3), target_locked=np.bool_(True),
        state_role=np.asarray('synthetic_sandwich_observation_target'),
        boundary=boundary, hard_boundary=hard, morphology_rgb_hard=hard_rgb, morphology_rgb_feathered=rgb,
        native_labels_xz=labels, melted_xz=melted, shape_zyx=np.array([50,100,260],np.int32),
        spacing_mm=np.full(3,.002), xz_index=np.int32(50), shape=np.array([101,521],np.int32),
        boundary_extent_xz_um=np.asarray(EXTENT), boundary_beta=np.float32(10), vgg_vertical_flip=np.bool_(True),
        fixed_observation_bbox=np.array([0,50,0,260],np.int32),
        segment_boundaries_px=np.array([0,200,320,521],np.int32), segment_boundaries_um=np.array(CUTS),
        donor_names=np.array(names), source_archives=np.array([donors[n]['source'] for n in names]),
        source_windows_xz_px=np.array([[lo,hi,0,100] for lo,hi in windows]),
        donor_observation_extent_xz_um=np.asarray(EXTENT),
        translations_xz_px=np.array([[-20,0],[200-center_window[0],0],[540,0]]),
        scale_factors_xz=np.array([[1.,1.],[1.,1.],[-1.,1.]]),
        reflection_x=np.array([False,False,True]), feather_width_px=np.int32(4),
        provenance_json=np.asarray(json.dumps(dict(segments=mapping, source_coordinate_space='full donor physical um',
                                                   pf_calls=0, scaling=False, rotation=False))))
    from sandwich_full_domain import validate_target
    validate_target(result)
    assert labels.shape == (50,260)
    return result


def plot(target, reference, donors, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from figures.icces_figs.plot_style import apply_relative_frame_style
    font = font_manager.FontProperties(fname=font_manager.findfont('Arial')).get_name()
    plt.rcParams.update({'font.family':font, 'font.size':11, 'axes.grid':False,
        'mathtext.fontset':'custom','mathtext.rm':font,'mathtext.it':font+':italic',
        'mathtext.bf':font+':bold','mathtext.fallback':'stix'})
    def draw(ax, values, gray=False):
        ax.imshow(values, origin='lower', extent=EXTENT, interpolation='nearest', aspect='equal',
                  **dict(cmap='gray',vmin=0,vmax=1) if gray else {})
        ax.set(xlim=(0,520),ylim=(0,100),xticks=(0,100,200,320,420,520),yticks=(0,50,100),
               xlabel=r'$x$ (µm)',ylabel=r'$z$ (µm)')
    def save(fig, axes, name):
        fig.tight_layout()
        apply_relative_frame_style(axes)
        fig.savefig(output/name, dpi=600, facecolor='white', bbox_inches='tight')
        plt.close(fig)
    for name,key,gray in [('target_boundary.png','boundary',True),('target_composite.png','morphology_rgb_feathered',False)]:
        fig,ax=plt.subplots(figsize=(10,2.6))
        draw(ax,1-target[key] if gray else target[key],gray)
        save(fig,[ax],name)
    fig,ax=plt.subplots(figsize=(10,2.8))
    draw(ax,target['morphology_rgb_hard'])
    for x in CUTS[1:-1]: ax.axvline(x,color='#444444',ls='--',lw=.8)
    for x,label in [(100,'Fan · 200 µm'),(260,'Columnar · 120 µm'),(420,'Fan · 200 µm')]:
        ax.text(x,106,label,ha='center',va='bottom')
    save(fig,[ax],'target_geometry.png')
    fig,axes=plt.subplots(2,1,figsize=(10,5.2))
    for ax,values in zip(axes,(target,reference),strict=True):
        lo,hi = values['source_windows_xz_px'][1,:2]
        draw(ax,values['morphology_rgb_feathered'])
        ax.text(0,106,f'600 W: {lo}–{hi} µm',va='bottom')
    save(fig,axes,'center_donor_comparison.png')
    fig,ax=plt.subplots(figsize=(10,2.8))
    draw(ax,render(donors['constant_600'])[1])
    for x in target['source_windows_xz_px'][1,:2]: ax.axvline(x,color='#444444',ls='--',lw=.8)
    save(fig,[ax],'constant_600_donor_window.png')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--donor-dir',type=Path,required=True)
    p.add_argument('--constant-600',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args()
    donors={'mild_cosine':read_donor(args.donor_dir/'02_mild_cosine.npz')}
    donors['constant_600']=read_donor(args.constant_600)
    target=construct(donors)
    reference=construct(donors,(40,160))
    out=args.output_dir
    out.mkdir(parents=True,exist_ok=False)
    (out/'numpy').mkdir(); (out/'figures').mkdir()
    restored = []
    for name,data in [('reachable_sandwich_target',target),('center_40_160_reference',reference)]:
        path=out/'numpy'/f'{name}.npz'
        np.savez_compressed(path,**data)
        with np.load(path,allow_pickle=False) as saved:
            for key,value in data.items():
                np.testing.assert_array_equal(saved[key],value)
                assert saved[key].dtype == np.asarray(value).dtype
            restored.append(dict(saved))
    plot(*restored,donors,out/'figures')
    print(json.dumps(dict(target=str(out/'numpy/reachable_sandwich_target.npz'),
        native_shape=list(target['native_labels_xz'].shape), boundary_shape=list(target['boundary'].shape),
        physical_extent=EXTENT, segments=json.loads(str(target['provenance_json']))['segments'])),flush=True)


if __name__ == '__main__':
    main()
