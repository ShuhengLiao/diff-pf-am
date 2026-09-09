"""Derive each full-domain target from its retained PF source, without PF calls."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np


def read(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=('recover', 'mirror'), required=True)
    for name in ('source-archive', 'production-code', 'output-dir'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--old-target', type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.production_code.resolve()))
    from src.pf.tasks.stochastic_gradient import mirror_morphology_2um as mirror
    from src.pf.calibration.boundary import hard_boundary_from_ids, EDGE_CENTERED_RENDERER
    from unified_full_domain import full_boundary, validate_target, EXTENT
    from unified_target_figures import style, save, morphology
    import jax
    import matplotlib.pyplot as plt
    from PIL import Image

    assert jax.devices()[0].platform == 'cpu'
    source = read(args.source_archive)
    old_target = read(args.old_target) if args.old_target else None
    shape = tuple(source['shape_zyx'])
    assert shape == (50, 100, 260) and int(source['xz_index']) == 50
    np.testing.assert_allclose(source['spacing_mm'], [.002]*3, rtol=0, atol=1e-12)
    assert source['eta'].shape == (1300000, 20) and source['eta'].dtype == np.float32
    assert source['maximum_temperature'].shape == (1300000,)
    assert source['maximum_temperature'].dtype == np.float32
    assert np.isfinite(source['eta']).all() and np.isfinite(source['maximum_temperature']).all()
    if args.task == 'recover':
        assert str(source['source_commit']) == '9c65f1a00d160f9c5c527aacd1a304f7c468ec8a'
        assert int(source['target_seed']) == 1
        np.testing.assert_array_equal(source['P_active'], np.r_[np.full(67, 600.), np.full(67, 100.)])
    else:
        assert old_target is not None and int(source['update']) == 18
        assert str(old_target['source_archive']) == str(args.source_archive)
    colors = source['colors'] if 'colors' in source else old_target['colors']
    eta = source['eta'].reshape((*shape, 20))
    maximum = source['maximum_temperature'].reshape(shape)
    source_xz = eta[:, 50]
    source_boundary = np.asarray(full_boundary(source_xz))
    old_boundary = np.asarray(mirror.boundary_from_eta_xz(source_xz))
    if args.task == 'mirror':
        np.testing.assert_allclose(old_boundary, old_target['source_boundary'], rtol=0, atol=1e-6)
        old_boundary = old_boundary[:, ::-1].copy()
        np.testing.assert_allclose(old_boundary, old_target['boundary'], rtol=0, atol=1e-6)
        eta = np.ascontiguousarray(eta[:, :, ::-1])
        maximum = np.ascontiguousarray(maximum[:, :, ::-1])
    eta_xz = eta[:, 50].copy()
    boundary = np.asarray(full_boundary(eta_xz))
    expected = source_boundary[:, ::-1] if args.task == 'mirror' else source_boundary
    np.testing.assert_allclose(boundary, expected, rtol=0, atol=1e-6)
    # ROI endpoints have different neighbors. Compare only matching interior pixels.
    full_start = 14 if args.task == 'mirror' else 8
    difference = float(np.max(np.abs(boundary[:, full_start+1:full_start+498]-old_boundary[:, 1:-1])))
    assert difference <= 1e-6
    provenance = dict(source_archive=str(args.source_archive), task=args.task,
        source_label='seed-1 600-to-100 W' if args.task == 'recover' else 'Different-initial Best u18',
        transform='identity' if args.task == 'recover' else 'full-domain horizontal reflection',
        mirror_axis_x_um=None if args.task == 'recover' else 260.,
        old_mirror_axis_x_um=None if args.task == 'recover' else 257.,
        source_simulation_recomputed=False, resize=False, padding=False, pf_calls=0)
    if old_target is not None:
        provenance['old_target_provenance'] = json.loads(str(old_target['provenance_json']))
    target = dict(schema_name=np.asarray('simulation_full_domain_pf_target'),
        schema_version=np.int32(1), task=np.asarray(args.task), target_locked=np.bool_(True),
        state_role=np.asarray('target'), boundary=boundary.astype(np.float32),
        hard_boundary=np.asarray(hard_boundary_from_ids(eta_xz.argmax(-1), boundary_renderer=EDGE_CENTERED_RENDERER)),
        eta_xz=eta_xz, maximum_temperature_xz=maximum[:, 50].copy(), colors=colors,
        shape_zyx=source['shape_zyx'], spacing_mm=source['spacing_mm'], xz_index=source['xz_index'],
        liquidus_temperature=source['liquidus_temperature'], boundary_beta=np.float32(10),
        boundary_extent_xz_um=np.asarray(EXTENT), vgg_vertical_flip=np.bool_(True),
        provenance_json=np.asarray(json.dumps(provenance)), source_archive=np.asarray(str(args.source_archive)),
        process_values=source['P_active'] if args.task == 'recover' else source['process'])
    validate_target(target)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    stem = f'{args.task}_target_full_domain_0_520'
    np.savez_compressed(output/f'{stem}.npz', **target)
    np.savez_compressed(output/'target_full_fields.npz', **target,
        eta=eta.reshape(1300000, 20), maximum_temperature=maximum.reshape(1300000))
    Image.fromarray(np.rint(255*(1-boundary)).astype(np.uint8)).save(output/f'{stem}.png')
    style()
    fig, axes = plt.subplots(2, 1, figsize=(8, 4))
    for ax, image, extent, label in zip(axes, (old_boundary, boundary), ((8, 506, 0, 100), EXTENT),
            (f'Old {args.task.title()} Target', f'Full-domain {args.task.title()} Target'), strict=True):
        ax.imshow(1-image, cmap='gray', vmin=0, vmax=1, origin='lower', extent=extent,
                  interpolation='nearest', aspect='equal')
        ax.set(xlim=(0, 520), ylim=(0, 100), xlabel=r'$x$ (µm)', ylabel=r'$z$ (µm)')
        ax.set_title(label, loc='left', fontsize=11)
    save(fig, axes, output/'target_comparison.png')
    fig, ax = plt.subplots(figsize=(8, 2.2))
    morphology(ax, target, 'Target')
    save(fig, [ax], output/'target_ipf.png')
    report = dict(passed=True, boundary_shape=list(boundary.shape),
        extent=list(EXTENT), old_interior_max_abs_difference=difference,
        source_shape=[int(v) for v in shape], source_dtype=str(source['eta'].dtype), **provenance)
    (output/'target_check.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
