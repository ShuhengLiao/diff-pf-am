"""Export existing Recover XZ components and Euler angles for MTEX 7.1.

Run from the repository root with python -m diagnostics.export_recover_mtex_2d.
No shape measurements are recomputed: the comparison sample comes from the
retained Python full-domain analysis, keyed by the original component ID.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from diagnostics.analyze_sandwich_2d_grain_aspect import connected_grain_labels
from src.pf.orientations import build_orientation_bank


def export_map(path, labels, bank):
    grains = connected_grain_labels(labels)
    z, x = np.indices(labels.shape)
    values = np.column_stack(((2*x+1).ravel(), (2*z+1).ravel(),
                              np.degrees(bank.euler_angles[labels]).reshape(-1, 3),
                              np.ones(labels.size), grains.ravel()))
    np.savetxt(path, values, delimiter=',', comments='',
               header='x_um,z_um,Euler1_deg,Phi_deg,Euler2_deg,phase,grainId',
               fmt=['%d', '%d', '%.17g', '%.17g', '%.17g', '%d', '%d'])
    np.testing.assert_allclose(np.loadtxt(path, delimiter=',', skiprows=1), values)
    return grains


def run(input_bundle, python_reference, output_dir):
    with np.load(input_bundle, allow_pickle=False) as data:
        bundle = dict(data)
    with np.load(python_reference, allow_pickle=False) as data:
        ref = dict(data)
    states = ['Target', 'u0', 'u54']
    np.testing.assert_array_equal(bundle['states'], states)
    np.testing.assert_array_equal(bundle['labels_xz'], ref['labels_xz'])
    np.testing.assert_array_equal(bundle['spacing_zx_um'], [2, 2])
    np.testing.assert_array_equal(bundle['domain_xz_um'], [0, 520, 0, 100])
    assert bundle['labels_xz'].shape == (3, 50, 260)
    bank = build_orientation_bank(20, seed=1)
    np.testing.assert_allclose(bundle['orientation_colors'], bank.ipf_z_colors, atol=1e-6)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    inputs = output_dir / 'input'
    inputs.mkdir(parents=True)
    names = ['target_mtex.csv', 'initial_u0_mtex.csv', 'best_u54_mtex.csv']
    rows = []
    for i, (state, filename) in enumerate(zip(states, names)):
        grains = export_map(inputs / filename, bundle['labels_xz'][i], bank)
        np.testing.assert_array_equal(grains, ref['grain_labels'][i])
        ids = ref[f'{state}_grain_id']
        assert len(ids) == [402, 509, 423][i]
        assert ref[f'{state}_selected'].sum() == [327, 431, 367][i]
        for j, grain_id in enumerate(ids):
            rows.append(dict(state=state, grain_id=int(grain_id),
                             selected=int(ref[f'{state}_selected'][j]),
                             touches_outer_boundary=int(ref[f'{state}_touches_outer_boundary'][j]),
                             cell_count=int(np.count_nonzero(grains == grain_id)),
                             python_ar=float(ref[f'{state}_aspect_ratio'][j]),
                             python_area_um2=float(ref[f'{state}_area_um2'][j]),
                             python_diameter_um=float(ref[f'{state}_equivalent_diameter_um'][j])))
    with (inputs / 'python_reference.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # Same-orientation disconnected components, diagonal contact and bars.
    fixture = np.zeros((12, 18), dtype=int)
    fixture[1:3, 1:8] = 1
    fixture[4:11, 12:14] = 1
    fixture[0, 16] = fixture[1, 17] = 2
    fixture_grains = export_map(inputs / 'fixture_mtex.csv', fixture, bank)
    assert fixture_grains[0, 16] != fixture_grains[1, 17]
    assert fixture_grains[1, 1] != fixture_grains[4, 12]
    metadata = dict(schema_version=1, states=states, input_files=names,
                    source_bundle=str(input_bundle.resolve()),
                    python_reference=str(python_reference.resolve()),
                    source_archives=bundle['source_archives'].tolist(),
                    experiment_commit=str(bundle['experiment_commit']),
                    spacing_um=2, domain_xz_um=[0, 520, 0, 100],
                    euler_units='degrees', euler_convention='Bunge', symmetry='m-3m',
                    spatial_chart='MTEX x=physical x; MTEX y=physical z; z upward',
                    orientation_frame='Original production sample xyz, not rotated into spatial chart',
                    orientation_seed=1, euler_degrees=np.degrees(bank.euler_angles).tolist(),
                    sample_to_crystal_matrices=bank.orientation_matrices.tolist(),
                    fixture_count=int(fixture_grains.max()),
                    filtering='Existing Python selected IDs; >=4 cells, finite AR, minor>0; include map edges')
    (inputs / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'Exported three 13000-cell maps and connectivity fixture to {inputs}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-bundle', type=Path, required=True)
    parser.add_argument('--python-reference', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    run(args.input_bundle, args.python_reference, args.output_dir)
