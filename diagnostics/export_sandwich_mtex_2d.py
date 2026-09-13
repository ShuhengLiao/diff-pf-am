"""Export Sandwich's frozen full-donor morphology sample for MTEX.

Target shapes are fitted on full native donors, then pooled using the existing
centroid ownership. Construction clipping is a display operation only.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from diagnostics.export_recover_mtex_2d import export_map
from src.pf.orientations import build_orientation_bank


def run(python_reference, output_dir):
    with np.load(python_reference, allow_pickle=False) as data:
        ref = dict(data)
    with np.load(str(ref['reference']), allow_pickle=False) as data:
        texture = dict(data)
    with np.load(str(ref['input_bundle']), allow_pickle=False) as data:
        bundle = dict(data)
    states = ['Target', 'u0', 'u97']
    np.testing.assert_array_equal(ref['states'], states)
    np.testing.assert_array_equal(ref['spacing_zx_um'], [2, 2])
    np.testing.assert_array_equal(ref['domain_xz_um'], [0, 520, 0, 100])
    np.testing.assert_allclose(texture['scale_factors_xz'], 1)
    np.testing.assert_array_equal(texture['segment_boundaries_px'], [0,166,351,521])
    bank = build_orientation_bank(20, seed=1)
    np.testing.assert_allclose(bundle['euler_angles_rad'], bank.euler_angles)
    for colors in bundle['orientation_colors']:
        np.testing.assert_allclose(colors, bank.ipf_z_colors, atol=1e-6)
    shifts = texture['translations_xz_px'][:,0] - texture['donor_observation_extent_xz_um'][0]
    cuts = [0,166,351,520]
    if output_dir.exists():
        raise FileExistsError(output_dir)
    inputs = output_dir / 'input'
    inputs.mkdir(parents=True)
    names = ['mild_cosine', 'central_pulse', 'constant_300', 'u0', 'u97']
    sources, rows = [], []
    for i, source in enumerate(names):
        state = 'Target' if i < 3 else source
        role = list(bundle['roles']).index(source)
        filename = f'{source}_mtex.csv'
        grains = export_map(inputs / filename, bundle['labels_xz'][role], bank)
        owned_source = ref[f'{state}_source'] == source
        ids = ref[f'{state}_grain_id'][owned_source]
        source_ids = ref[f'{state}_source_grain_id'][owned_source]
        np.testing.assert_array_equal(source_ids, np.arange(1, grains.max()+1))
        offset = int(ids[0]-source_ids[0])
        np.testing.assert_array_equal(ids-source_ids, offset)
        expected_map = ref['donor_grain_labels'][i] if i < 3 else ref['grain_labels'][i-2]
        np.testing.assert_array_equal(grains+offset, expected_map)
        selected = ref[f'{state}_selected'][owned_source]
        sources.append(dict(name=source, state=state, input_file=filename,
                            grain_id_offset=offset, x_shift_um=float(shifts[i]) if i<3 else 0.,
                            display_x_min_um=cuts[i] if i<3 else 0,
                            display_x_max_um=cuts[i+1] if i<3 else 520,
                            component_count=int(grains.max()), selected_count=int(selected.sum()),
                            source_archive=str(bundle['source_archives'][role])))
        for j, index in enumerate(np.flatnonzero(owned_source)):
            rows.append(dict(state=state, source=source, grain_id=int(ids[j]),
                             selected=int(selected[j]),
                             touches_outer_boundary=int(ref[f'{state}_touches_outer_boundary'][index]),
                             cell_count=int(np.count_nonzero(grains==source_ids[j])),
                             python_ar=float(ref[f'{state}_aspect_ratio'][index]),
                             python_area_um2=float(ref[f'{state}_area_um2'][index]),
                             python_diameter_um=float(ref[f'{state}_equivalent_diameter_um'][index])))
    assert [sum(r['selected'] for r in rows if r['state']==state) for state in states] == [331,431,433]
    with (inputs/'python_reference.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    fixture = np.zeros((12,18), dtype=int)
    fixture[1:3,1:8] = 1; fixture[4:11,12:14] = 1
    fixture[0,16] = fixture[1,17] = 2
    fixture_grains = export_map(inputs/'fixture_mtex.csv', fixture, bank)
    metadata = dict(schema_version=1, case='sandwich', states=states, sources=sources,
                    expected_selected_counts=[331,431,433],
                    source_bundle=str(Path(str(ref['input_bundle'])).resolve()),
                    python_reference=str(python_reference.resolve()),
                    construction_reference=str(ref['reference']),
                    candidate_commit=str(bundle['candidate_commit']), donor_commit=str(bundle['donor_commit']),
                    spacing_um=2, domain_xz_um=[0,520,0,100],
                    euler_units='degrees', euler_convention='Bunge', symmetry='m-3m',
                    spatial_chart='MTEX x=physical x; MTEX y=physical z; z upward',
                    orientation_frame='Original production specimen xyz; no Euler rotation into spatial chart',
                    orientation_seed=1, euler_degrees=np.degrees(bank.euler_angles).tolist(),
                    sample_to_crystal_matrices=bank.orientation_matrices.tolist(),
                    fixture_count=int(fixture_grains.max()),
                    target_definition=str(ref['target_definition']),
                    filtering=str(ref['filtering']),
                    display='Donor geometry translated and clipped to frozen segments; shape measurements remain full-donor')
    (inputs/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print('Sources:', sources)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--python-reference', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    run(args.python_reference, args.output_dir)
