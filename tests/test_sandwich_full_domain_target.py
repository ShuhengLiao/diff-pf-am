"""Pixel preservation and rejection checks; no PF, WD, or differentiation."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest


spec = importlib.util.spec_from_file_location('sandwich_target_builder',
    Path(__file__).parents[1]/'src/pf/tasks/stochastic_gradient/polish_sandwich_seams_2um.py')
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


@pytest.fixture
def inputs():
    rng = np.random.default_rng(7)
    donors = {}
    for name in builder.DONORS:
        donors[f'{name}_boundary'] = rng.random((101,499), dtype=np.float32)
        donors[f'{name}_morphology_rgb'] = rng.random((101,499,3), dtype=np.float32)
        donors[f'{name}_source_archive'] = np.asarray(f'{name}.npz')
    old = dict(source_windows_xz_px=np.array([[74,232,0,100],[50,235,0,100],[227,383,0,100]]),
        segment_boundaries_px=np.array([0,158,343,499]), boundary_extent_xz_um=np.array([8,506,0,100]),
        scale_factors_xz=np.ones((3,2)), translations_xz_px=np.array([[-74,0],[108,0],[116,0]]),
        donor_names=np.array(builder.DONORS), source_archives=np.array([f'{n}.npz' for n in builder.DONORS]),
        target_locked=np.bool_(True), feather_width_px=np.int32(4), boundary_beta=np.float32(10),
        provenance_json=np.asarray('{}'))
    for field, source in [('hard_boundary','boundary'),('morphology_rgb_hard','morphology_rgb')]:
        old[field] = np.concatenate([donors[f'{n}_{source}'][:,a:b] for n,(a,b) in
            zip(builder.DONORS,[(74,232),(50,235),(227,383)],strict=True)],axis=1)
    # Deliberately distinct feathered pixels prove the old target is not regenerated.
    old['boundary'] = old['hard_boundary'].copy()
    old['morphology_rgb_feathered'] = old['morphology_rgb_hard'].copy()
    for seam in (158,343):
        old['boundary'][:,seam-2:seam+2] = .123
        old['morphology_rgb_feathered'][:,seam-2:seam+2] = .456
    return old, donors


def test_extension_preserves_every_central_and_source_pixel(inputs):
    old, donors = inputs
    before = {k:v.copy() for k,v in old.items()}
    full = builder.extend_full_domain(old, donors)
    for field in builder.IMAGE_FIELDS:
        source = 'morphology_rgb' if field.startswith('morphology') else 'boundary'
        assert full[field].shape[1] == 521 and full[field].dtype == np.float32
        np.testing.assert_array_equal(full[field][:,8:507], old[field])
        np.testing.assert_array_equal(full[field][:,:8], donors[f'mild_cosine_{source}'][:,66:74])
        np.testing.assert_array_equal(full[field][:,507:], donors[f'constant_300_{source}'][:,383:397])
    for key in old:
        np.testing.assert_array_equal(old[key], before[key])
    np.testing.assert_array_equal(full['segment_boundaries_px'][1:-1], old['segment_boundaries_px'][1:-1]+8)
    np.testing.assert_array_equal(full['boundary_extent_xz_um'], [0,520,0,100])


@pytest.mark.parametrize('problem', ['mapping', 'source', 'missing_pixels', 'different_raster'])
def test_incompatible_source_is_rejected(inputs, problem):
    old, donors = inputs
    if problem == 'mapping':
        old['source_windows_xz_px'][0,0] = 73
    elif problem == 'source':
        donors['mild_cosine_source_archive'] = np.asarray('different.npz')
    elif problem == 'missing_pixels':
        donors['constant_300_boundary'] = donors['constant_300_boundary'][:,:390]
    else:
        donors['mild_cosine_boundary'][0,74] += 1
    with pytest.raises((ValueError, AssertionError)):
        builder.extend_full_domain(old, donors)
