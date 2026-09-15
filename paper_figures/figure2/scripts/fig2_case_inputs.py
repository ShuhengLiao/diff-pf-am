"""Frozen case selection and dtype-preserving fixture I/O for panels d/e."""
from pathlib import Path
import numpy as np

N_STEPS = 14167
BLOCK_STEPS = 32
EPSILON = .003
FIELDS = ('eta', 'temperature', 'melt_peak_margin_K', 'resolved', 'fired', 'blocked',
          'exact_opportunity_count', 'guard_only_opportunity_count', 'overflow_count',
          'invalid_time_count', 'ordering_error_count', 'maximum_opportunities')


def semicircle_directions():
    angles = np.arange(16)*np.pi/16
    directions = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    directions[0] = (1., 0.)
    directions[8] = (0., 1.)
    return directions


def select_cases(temperature_mean, windows):
    t = np.asarray(temperature_mean)
    limit = len(t)-1-BLOCK_STEPS
    peak = int(np.argmax(t[1:limit+1]))+1
    heating = int(np.argmax(np.diff(t)[:peak]))+1
    following = np.diff(t)[peak:limit]
    assert len(following) and np.max(np.diff(t)[:peak]) > 0 and np.min(following) < 0
    cooling = peak+int(np.argmin(following))+1
    selected, excluded = {}, {3328}
    for case in ('sparse', 'competition', 'boundary'):
        candidates = [w for w in windows if w['start'] not in excluded]
        if case == 'sparse':
            candidates = [w for w in candidates if w['fired'] > 0]
            key = lambda w: (w['fired'], w['start'])
        elif case == 'competition':
            candidates = [w for w in candidates if w['blocked'] > 0]
            key = lambda w: (-w['blocked'], w['start'])
        else:
            candidates = [w for w in candidates if w['boundary_margin_K'] is not None]
            key = lambda w: (w['boundary_margin_K'], w['start'])
        if candidates:
            choice = min(candidates, key=key)
            selected[case] = choice
            excluded.add(choice['start'])
        else:
            selected[case] = None
    return dict(heating=heating, peak=peak, cooling=cooling), selected


def save_fixture(path, incoming, step, *, baseline_eta=None):
    import jax
    leaves = jax.tree_util.tree_leaves(incoming)
    assert len(leaves) == len(FIELDS)
    values = {name:np.asarray(value) for name,value in zip(FIELDS, leaves)}
    values.update(schema_version=np.asarray(2, np.int32), step=np.asarray(step, np.int32))
    if baseline_eta is not None:
        values['baseline_eta'] = np.asarray(baseline_eta)
    assert not Path(path).exists()
    np.savez_compressed(path, **values)
    return {k:dict(shape=list(v.shape), dtype=str(v.dtype)) for k,v in values.items()}


def load_fixture(path, problem):
    import jax.numpy as jnp
    from src.pf.gaussian_nucleation.hard_v2.state import HardNucleationState
    with np.load(path, allow_pickle=False) as archive:
        values = {k:archive[k] for k in archive.files}
    assert int(values['schema_version']) == 2
    cells, orientations = np.shape(problem['initial_eta'])
    accepted = int(problem['bank'].accepted_count)
    shapes = [(cells, orientations), (cells,)] + [(accepted,)]*4 + [()]*6
    dtypes = [np.float32]*3 + [np.bool_]*3 + [np.int32]*6
    for name, shape, dtype in zip(FIELDS, shapes, dtypes):
        assert values[name].shape == shape and values[name].dtype == dtype, name
    leaves = [jnp.asarray(values[name]) for name in FIELDS]
    state = HardNucleationState(*leaves[2:5])
    incoming = (leaves[0], leaves[1], state, *leaves[5:])
    baseline = values.get('baseline_eta')
    if baseline is not None:
        assert baseline.shape == (cells, orientations) and baseline.dtype == np.float32
    return incoming, baseline, int(values['step'])
