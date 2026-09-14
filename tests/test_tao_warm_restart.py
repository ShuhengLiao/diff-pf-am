"""Accepted-state restart preserves the original objective scale and controls."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

TASKS = Path(__file__).parents[1]/'src/pf/tasks/stochastic_gradient'
sys.path.insert(0, str(TASKS))
from run_full_domain_tao import configure_normalization, read_restart_state


def test_restart_roundtrip_keeps_q_gradient_and_original_wd0(tmp_path):
    from types import SimpleNamespace
    wd0, raw = 18.350147247314453, np.float32(13.994569778442383)
    q = np.linspace(0, 1, 100, dtype=np.float32)
    gradient = np.linspace(-.2, .4, 100, dtype=np.float32)
    state_path, norm_path = tmp_path/'u22.npz', tmp_path/'normalization.json'
    fields = dict(q=q, gradient_q=gradient, wd_raw=raw, wd_normalized=np.float32(raw/wd0),
                  update=np.int32(22), schema_version=np.int32(1), finite=np.bool_(True),
                  overflow_count=np.int32(0), invalid_time_count=np.int32(0), ordering_error_count=np.int32(0))
    np.savez_compressed(state_path, **fields)
    norm_path.write_text(json.dumps(dict(WD0_full=wd0, normalization_freeze_count=1)))
    saved, norm = read_restart_state(state_path, norm_path)
    np.testing.assert_array_equal(saved['q'], q)
    np.testing.assert_array_equal(saved['gradient_q'], gradient)
    assert saved['q'].dtype == saved['gradient_q'].dtype == np.float32
    visual = SimpleNamespace(scales=None, freeze_count=0)
    visual.freeze_scales = lambda v: setattr(visual, 'scales', v)
    configure_normalization(visual, norm['WD0_full'], False)
    assert visual.freeze_count == 1 and visual.scales['wd0'] == wd0
    assert float(saved['wd_normalized']) == pytest.approx(.7626407146453857)
    np.savez_compressed(state_path, **dict(fields, invalid_time_count=np.int32(1)))
    with pytest.raises(AssertionError, match='invalid_time_count'):
        read_restart_state(state_path, norm_path)


def test_restart_launcher_uses_q22_original_normalization_and_50_new_updates(tmp_path):
    root, source = tmp_path/'restart', tmp_path/'original'
    (root/'code').mkdir(parents=True)
    (source/'target').mkdir(parents=True)
    (source/'output/numpy').mkdir(parents=True)
    target = source/'target/reachable_sandwich_target.npz'
    state = source/'output/numpy/u22.npz'
    norm = source/'output/normalization.json'
    for p in (target, state, norm):
        p.touch()
    (root/'code/launch_full_domain_tao.sh').write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    result = subprocess.run(['bash', str(TASKS/'launch_reachable_sandwich_u22_restart_50iter.sh'),
        str(root), str(source), 'python', 'commit', 'petsc', 'runtime', 'torch', '0'],
        check=True, text=True, capture_output=True)
    assert result.stdout.splitlines() == [str(root), str(root/'baseline'), 'python', 'commit',
        'sandwich', 'petsc', 'runtime', 'torch', '0', '50', '', str(target), str(state), str(norm)]
