"""Check one-step stopping, native failure, and forward-probe cache accounting."""
import contextlib
import io
import tempfile
from pathlib import Path

import numpy as np

from mirror_d1_evaluator import Evaluator
from run_mirror_first_step_diagnostic import diagnose


def check(accept):
    q = np.array([.5], np.float32)
    calls = dict(F=0, G=0)

    def value(x):
        return float(np.sum((x-.1)**2)) if accept else (1. if np.array_equal(x, q) else 2.)

    def forward(x):
        calls['F'] += 1
        return value(x), value(x)

    def gradient(x):
        calls['G'] += 1
        return value(x), value(x), 2*(x-.1) if accept else np.ones_like(x)

    g = 2*(q-.1) if accept else np.ones_like(q)
    with tempfile.TemporaryDirectory() as folder:
        e = Evaluator(forward, gradient, q, value(q), value(q), g,
                      output=Path(folder), max_f=None, max_g=None)
        q26 = np.array([.4], np.float32)
        result = diagnose(e, q26, value(q26))
        assert result['model_updates'] == int(accept)
        assert result['total_F'] == calls['F']
        assert result['total_G'] == calls['G'] == int(accept)
        assert result['native_G'] == int(accept)
        assert next(p for p in result['probes'] if p['direction']=='fresh'
                    and p['beta']==1.)['new_F'] == 0
        assert result['replay'][0]['difference'] == 0
        with np.load(Path(folder)/'checkpoints/current.npz', allow_pickle=False) as saved:
            assert saved['q'].dtype == np.float32
            assert saved['gradient'].dtype == np.float32
            if not accept:
                np.testing.assert_array_equal(saved['q'], q)
                np.testing.assert_array_equal(saved['gradient'], g)
        if not accept:
            assert result['native_stop']['reason_name']=='DIVERGED_LS_FAILURE'


if __name__ == '__main__':
    for accept in (True, False):
        captured = io.StringIO()
        try:
            with contextlib.redirect_stdout(captured):
                check(accept)
        except Exception:
            print(captured.getvalue())
            raise
        print('PASS', 'first accepted update' if accept else 'native failure and preserved state')
