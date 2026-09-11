"""One fresh u25 BQNLS step, followed by forward-only direction probes."""
import argparse
from pathlib import Path

import numpy as np

from mirror_d1_evaluator import write_csv, write_json
from run_mirror_history_diagnostic import build_plateau_evaluator
from run_mirror_tao_diagnostic import solve_tao


def cosine(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    denominator = np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/denominator) if denominator else None


def direction_metrics(name, delta, gradient):
    d, g = delta.astype(np.float64), gradient.astype(np.float64)
    return dict(direction=name, norm=float(np.linalg.norm(d)), g_dot_d=float(g@d),
                cosine_negative_gradient=cosine(-g, d))


def trial_rows(events, points, q0, raw0):
    rows = []
    trial_ids = {}
    for event in events:
        q = points[event['point_id']]['q']
        base = np.array_equal(q, q0)
        if not base and event['point_id'] not in trial_ids:
            trial_ids[event['point_id']] = len(trial_ids)+1
        row = dict(trial=0 if base else trial_ids[event['point_id']], base=base, request=event['request'],
            kind=event['kind'], cache_hit=event['cache_hit'],
            step_norm=float(np.linalg.norm(q.astype(np.float64)-q0)),
            raw_wd=event['raw_wd'], delta_wd=event['raw_wd']-raw0,
            finite=bool(np.isfinite(event['raw_wd'])), q_min=float(q.min()),
            q_max=float(q.max()), lower_dofs=int(np.sum(q == 0)),
            upper_dofs=int(np.sum(q == 1)), changed_dofs=int(np.sum(q != q0)))
        row.update({f'q_{i:03d}':float(v) for i,v in enumerate(q)})
        rows.append(row)
    return rows


def probe_point(q, delta, beta):
    # Host interpolation in double precision preserves both FP32 endpoints.
    # Every actual model input is still FP32, with exact-q32 cache matching.
    return np.clip(q.astype(np.float64)+beta*delta, 0., 1.).astype(np.float32)


def diagnose(e, q26, archived_raw26):
    q25 = e.points[0]['q'].copy()
    g25 = e.points[0]['gradient'].copy()
    raw25 = e.points[0]['raw_wd']
    summary, models = solve_tao(e, max_updates=1, lmvm_history_size=1)
    assert len(models) <= 2
    native_f, native_g = e.f_count, e.g_count
    native_events = list(e.events)
    rows = trial_rows(native_events, e.points, q25, raw25)
    write_csv(e.output/'native_trials.csv', rows)
    first = next(event for event in native_events
                 if not np.array_equal(e.points[event['point_id']]['q'], q25))
    fresh = e.points[first['point_id']]['q'].astype(np.float64)-q25
    original = q26.astype(np.float64)-q25
    metrics = [direction_metrics('fresh', fresh, g25),
               direction_metrics('original', original, g25)]
    write_csv(e.output/'directions.csv', metrics)

    # Explicit replay of the archived base is required: bypass only its saved
    # value, and count this one F separately. Do not change TAO's canonical cache.
    print('Replaying q25 with one additional forward (no gradient)', flush=True)
    replay_value25, replay_raw25 = e.forward(q25)
    e.value(q26)
    replay_raw26 = e.find(q26)[1]['raw_wd']
    replay = [dict(state='u25', archived_raw_wd=raw25, raw_wd=replay_raw25,
                   difference=replay_raw25-raw25),
              dict(state='u26', archived_raw_wd=archived_raw26, raw_wd=replay_raw26,
                   difference=replay_raw26-archived_raw26)]
    write_csv(e.output/'replay.csv', replay)
    probes = []
    for name, delta in [('fresh', fresh), ('original', original)]:
        for beta in (.25, .5, 1.):
            q = probe_point(q25, delta, beta)
            before = e.f_count
            if np.array_equal(q, q25):
                raw = replay_raw25
            else:
                e.value(q)
                raw = e.find(q)[1]['raw_wd']
            probes.append(dict(direction=name, beta=beta, raw_wd=raw,
                delta_wd=raw-replay_raw25, finite=bool(np.isfinite(raw)),
                new_F=e.f_count-before, step_norm=float(np.linalg.norm(q.astype(np.float64)-q25))))
            write_csv(e.output/'probes.csv', probes)
    assert e.g_count == native_g  # Replay and probes never call G.
    np.savez_compressed(e.output/'checkpoints/directions.npz', q25=q25, q26=q26,
                        gradient25=g25, delta_fresh=fresh, delta_original=original)
    result = dict(native_stop=summary['native'], model_updates=len(models)-1,
        native_F=native_f, native_G=native_g, total_F=e.f_count+1, total_G=e.g_count,
        additional_replay_and_probe_F=e.f_count+1-native_f,
        explicit_base_replay_F=1, cache_hits=e.cache_hits,
        gradient_units='normalized WD per q', delta_wd_reference=replay_raw25,
        archived_base_raw_wd=raw25, replay=replay, directions=metrics, probes=probes,
        cosine_fresh_original=cosine(fresh, original),
        base_lower_dofs=int(np.sum(q25 == 0)), base_upper_dofs=int(np.sum(q25 == 1)),
        first_trial_changed_dofs=int(np.sum(fresh != 0)),
        raw_unprojected_direction='not exposed by the existing driver', thermal_only=0)
    write_json(e.output/'diagnostic.json', result)
    write_json(e.output/'complete.json', dict(stop_reason=summary['native']['reason_name'],
                                             total_F=e.f_count+1, total_G=e.g_count))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source-run', 'plateau-state', 'next-state', 'output-dir'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--experiment-commit', required=True)
    a = p.parse_args()
    a.history_size = 1
    with np.load(a.next_state, allow_pickle=False) as saved:
        q26 = saved['q'].copy()
        raw26 = float(saved['wd_raw'])
        assert int(saved['update']) == 26
        assert q26.shape == (100,) and q26.dtype == np.float32
        assert np.isfinite(q26).all() and np.all((q26 >= 0) & (q26 <= 1))
    e = build_plateau_evaluator(a)
    e.metadata.update(task='mirror_u25_first_step', next_checkpoint=str(a.next_state))
    diagnose(e, q26, raw26)


if __name__ == '__main__':
    main()
