"""Select thermal/event cases from the unchanged baseline, before AD/FD."""
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from fig2_collect_common import load_physics, parser, fixed_directions, write_json
from fig2_case_inputs import (N_STEPS, BLOCK_STEPS, EPSILON, semicircle_directions,
                             select_cases, save_fixture, load_fixture)


def main():
    cli = parser(__doc__)
    cli.add_argument('--reference-state', type=Path, required=True)
    args = cli.parse_args()
    args.output_dir = args.output_dir.resolve()
    args.reference_state = args.reference_state.resolve()
    with np.load(args.reference_state, allow_pickle=False) as reference:
        np.testing.assert_array_equal(reference['power_W'], np.full(134,150.,np.float32),
                                      err_msg='Reference must use exactly the diagnostic power input')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    protocol = dict(production_commit='0eae814db3faeea490a4376ce3c4ad75a6bd2715',
        epsilon=EPSILON, d_directions=fixed_directions(2, 6, 20260915).tolist(),
        e_directions=semicircle_directions().tolist(), d_sensitivity_ids=[1,4],
        e_sensitivity_ids=[1,9,16], roi_um=[[240,280],[80,120],[80,100]],
        e_input='log(mean/8 K), log(std/4 K)',
        e_projection='dot(cos(0.07*arange(eta.size))/sqrt(eta.size), eta_out-eta_out_at_x0)',
        selection='baseline forward only; sparse=min positive firing, competition=max positive blocking, boundary=min endpoint crossing margin; exclude prior windows and break ties by earliest step',
        boundary='valid, unresolved at window start, melted by end, cooling across window, negative crossing function at start; abs crossing function at end',
        status='protocol_frozen')
    output = args.output_dir/'fig2_case_protocol.json'
    write_json(output, protocol)
    problem, parameters, solver = load_physics(args)
    import jax
    import jax.numpy as jnp
    from src.pf.gaussian_nucleation.compact_sphere.stencil import build_compact_sphere_stencil
    from src.pf.gaussian_nucleation.compact_sphere.threshold import truncated_gaussian_undercooling
    forward = solver.make_hard_v2_backward_forward(problem, n_steps=N_STEPS, capacity=16,
        backward_kind='time_only', q_occ_max=.1, pf_integrator='custom_vjp',
        fixed_pf_parameters=parameters, remat_mode='three_level', remat_inner_steps=32,
        remat_chunks_per_block=64)
    power = jnp.full(134, 150., dtype=jnp.float32)
    xyz = np.asarray(problem['centroids'])*1000.
    roi = np.flatnonzero(np.all((xyz >= [240,80,80]) & (xyz <= [280,120,100]), axis=1))
    assert len(roi) > 0
    roi = jnp.asarray(roi)
    stencil = build_compact_sphere_stencil(problem['config'], problem['bank'], problem['sphere_config'])
    accepted = int(problem['bank'].accepted_count)
    sites = stencil.site_linear_indices[:accepted]
    critical = truncated_gaussian_undercooling(stencil.threshold_uniform[:accepted],
        parameters.mean_undercooling_K, parameters.std_undercooling_K)
    melting = jnp.float32(problem['config'].material.melting_temperature)
    holder = {}

    def profile_scan(step, initial, n_steps, **kwargs):
        def advance(state, index):
            updated = step(state, index)
            return updated, jnp.mean(updated[1][roi])
        def block(state, start):
            updated, means = jax.lax.scan(advance, state, start+jnp.arange(BLOCK_STEPS))
            qualified = ((~state[2].resolved) & stencil.site_valid[:accepted] &
                (updated[2].melt_peak_margin_K >= 0) & (updated[1][sites] < state[1][sites]) &
                (melting-state[1][sites]-critical < 0))
            margin = jnp.min(jnp.where(qualified, jnp.abs(melting-updated[1][sites]-critical), jnp.inf))
            count = jnp.sum(updated[2].fired & (~state[2].fired))
            blocked = jnp.sum(updated[3] & (~state[3]))
            return updated, (means, count, blocked, margin)
        edge = n_steps//BLOCK_STEPS*BLOCK_STEPS
        middle, (means, fired, blocked, margins) = jax.lax.scan(block, initial, jnp.arange(0, edge, BLOCK_STEPS))
        final, tail_means = jax.lax.scan(advance, middle, jnp.arange(edge, n_steps))
        holder['profile'] = (jnp.concatenate((jnp.mean(initial[1][roi])[None], means.reshape(-1), tail_means)),
                             fired, blocked, margins)
        return final

    def profile(p):
        result = forward(p, parameters)
        return result, holder['profile']
    with patch.object(solver, '_three_level_rematerialized_scan', profile_scan):
        compiled = jax.jit(profile).lower(power).compile()
    result, (means, fired, blocked, margins) = jax.device_get(compiled(power))
    assert result['finite'] and all(int(result[k]) == 0 for k in ['overflow_count','invalid_time_count','ordering_error_count'])
    with np.load(args.reference_state, allow_pickle=False) as reference:
        np.testing.assert_array_equal(result['state'].fired, reference['fired'])
        np.testing.assert_array_equal(result['blocked'], reference['blocked'])
        difference = np.abs(result['eta']-reference['eta'])
        original_limit = 1e-6+1e-5*np.abs(reference['eta'])
        relaxed = bool(np.any(difference > original_limit))
        parity = dict(max_absolute_error=float(difference.max()),
                      original_tolerance_violations=int(np.sum(difference > original_limit)),
                      relaxed=relaxed, rtol=1e-5, atol=3e-4 if relaxed else 1e-6,
                      fired_and_blocked_exact=True,
                      authorization='User allowed baseline tolerance relaxation; within-case AD hard-primal checks remain unchanged')
        protocol['profile_reference_comparison'] = parity
        write_json(output, protocol)
        np.testing.assert_allclose(result['eta'], reference['eta'], rtol=1e-5, atol=parity['atol'])
    windows = [dict(start=i*BLOCK_STEPS, fired=int(f), blocked=int(b),
                    boundary_margin_K=float(m) if np.isfinite(m) else None)
               for i,(f,b,m) in enumerate(zip(fired,blocked,margins))]
    thermal, events = select_cases(means, windows)
    protocol.update(thermal_steps=thermal, event_cases=events, windows=windows,
                    profile_forward_parity_passed=True, status='cases_frozen',
                    roi_cell_count=int(len(roi)))
    write_json(output, protocol)
    print(json.dumps(dict(event='cases_frozen', thermal=thermal, events=events)), flush=True)
    del result, compiled
    holder.clear()
    points = sorted(set([thermal['peak'], thermal['cooling']] +
                        [w['start']+offset for w in events.values() if w for offset in (0,BLOCK_STEPS)]))

    def capture_scan(step, initial, n_steps, **kwargs):
        state, previous = initial, 0
        saved = []
        for point in points:
            state, _ = jax.lax.scan(lambda carry,index:(step(carry,index),None), state,
                                    jnp.arange(previous, point, dtype=jnp.int32))
            saved.append(state)
            previous = point
        holder['saved'] = tuple(saved)
        return state
    def capture(p):
        result = forward(p, parameters)
        health = (result['finite'], result['overflow_count'],result['invalid_time_count'],result['ordering_error_count'])
        return holder['saved'], health
    with patch.object(solver, '_three_level_rematerialized_scan', capture_scan):
        compiled = jax.jit(capture).lower(power).compile()
    states, health = jax.device_get(compiled(power))
    assert health[0] and all(int(v) == 0 for v in health[1:])
    states = dict(zip(points,states))
    protocol['fixtures'] = {}
    for case, step in [('pf_evolved',thermal['peak']),('pf_multistep',thermal['cooling'])]:
        path = args.output_dir/(case+'.npz')
        fields = save_fixture(path, states[step], step)
        restored, _, restored_step = load_fixture(path, problem)
        assert restored_step == step
        for a,b in zip(jax.tree_util.tree_leaves(restored),jax.tree_util.tree_leaves(states[step])):
            np.testing.assert_array_equal(a,b)
        protocol['fixtures'][case] = dict(path=str(path), fields=fields)
    for case, window in events.items():
        if window is None:
            continue
        start = window['start']
        path = args.output_dir/('event_'+case+'.npz')
        fields = save_fixture(path, states[start], start, baseline_eta=states[start+BLOCK_STEPS][0])
        restored, baseline, restored_step = load_fixture(path, problem)
        assert restored_step == start
        for a,b in zip(jax.tree_util.tree_leaves(restored),jax.tree_util.tree_leaves(states[start])):
            np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(baseline, states[start+BLOCK_STEPS][0])
        protocol['fixtures'][case] = dict(path=str(path), fields=fields)
    protocol['status'] = 'complete'
    write_json(output, protocol)
    print(json.dumps(dict(event='fixtures_complete', cases=list(protocol['fixtures']))), flush=True)


if __name__ == '__main__':
    main()
