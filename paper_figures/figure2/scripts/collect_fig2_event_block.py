"""Full hard-event block FD versus the unchanged production time-only VJP."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fig2_collect_common import (derivative_metrics, fixed_directions,
                                load_physics, parser, write_csv, write_json)

BLOCK_STEPS = 32
PRODUCTION_STEPS = 14167
EPSILON = .003
SEED = 20260915


def topology_record(aux):
    fired, blocked, eligible, times, maximum_difference, health, queue = aux
    assert np.all(np.asarray(health) == 0), f"Invalid hard-event forward: {health}"
    fired, blocked = np.asarray(fired, bool), np.asarray(blocked, bool)
    times = np.asarray(times)
    ids = np.flatnonzero((times >= 0) & fired)
    order = ids[np.lexsort((ids, times[ids]))].tolist()
    processing_order = [(step, int(event)) for step, events in enumerate(np.asarray(queue))
                        for event in events if event >= 0]
    return dict(fired=fired, blocked=blocked, eligible=np.asarray(eligible, bool),
                processing_order=processing_order,
                times=times, firing_order=order, max_eta_difference=float(maximum_difference))


def changes(base, point):
    common = set(base["firing_order"]) & set(point["firing_order"])
    base_order = [i for i in base["firing_order"] if i in common]
    point_order = [i for i in point["firing_order"] if i in common]
    eligibility = base["eligible"] != point["eligible"]
    return dict(
        fired_changed_ids=np.flatnonzero(base["fired"] != point["fired"]).tolist(),
        blocked_changed_ids=np.flatnonzero(base["blocked"] != point["blocked"]).tolist(),
        eligibility_changed_ids=np.flatnonzero(np.any(eligibility, axis=0)).tolist(),
        eligibility_changed_count=int(eligibility.sum()),
        common_fired_order_changed=base_order != point_order,
        processing_order_changed=base["processing_order"] != point["processing_order"],
        processing_order=point["processing_order"],
        firing_order=point["firing_order"])


def switched(record):
    return bool(record["fired_changed_ids"] or record["blocked_changed_ids"] or
                record["eligibility_changed_count"] or record["common_fired_order_changed"] or
                record["processing_order_changed"])


def main():
    cli = parser(__doc__)
    cli.add_argument("--protocol", type=Path)
    cli.add_argument("--case", choices=("dense", "sparse", "competition", "boundary"), default="dense")
    args = cli.parse_args()
    protocol = json.loads(args.protocol.resolve().read_text()) if args.protocol else None
    if protocol is not None:
        assert protocol["status"] == "complete" and args.case != "dense"
        assert protocol["event_cases"][args.case] is not None
    else:
        assert args.case == "dense"
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    directions = (np.asarray(protocol["e_directions"]) if protocol else fixed_directions(2, 12, SEED))
    sensitivity_ids = protocol["e_sensitivity_ids"] if protocol else list(range(1, 13))
    metadata = dict(
        case_id=args.case, seed=None if protocol else SEED,
        directions=directions.tolist(), epsilon=EPSILON,
        sensitivity_direction_ids=sensitivity_ids,
        fd_steps=[EPSILON/2, EPSILON, 2*EPSILON],
        input_parameterization="x=(log(mean_undercooling/8 K), log(std_undercooling/4 K))",
        scalar_projection="dot(cos(0.07*arange(eta.size))/sqrt(eta.size), eta_out-eta_out_at_x0)",
        window_selection="earliest aligned 32-step window maximizing baseline newly-fired event count; selected from forward only, before AD/FD",
        backward="production time_only: no fire-decision tangent; ordinary event-time AD",
        fixed="incoming full PF and hard state, temperature/power background, bank and random draws; no frozen list of events inside the window",
        precision="float32", production_steps=PRODUCTION_STEPS,
        metric_note="cosine compares sampled FD and AD directional-derivative vectors in the two-parameter space")
    meta_path = args.output_dir / "fig2e_event_metadata.json"
    write_json(meta_path, metadata)  # Freeze protocol before computing any derivative.
    problem, parameters, solver = load_physics(args)
    metadata["production_commit"] = json.loads(
        (args.frozen / "output/reports/config.json").read_text())["production_commit"]
    metadata["frozen_inputs"] = str(args.frozen / "inputs")
    import jax
    import jax.numpy as jnp
    from src.pf.gaussian_nucleation.compact_sphere.stencil import build_compact_sphere_stencil
    from src.pf.gaussian_nucleation.compact_sphere.threshold import truncated_gaussian_undercooling
    from src.pf.gaussian_nucleation.hard_v2.event import exact_crossing, exact_crossing_fraction

    common = dict(n_steps=PRODUCTION_STEPS, capacity=16, backward_kind="time_only",
                  q_occ_max=.1, pf_integrator="custom_vjp", fixed_pf_parameters=parameters,
                  remat_mode="three_level", remat_inner_steps=32, remat_chunks_per_block=64)
    normal_forward = solver.make_hard_v2_backward_forward(problem, **common)
    off_forward = solver.make_hard_v2_backward_forward(problem, timing_diagnostic=True, **common)
    power = jnp.full(134, 150., dtype=jnp.float32)
    holder = {}

    if protocol is not None:
        from fig2_case_inputs import load_fixture
        fixture_path = Path(protocol["fixtures"][args.case]["path"])
        incoming, baseline_eta, start = load_fixture(fixture_path, problem)
        assert baseline_eta is not None
        baseline_eta = jnp.asarray(baseline_eta)
        window = protocol["event_cases"][args.case]
        assert start == window["start"]
        metadata.update(block_start_step=start, block_end_step=start+BLOCK_STEPS,
                        baseline_window_fired_count=window["fired"],
                        baseline_window_blocked_count=window["blocked"],
                        window_selection=protocol["selection"],
                        remote_fixture=str(fixture_path),
                        fixture_fields=protocol["fixtures"][args.case]["fields"])
        write_json(meta_path, metadata)
    else:
        def count_scan(step, initial, n_steps, **kwargs):
            def advance(state, index):
                updated = step(state, index)
                count = jnp.sum(updated[2].fired & (~state[2].fired), dtype=jnp.int32)
                return updated, count
            final, counts = jax.lax.scan(advance, initial, jnp.arange(n_steps, dtype=jnp.int32))
            holder["counts"] = counts
            return final

        def timeline(p):
            result = normal_forward(p, parameters)
            return holder["counts"], result["overflow_count"], result["invalid_time_count"], result["ordering_error_count"]

        with patch.object(solver, "_three_level_rematerialized_scan", count_scan):
            compiled_timeline = jax.jit(timeline).lower(power).compile()
        counts, overflow, invalid, ordering = jax.device_get(compiled_timeline(power))
        assert overflow == invalid == ordering == 0
        holder.clear()
        windows = np.asarray(counts[:len(counts)//BLOCK_STEPS*BLOCK_STEPS]).reshape(-1, BLOCK_STEPS).sum(axis=1)
        start = int(np.argmax(windows))*BLOCK_STEPS
        assert int(windows.max()) > 0, "No fired event exists in the fixed baseline"
        metadata.update(block_start_step=start, block_end_step=start+BLOCK_STEPS,
                        baseline_window_fired_count=int(windows.max()),
                        baseline_total_fired_count=int(np.sum(counts)))
        write_json(meta_path, metadata)
        print(json.dumps(dict(event="event_window_frozen", start=start, fired=int(windows.max()))), flush=True)
        del compiled_timeline

        def capture_scan(step, initial, n_steps, **kwargs):
            def advance(state, index):
                return step(state, index), None
            incoming, _ = jax.lax.scan(advance, initial, jnp.arange(start, dtype=jnp.int32))
            final, _ = jax.lax.scan(advance, incoming, jnp.arange(start, start+BLOCK_STEPS, dtype=jnp.int32))
            holder["incoming"] = incoming
            return final

        def capture(p):
            result = normal_forward(p, parameters)
            return holder["incoming"], result["eta"]

        with patch.object(solver, "_three_level_rematerialized_scan", capture_scan):
            compiled_capture = jax.jit(capture).lower(power).compile()
        incoming, baseline_eta = jax.block_until_ready(compiled_capture(power))
        holder.clear()
        del compiled_capture
        leaves = jax.tree_util.tree_leaves(incoming)
        fixture = {f"incoming_{i:02d}":np.asarray(v) for i,v in enumerate(leaves)}
        fixture.update(baseline_outgoing_eta=np.asarray(baseline_eta), schema_version=np.asarray(1, np.int32),
                       state_roles=np.asarray(["incoming", "baseline_outgoing"]),
                       shape_zyx=np.asarray(problem["shape_zyx"], np.int32),
                       directions=directions, epsilon=np.asarray(EPSILON))
        fixture_path = args.output_dir / "event_block_fixture.npz"
        np.savez_compressed(fixture_path, **fixture)
        metadata["remote_fixture"] = str(fixture_path)
        metadata["fixture_fields"] = {k:dict(shape=list(v.shape), dtype=str(v.dtype)) for k,v in fixture.items()}
        del fixture
    stencil = build_compact_sphere_stencil(problem["config"], problem["bank"], problem["sphere_config"])
    accepted = int(problem["bank"].accepted_count)
    sites = stencil.site_linear_indices[:accepted]
    weight = jnp.cos(jnp.float32(.07)*jnp.arange(baseline_eta.size, dtype=jnp.float32)).reshape(baseline_eta.shape)/np.sqrt(baseline_eta.size)
    melting = jnp.float32(problem["config"].material.melting_temperature)
    liquidus = jnp.float32(problem["config"].nucleation.liquidus_temperature)
    zero = jnp.zeros(2, dtype=jnp.float32)

    def make_objective(disable_timing):
        def objective(x):
            active_parameters = parameters._replace(mean_undercooling_K=8.*jnp.exp(x[0]),
                                                     std_undercooling_K=4.*jnp.exp(x[1]))
            critical = truncated_gaussian_undercooling(stencil.threshold_uniform[:accepted],
                       active_parameters.mean_undercooling_K, active_parameters.std_undercooling_K)
            observed = {}

            def local_scan(step, initial_unused, n_steps_unused, **kwargs):
                def advance(state, index):
                    updated = step(state, index)
                    g0 = melting-state[1][sites]-critical
                    g1 = melting-updated[1][sites]-critical
                    peak = jnp.maximum(state[2].melt_peak_margin_K, updated[1][sites]-liquidus)
                    eligible = (~state[2].resolved) & stencil.site_valid[:accepted] & (peak >= 0) & exact_crossing(g0, g1)
                    # Mirror the production queue, including guard-only candidates.
                    potential = ((~state[2].resolved) & stencil.site_valid[:accepted] &
                                 (peak >= -1.) & (g0 < 1.) & (g1 >= -1.) & (g1-g0 > -2.))
                    crossing = exact_crossing(g0, g1)
                    exact_tau = exact_crossing_fraction(g0, jnp.where(crossing, g1, g0+1.))
                    anchor = jnp.where(crossing, exact_tau, jax.vmap(solver._guard_tau_anchor)(g0, g1))
                    ids = jnp.arange(accepted, dtype=jnp.int32)
                    _, _, sorted_ids = jax.lax.sort(
                        ((~potential).astype(jnp.int32), jnp.where(potential, anchor, 2.), ids),
                        num_keys=3, is_stable=True)
                    queue = jnp.where(jnp.arange(16) < jnp.sum(potential), sorted_ids[:16], -1)
                    resolved = updated[2].resolved & (~state[2].resolved)
                    denominator = jnp.where(g1 != g0, g1-g0, jnp.ones_like(g0))
                    event_time = jnp.where(resolved, index-g0/denominator, -jnp.ones_like(g0))
                    return updated, (eligible, event_time, queue)
                final, (eligible, times, queue) = jax.lax.scan(jax.checkpoint(advance), incoming,
                    jnp.arange(start, start+BLOCK_STEPS, dtype=jnp.int32))
                observed["eligible"] = eligible
                observed["times"] = jnp.max(times, axis=0)
                observed["queue"] = queue
                return final

            with patch.object(solver, "_three_level_rematerialized_scan", local_scan):
                result = (off_forward(power, active_parameters, jnp.zeros(accepted, dtype=jnp.float32))
                          if disable_timing else normal_forward(power, active_parameters))
            difference = result["eta"]-baseline_eta
            loss = jnp.sum(weight*difference)
            health = jnp.stack((result["overflow_count"], result["invalid_time_count"],
                                result["ordering_error_count"], (~result["finite"]).astype(jnp.int32)))
            aux = (result["state"].fired, result["blocked"], observed["eligible"],
                   observed["times"], jnp.max(jnp.abs(difference)), health, observed["queue"])
            return loss, aux
        return objective

    objective = make_objective(False)
    forward = jax.jit(objective).lower(zero).compile()
    adjoint = jax.jit(jax.value_and_grad(objective, has_aux=True)).lower(zero).compile()
    (ad_value, ad_aux), gradient = jax.device_get(adjoint(zero))
    base_value, base_aux = jax.device_get(forward(zero))
    base = topology_record(base_aux)
    assert np.isfinite(gradient).all() and base["max_eta_difference"] <= 1e-6
    assert float(ad_aux[4]) <= 1e-6
    topology_record(ad_aux)
    np.testing.assert_allclose(ad_value, base_value, atol=1e-7, rtol=1e-5)
    for a,b in zip(ad_aux[:4], base_aux[:4]):
        np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(ad_aux[6], base_aux[6])
    # The off path is an internal diagnostic; it never becomes a third plotted group.
    off = jax.jit(jax.value_and_grad(make_objective(True), has_aux=True)).lower(zero).compile()
    (off_value, off_aux), off_gradient = jax.device_get(off(zero))
    assert float(off_aux[4]) <= 1e-6
    topology_record(off_aux)
    np.testing.assert_allclose(off_value, base_value, atol=1e-7, rtol=1e-5)
    for a,b in zip(off_aux[:4], base_aux[:4]):
        np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(off_aux[6], base_aux[6])
    del off
    metadata.update(gradient_time=np.asarray(gradient).tolist(),
                    gradient_timing_off=np.asarray(off_gradient).tolist(),
                    baseline_value=float(base_value), baseline_max_eta_difference=base["max_eta_difference"],
                    baseline_firing_order=base["firing_order"],
                    baseline_processing_order=base["processing_order"], hard_primal_parity_passed=True)
    rows, details = [], []
    for index, direction in enumerate(directions, 1):
        fd = {}
        cases = {}
        scales = [("main", EPSILON)]
        if index in sensitivity_ids:
            scales += [("half", EPSILON/2), ("double", EPSILON*2)]
        for label, h in scales:
            plus_loss, plus_aux = jax.device_get(forward(jnp.asarray(h*direction, dtype=jnp.float32)))
            minus_loss, minus_aux = jax.device_get(forward(jnp.asarray(-h*direction, dtype=jnp.float32)))
            assert np.isfinite(plus_loss) and np.isfinite(minus_loss), (args.case, index, h, plus_loss, minus_loss)
            fd[label] = float((float(plus_loss)-float(minus_loss))/(2*h))
            cases[label] = dict(epsilon=h, loss_plus=float(plus_loss), loss_minus=float(minus_loss),
                plus=changes(base, topology_record(plus_aux)), minus=changes(base, topology_record(minus_aux)))
        rows.append(dict(case_id=args.case, direction_id=index, epsilon=EPSILON, sensitivity_checked=index in sensitivity_ids,
                         fd=fd["main"], ad=float(np.asarray(gradient, float)@direction),
                         fd_half=fd.get("half", ""), fd_double=fd.get("double", ""),
                         fd_half_minus_main=fd["half"]-fd["main"] if "half" in fd else "",
                         fd_double_minus_main=fd["double"]-fd["main"] if "double" in fd else "",
                         event_switching=switched(cases["main"]["plus"]) or switched(cases["main"]["minus"])))
        details.append(dict(direction_id=index, steps=cases))
        write_csv(args.output_dir / "fig2e_nucleation_surrogate.csv", rows)
        metadata["direction_diagnostics"] = details
        write_json(meta_path, metadata)
        print(json.dumps(dict(event="direction_complete", **rows[-1])), flush=True)
    metadata["metrics"] = derivative_metrics([r["fd"] for r in rows], [r["ad"] for r in rows])
    metadata["switching_directions"] = [r["direction_id"] for r in rows if r["event_switching"]]
    metadata["switching_directions_by_step"] = {
        label: [d["direction_id"] for d in details if label in d["steps"] and
                (switched(d["steps"][label]["plus"]) or switched(d["steps"][label]["minus"]))]
        for label in ("half", "main", "double")}
    checked_rows = [r for r in rows if r["sensitivity_checked"]]
    fd_vector = np.asarray([r["fd"] for r in checked_rows])
    fd_norm = np.linalg.norm(fd_vector)
    metadata["step_sensitivity"] = {
        label: dict(direction_ids=sensitivity_ids, max_absolute_change=float(np.max(np.abs(delta))),
                    relative_l2_change=float(np.linalg.norm(delta)/fd_norm) if fd_norm else None)
        for label, delta in ((label, np.asarray([r[f"fd_{label}"] for r in checked_rows])-fd_vector)
                             for label in ("half", "double"))}
    metadata["zero_directions"] = {
        "fd": [r["direction_id"] for r in rows if r["fd"] == 0],
        "ad": [r["direction_id"] for r in rows if r["ad"] == 0]}
    metadata["complete"] = True
    write_json(meta_path, metadata)
    print(json.dumps(dict(event="event_block_complete", metrics=metadata["metrics"])), flush=True)


if __name__ == "__main__":
    main()
