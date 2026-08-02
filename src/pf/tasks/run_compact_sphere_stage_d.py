"""Test one compact sphere against the same Case-0 columnar front."""
import argparse
from functools import partial
import json
from math import prod
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy import ndimage
from scipy.special import ndtr

from src.pf.gaussian_nucleation.compact_sphere.ambbench_case0 import (
    build_compact_sphere_case0_problem,
)
from src.pf.gaussian_nucleation.compact_sphere.bank import CompactSphereBank
from src.pf.gaussian_nucleation.compact_sphere.config import (
    CompactSphereConfig,
    CompactSphereParameters,
    compact_sphere_interface_parameters,
)
from src.pf.gaussian_nucleation.compact_sphere.integrator import (
    make_subcycled_ac_integrator,
)
from src.pf.gaussian_nucleation.compact_sphere.solver import (
    make_compact_sphere_stepper,
)
from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    build_compact_sphere_stencil,
    compact_sphere_offsets,
)
from src.pf.tasks.run_compact_sphere_stage_c_indicator_sweep import (
    SOLID_PHI_MIN,
    _connectivity,
    solid_phase_indicator,
)


N_STEPS = 10000
CHUNK = 50
KINETIC_SCALES = (4.0, 5.0, 6.0)
SOLID_Q_MIN = 0.5
LIQUID_BUFFER_GUARDS_UM = (
    0.0,
    2.0,
    4.0,
    6.0,
    8.0,
    10.0,
    12.0,
    16.0,
    20.0,
)


def _threshold_uniform(mean, std, threshold):
    lower = ndtr(-mean / std)
    return float((ndtr((threshold - mean) / std) - lower) / (1.0 - lower))


def _single_site_bank(site, orientation, uniform):
    return CompactSphereBank(
        site_linear_indices=jnp.asarray([site], dtype=jnp.int32),
        threshold_uniform=jnp.asarray([uniform], dtype=jnp.float32),
        orientations=jnp.asarray([orientation], dtype=jnp.int32),
        priority=jnp.asarray([0.0], dtype=jnp.float32),
        proposal_count=1,
        accepted_count=1,
        proposal_density_m3=0.0,
        reference_proposal_density_m3=0.0,
        effective_density_m3=0.0,
        minimum_center_spacing_um=0.0,
    )


def _full_support_candidates(
    q_at_crossing,
    candidates,
    shape,
    offsets,
    q_write_max,
    batch_size=8192,
):
    q_at_crossing = np.asarray(q_at_crossing)
    candidates = np.asarray(candidates, dtype=bool)
    shape = tuple(int(value) for value in shape)
    offsets = np.asarray(offsets, dtype=np.int32)
    if q_at_crossing.shape != (int(prod(shape)),):
        raise ValueError("q_at_crossing shape does not match grid")
    if candidates.shape != q_at_crossing.shape:
        raise ValueError("candidate mask shape does not match q values")
    if offsets.ndim != 2 or offsets.shape[1] != 3:
        raise ValueError("offsets must have shape (num_offsets, 3)")

    selected = np.zeros_like(candidates)
    support_q_max = np.full(q_at_crossing.shape, np.inf, dtype=q_at_crossing.dtype)
    candidate_indices = np.flatnonzero(candidates)
    for start in range(0, candidate_indices.size, int(batch_size)):
        batch = candidate_indices[start : start + int(batch_size)]
        coordinates = np.stack(np.unravel_index(batch, shape), axis=1)
        support_coordinates = coordinates[:, None, :] + offsets[None, :, :]
        inside = np.all(
            (support_coordinates >= 0)
            & (support_coordinates < np.asarray(shape)[None, None, :]),
            axis=2,
        )
        support_linear = np.zeros(inside.shape, dtype=np.int64)
        if np.any(inside):
            support_linear[inside] = np.ravel_multi_index(
                support_coordinates[inside].T, shape
            )
        support_values = np.where(
            inside, q_at_crossing[support_linear], np.inf
        )
        maximum = np.max(support_values, axis=1)
        support_q_max[batch] = maximum
        selected[batch] = maximum < float(q_write_max)
    return selected, support_q_max


def _support_maxima_at_same_time(
    q,
    site_indices,
    shape,
    offsets,
    batch_size=512,
):
    site_indices = np.asarray(site_indices, dtype=np.int64)
    offsets = np.asarray(offsets, dtype=np.int32)
    shape_array = np.asarray(shape, dtype=np.int32)
    maxima = np.full((site_indices.size,), np.inf, dtype=np.float32)
    for start in range(0, site_indices.size, int(batch_size)):
        stop = min(start + int(batch_size), site_indices.size)
        batch = site_indices[start:stop]
        centers = np.stack(np.unravel_index(batch, shape), axis=1)
        support = centers[:, None, :] + offsets[None, :, :]
        inside = np.all(
            (support >= 0) & (support < shape_array[None, None, :]),
            axis=2,
        )
        complete = np.all(inside, axis=1)
        if not np.any(complete):
            continue
        complete_support = support[complete]
        targets = np.ravel_multi_index(
            complete_support.reshape(-1, 3).T, shape
        ).reshape(complete_support.shape[:2])
        values = jnp.max(q[jnp.asarray(targets)], axis=1)
        batch_rows = np.arange(start, stop)[complete]
        maxima[batch_rows] = np.asarray(jax.device_get(values))
    return maxima


def _select_site(
    problem,
    sphere,
    ac_substeps,
    selection_kinetic_scale=4.0,
    critical_undercooling_K=12.0,
    max_returned_candidates=0,
):
    model = problem["config"]
    m_g, kappa_g = compact_sphere_interface_parameters(
        sphere.interface_width_um
    )
    parameters = CompactSphereParameters(
        m_g=m_g,
        kappa_g=kappa_g,
        kinetic_scale=selection_kinetic_scale,
        anisotropy_epsilon=0.0,
    )
    integrate = make_subcycled_ac_integrator(
        model, sphere._replace(ac_substeps=ac_substeps)
    )
    temperature_at_step = problem["temperature_at_step"]
    thermal = problem["thermal_parameters"]

    @jax.jit
    def find_event_steps_chunk(
        eta, previous, armed, finished, event_steps, step_start
    ):
        def thermal_step(carry, offset):
            values, temperature_previous, armed_cells, done, events = carry
            current_step = step_start + offset + 1
            current = jnp.reshape(
                temperature_at_step(current_step, thermal), (-1,)
            )
            values = integrate(values, temperature_previous, current, parameters)
            q = jnp.sum(values**2, axis=1)
            armed_cells = armed_cells | (
                (current > model.nucleation.liquidus_temperature)
                & (q < sphere.q_arm_max)
            )
            available = armed_cells & (~done)
            event = (
                available
                & (current < temperature_previous)
                & (q < sphere.q_nucleation_max)
                & (
                    model.material.melting_temperature - current
                    >= critical_undercooling_K
                )
            )
            captured = available & (~event) & (q >= sphere.q_capture_min)
            return (
                values,
                current,
                armed_cells,
                done | event | captured,
                jnp.where(event, current_step, events),
            ), None

        result, _ = jax.lax.scan(
            thermal_step,
            (eta, previous, armed, finished, event_steps),
            jnp.arange(CHUNK, dtype=jnp.int32),
        )
        return result

    eta = problem["initial_eta"]
    previous = jnp.reshape(temperature_at_step(0, thermal), (-1,))
    armed = jnp.zeros((eta.shape[0],), dtype=bool)
    finished = jnp.zeros((eta.shape[0],), dtype=bool)
    event_steps = jnp.full((eta.shape[0],), -1, dtype=jnp.int32)
    for step_start in range(0, N_STEPS, CHUNK):
        eta, previous, armed, finished, event_steps = find_event_steps_chunk(
            eta,
            previous,
            armed,
            finished,
            event_steps,
            jnp.asarray(step_start, dtype=jnp.int32),
        )
    event_steps_host = np.asarray(jax.device_get(event_steps))
    shape = tuple(int(value) for value in model.grid_shape)
    triggered = np.flatnonzero(event_steps_host >= 0)
    if not triggered.size:
        raise RuntimeError(
            "no cell triggers at "
            f"{critical_undercooling_K:g} K undercooling"
        )

    offsets_by_guard = {}
    for guard_um in LIQUID_BUFFER_GUARDS_UM:
        guarded_sphere = sphere._replace(
            radius_um=sphere.radius_um + guard_um
        )
        offsets_by_guard[guard_um] = np.asarray(
            [
                row[:3]
                for row in compact_sphere_offsets(model, guarded_sphere)
            ],
            dtype=np.int32,
        )

    @partial(jax.jit, static_argnums=(3,))
    def advance_steps(values, temperature_previous, step_start, count):
        def thermal_step(carry, offset):
            eta_previous, previous_temperature = carry
            current = jnp.reshape(
                temperature_at_step(step_start + offset + 1, thermal), (-1,)
            )
            return (
                integrate(
                    eta_previous,
                    previous_temperature,
                    current,
                    parameters,
                ),
                current,
            ), None

        return jax.lax.scan(
            thermal_step,
            (values, temperature_previous),
            jnp.arange(count, dtype=jnp.int32),
        )[0]

    eta = problem["initial_eta"]
    previous = jnp.reshape(temperature_at_step(0, thermal), (-1,))
    current_step = 0
    candidate_rows = []
    guard_counts = {guard: 0 for guard in LIQUID_BUFFER_GUARDS_UM}
    triggered_order = np.argsort(event_steps_host[triggered], kind="stable")
    triggered_sorted = triggered[triggered_order]
    steps_sorted = event_steps_host[triggered_sorted]
    unique_steps, group_starts, group_counts = np.unique(
        steps_sorted, return_index=True, return_counts=True
    )
    for event_step, group_start, group_count in zip(
        unique_steps, group_starts, group_counts
    ):
        while current_step < int(event_step):
            count = min(CHUNK, int(event_step) - current_step)
            eta, previous = advance_steps(
                eta,
                previous,
                jnp.asarray(current_step, dtype=jnp.int32),
                count,
            )
            current_step += count
        q = jnp.sum(eta**2, axis=1)
        sites = triggered_sorted[group_start : group_start + group_count]
        support_max = _support_maxima_at_same_time(
            q, sites, shape, offsets_by_guard[0.0]
        )
        valid = support_max < sphere.q_write_max
        if not np.any(valid):
            continue
        sites = sites[valid]
        support_max = support_max[valid]
        guard = np.zeros((sites.size,), dtype=np.float64)
        guard_counts[0.0] += int(sites.size)
        active = np.ones((sites.size,), dtype=bool)
        for guard_um in LIQUID_BUFFER_GUARDS_UM[1:]:
            if not np.any(active):
                break
            active_indices = np.flatnonzero(active)
            guarded_max = _support_maxima_at_same_time(
                q,
                sites[active_indices],
                shape,
                offsets_by_guard[guard_um],
                batch_size=128,
            )
            passed = guarded_max < sphere.q_write_max
            guard[active_indices[passed]] = guard_um
            active[active_indices[~passed]] = False
            guard_counts[guard_um] += int(np.count_nonzero(passed))
        center_q = np.asarray(jax.device_get(q[jnp.asarray(sites)]))
        for site, q_value, q_support, guard_um in zip(
            sites, center_q, support_max, guard
        ):
            candidate_rows.append(
                (
                    int(site),
                    int(event_step),
                    float(q_value),
                    float(q_support),
                    float(guard_um),
                )
            )

    if not candidate_rows:
        raise RuntimeError(
            "no sphere is fully writable at its actual trigger time"
        )
    candidates = np.asarray(candidate_rows, dtype=np.float64)
    order = np.lexsort(
        (
            candidates[:, 2],
            candidates[:, 3],
            -candidates[:, 4],
        )
    )
    initial = problem["initial_orientation_indices"].reshape(tuple(shape))
    def describe_candidate(candidate):
        site = int(candidate[0])
        coordinate = np.asarray(np.unravel_index(site, shape), dtype=int)
        local_radius = 10
        slices = tuple(
            slice(
                max(0, int(value) - local_radius),
                min(int(size), int(value) + local_radius + 1),
            )
            for value, size in zip(coordinate, shape)
        )
        counts = np.bincount(
            initial[slices].reshape(-1), minlength=model.num_orientations
        )
        counts[int(problem["initial_orientation_indices"][site])] = np.iinfo(
            counts.dtype
        ).max
        return {
            "linear_index": site,
            "coordinate_zyx": coordinate.tolist(),
            "event_step": int(candidate[1]),
            "critical_undercooling_K": float(critical_undercooling_K),
            "selection_kinetic_scale": float(selection_kinetic_scale),
            "q_at_event": float(candidate[2]),
            "support_q_at_same_event_max": float(candidate[3]),
            "liquid_buffer_guard_um": float(candidate[4]),
            "orientation": int(np.argmin(counts)),
            "local_orientation_counts": counts.astype(float).tolist(),
        }

    result = describe_candidate(candidates[order[0]])
    result.update({
        "triggered_cell_count": int(triggered.size),
        "same_time_full_support_candidate_count": int(len(candidate_rows)),
        "guard_candidate_counts": {
            str(guard): count for guard, count in guard_counts.items()
        },
    })
    if max_returned_candidates > 0:
        result["ranked_candidates"] = [
            describe_candidate(candidates[index])
            for index in order[:max_returned_candidates]
        ]
    return result


def _run_control(problem, sphere, parameters):
    model = problem["config"]
    integrate = make_subcycled_ac_integrator(model, sphere)
    temperature_at_step = problem["temperature_at_step"]
    thermal = problem["thermal_parameters"]
    n_steps = int(problem["n_steps"])
    chunk = int(problem["chunk"])

    @jax.jit
    def run_chunk(eta, previous, ever_liquid, step_start):
        def thermal_step(carry, offset):
            values, temperature_previous, melted = carry
            current = jnp.reshape(
                temperature_at_step(step_start + offset + 1, thermal), (-1,)
            )
            values = integrate(values, temperature_previous, current, parameters)
            return (
                values,
                current,
                melted | (current >= model.nucleation.liquidus_temperature),
            ), None

        result, _ = jax.lax.scan(
            thermal_step,
            (eta, previous, ever_liquid),
            jnp.arange(chunk, dtype=jnp.int32),
        )
        return result

    eta = problem["initial_eta"]
    previous = jnp.reshape(temperature_at_step(0, thermal), (-1,))
    ever_liquid = jnp.zeros((eta.shape[0],), dtype=bool)
    for step_start in range(0, n_steps, chunk):
        eta, previous, ever_liquid = run_chunk(
            eta,
            previous,
            ever_liquid,
            jnp.asarray(step_start, dtype=jnp.int32),
        )
    return jax.device_get((eta, ever_liquid))


def _run_sphere(problem, sphere, parameters, bank):
    initialize, step = make_compact_sphere_stepper(
        problem["config"], bank, sphere
    )
    temperature_at_step = problem["temperature_at_step"]
    thermal = problem["thermal_parameters"]

    @jax.jit
    def run_chunk(state, ever_liquid, first_event_step, step_start):
        def thermal_step(carry, offset):
            values, melted, first_event = carry
            current_step = step_start + offset + 1
            temperature = temperature_at_step(current_step, thermal)
            values, diagnostic = step(values, temperature, parameters)
            event = jnp.any(diagnostic.threshold.event_hard)
            first_event = jnp.where(
                event & (first_event < 0), current_step, first_event
            )
            temperature_flat = jnp.reshape(temperature, (-1,))
            return (
                values,
                melted
                | (
                    temperature_flat
                    >= problem["config"].nucleation.liquidus_temperature
                ),
                first_event,
            ), None

        result, _ = jax.lax.scan(
            thermal_step,
            (state, ever_liquid, first_event_step),
            jnp.arange(CHUNK, dtype=jnp.int32),
        )
        return result

    initial_temperature = temperature_at_step(0, thermal)
    state = initialize(problem["initial_eta"], initial_temperature)
    ever_liquid = jnp.zeros((problem["initial_eta"].shape[0],), dtype=bool)
    first_event = jnp.asarray(-1, dtype=jnp.int32)
    for step_start in range(0, N_STEPS, CHUNK):
        state, ever_liquid, first_event = run_chunk(
            state,
            ever_liquid,
            first_event,
            jnp.asarray(step_start, dtype=jnp.int32),
        )
    return jax.device_get((state, ever_liquid, first_event))


def _descendant_mask(eta, support, orientation, shape):
    q = np.sum(eta**2, axis=1).reshape(shape)
    phi = solid_phase_indicator(eta, np).reshape(shape)
    dominant = np.argmax(eta, axis=1).reshape(shape)
    visible = (phi >= SOLID_PHI_MIN) & (dominant == orientation)
    labels, _ = ndimage.label(
        visible, structure=ndimage.generate_binary_structure(3, 1)
    )
    sources = np.unique(labels[support.reshape(shape)])
    sources = sources[sources > 0]
    return np.isin(labels, sources), q, phi, dominant


def run(
    out_dir,
    interface_width_um,
    radius_um,
    ac_substeps,
    site_override=None,
    critical_undercooling_K=12.0,
    raise_on_fail=True,
    kinetic_scales=KINETIC_SCALES,
):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    reports = out_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    problem = build_compact_sphere_case0_problem(
        n_steps=N_STEPS,
        chunk=CHUNK,
        proposal_density_m3=0.0,
        sphere_config=CompactSphereConfig(
            radius_um=radius_um,
            interface_width_um=interface_width_um,
            ac_substeps=ac_substeps,
        ),
    )
    sphere = CompactSphereConfig(
        radius_um=radius_um,
        interface_width_um=interface_width_um,
        ac_substeps=ac_substeps,
    )
    started = time.perf_counter()
    m_g, kappa_g = compact_sphere_interface_parameters(interface_width_um)
    site = (
        _select_site(
            problem,
            sphere,
            ac_substeps,
            critical_undercooling_K=critical_undercooling_K,
        )
        if site_override is None
        else site_override
    )
    uniform = _threshold_uniform(
        12.0, 6.0, critical_undercooling_K
    )
    bank = _single_site_bank(
        site["linear_index"], site["orientation"], uniform
    )
    stencil = build_compact_sphere_stencil(
        problem["config"], bank, sphere
    )
    support = np.zeros((stencil.num_cells,), dtype=bool)
    targets = np.asarray(stencil.target_cell_indices[0])
    valid = np.asarray(stencil.target_valid[0])
    support[targets[valid]] = True
    support_count = int(np.count_nonzero(support))
    shape = tuple(problem["config"].grid_shape)
    summaries = []
    for kinetic_scale in kinetic_scales:
        parameters = CompactSphereParameters(
            m_g=m_g,
            kappa_g=kappa_g,
            kinetic_scale=kinetic_scale,
            anisotropy_epsilon=0.0,
        )
        control_eta, control_melted = _run_control(
            problem, sphere, parameters
        )
        state, ever_liquid, first_event = _run_sphere(
            problem, sphere, parameters, bank
        )
        eta = np.asarray(state.eta)
        control_eta = np.asarray(control_eta)
        descendant, q, phi, dominant = _descendant_mask(
            eta, support, site["orientation"], shape
        )
        control_phi = solid_phase_indicator(control_eta, np).reshape(shape)
        control_dominant = np.argmax(control_eta, axis=1).reshape(shape)
        target_visible = (phi >= SOLID_PHI_MIN) & (
            dominant == site["orientation"]
        )
        control_target_visible = (control_phi >= SOLID_PHI_MIN) & (
            control_dominant == site["orientation"]
        )
        melted = np.asarray(ever_liquid, dtype=bool).reshape(shape)
        control_melted = np.asarray(
            control_melted, dtype=bool
        ).reshape(shape)
        final_solid = phi >= SOLID_PHI_MIN
        control_solid = control_phi >= SOLID_PHI_MIN
        actual_solid_metrics = _connectivity(final_solid, melted)
        columnar_metrics = _connectivity(
            final_solid & (~descendant), melted
        )
        control_solid_metrics = _connectivity(
            control_solid, control_melted
        )
        core = tuple(site["coordinate_zyx"])
        descendant_count = int(np.count_nonzero(descendant))
        visible_increment = int(
            np.count_nonzero(target_visible)
            - np.count_nonzero(control_target_visible)
        )
        summary = {
            "kinetic_scale": kinetic_scale,
            "first_event_step": int(np.asarray(first_event)),
            "fired": bool(np.asarray(state.hard.fired)[0]),
            "captured": bool(np.asarray(state.hard.captured)[0]),
            "initial_support_cell_count": support_count,
            "final_descendant_visible_cell_count": descendant_count,
            "descendant_to_support_ratio": descendant_count
            / max(support_count, 1),
            "target_visible_increment_over_control": visible_increment,
            "core_visible": bool(
                phi[core] >= SOLID_PHI_MIN
                and dominant[core] == site["orientation"]
            ),
            "track_solid_fraction": actual_solid_metrics[
                "track_solid_fraction"
            ],
            "columnar_connected_track_fraction": columnar_metrics[
                "connected_track_fraction"
            ],
            "control_track_solid_fraction": control_solid_metrics[
                "track_solid_fraction"
            ],
            "control_connected_track_fraction": control_solid_metrics[
                "connected_track_fraction"
            ],
            "q_max": float(np.max(q)),
            "finite": bool(np.all(np.isfinite(eta))),
        }
        summary["pass"] = bool(
            summary["fired"]
            and summary["finite"]
            and summary["q_max"] <= 1.0 + 1e-5
            and summary["descendant_to_support_ratio"] >= 0.5
            and visible_increment >= 0.01 * support_count
            and summary["core_visible"]
            and summary["track_solid_fraction"] >= 0.5
            and summary["columnar_connected_track_fraction"] >= 0.99
        )
        summaries.append(summary)
        print(json.dumps(summary), flush=True)
    report = {
        "stage": "D",
        "model": "one compact sphere versus a Case-0 columnar front",
        "pass": any(row["pass"] for row in summaries),
        "site": site,
        "interface_width_um": interface_width_um,
        "radius_um": radius_um,
        "critical_undercooling_K": critical_undercooling_K,
        "solid_phase_indicator": "clip(sum_i eta_i, 0, 1)",
        "solid_phi_min": SOLID_PHI_MIN,
        "ac_substeps": ac_substeps,
        "m_g": m_g,
        "kappa_g": kappa_g,
        "summaries": summaries,
        "elapsed_seconds": time.perf_counter() - started,
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
    }
    (reports / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)
    if not report["pass"] and raise_on_fail:
        raise SystemExit(4)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--interface-width-um", type=float, required=True)
    parser.add_argument("--radius-um", type=float, required=True)
    parser.add_argument(
        "--critical-undercooling-K", type=float, default=12.0
    )
    parser.add_argument("--ac-substeps", type=int, required=True)
    arguments = parser.parse_args()
    run(
        arguments.out_dir,
        arguments.interface_width_um,
        arguments.radius_um,
        arguments.ac_substeps,
        critical_undercooling_K=arguments.critical_undercooling_K,
    )


if __name__ == "__main__":
    main()
