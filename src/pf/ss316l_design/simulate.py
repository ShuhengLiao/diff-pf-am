"""Hard-forward SS316L simulations with passive lineage diagnostics."""
import csv
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.bank import CompactSphereBank
from src.pf.gaussian_nucleation.compact_sphere.integrator import (
    make_subcycled_ac_integrator,
)
from src.pf.gaussian_nucleation.compact_sphere.solver import (
    make_compact_sphere_simulator,
    make_compact_sphere_stepper,
)
from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    build_compact_sphere_stencil,
)
from src.pf.gaussian_nucleation.compact_sphere.threshold import (
    compact_sphere_event_step,
    initialize_lifecycle,
    truncated_gaussian_undercooling,
)
from src.pf.ss316l_design.lineage import (
    GRAIN_Q_MIN,
    implanted_sites,
    nucleus_owner_seed,
    owner_orientation_table,
    propagate_lineage,
)
from src.pf.ss316l_design.metrics import strict_cet_metrics
from src.pf.ss316l_design.parameters import (
    DT_S,
    LASER_POWER_W,
    LASER_OFF_TIME_S,
    LIQUIDUS_TEMPERATURE_K,
    N_STEPS,
    RESOLIDIFICATION_CHECK_STRIDE_STEPS,
    RESOLIDIFICATION_CONSECUTIVE_CHECKS,
    RESOLIDIFICATION_FRACTION_MIN,
)
from src.pf.ss316l_design.thermal import melt_envelope_metrics


POST_OFFSETS = (200, 500)


def _write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def subset_bank(bank, site_ids):
    """Return a deterministic compact bank containing only chosen valid sites."""
    indices = np.asarray(site_ids, dtype=np.int32)
    if indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= bank.accepted_count):
        raise ValueError("site_ids must index valid accepted sites")
    return CompactSphereBank(
        site_linear_indices=bank.site_linear_indices[indices],
        threshold_uniform=bank.threshold_uniform[indices],
        orientations=bank.orientations[indices],
        priority=bank.priority[indices],
        proposal_count=int(indices.size),
        accepted_count=int(indices.size),
        proposal_density_m3=float(bank.proposal_density_m3),
        reference_proposal_density_m3=float(bank.reference_proposal_density_m3),
        effective_density_m3=float(bank.effective_density_m3),
        minimum_center_spacing_um=float(bank.minimum_center_spacing_um),
    )


def case_with_bank(case, bank):
    """Replace only the Gaussian bank in an already-built isolated case."""
    result = dict(case)
    result["bank"] = bank
    result["stencil"] = build_compact_sphere_stencil(
        case["config"], bank, case["sphere_config"]
    )
    result["simulate"] = make_compact_sphere_simulator(
        case["temperature_at_step"],
        case["n_steps"],
        case["config"],
        bank,
        case["sphere_config"],
        chunk=50,
    )
    return result


def select_clearance_sites(case, *, n_steps=N_STEPS):
    """Freeze low/median/high support-clearance sites before survival runs.

    Clearance is the writable-field margin ``q_write_max - max(q_support)``
    at the site's first hard threshold event in the no-implantation control.
    The largest-radius parent stencil is used so all selected supports remain
    valid for every smaller radius.
    """
    model = case["config"]
    sphere = case["sphere_config"]
    stencil = case["stencil"]
    integrate = make_subcycled_ac_integrator(model, sphere)
    hard, soft = initialize_lifecycle(stencil, case["initial_eta"].dtype)
    critical = truncated_gaussian_undercooling(
        stencil.threshold_uniform,
        case["parameters"].mean_undercooling_K,
        case["parameters"].std_undercooling_K,
    )
    previous = jnp.reshape(
        case["temperature_at_step"](0, LASER_POWER_W), (-1,)
    )
    event_step = jnp.full((stencil.num_padded_sites,), -1, dtype=jnp.int32)
    event_support_q_max = jnp.full(
        (stencil.num_padded_sites,), jnp.nan, dtype=case["initial_eta"].dtype
    )

    def one_step(carry, step_index):
        eta, temperature_previous, hard_value, soft_value, steps, support_q = carry
        temperature = jnp.reshape(
            case["temperature_at_step"](step_index + 1, LASER_POWER_W), (-1,)
        )
        eta_next = integrate(
            eta, temperature_previous, temperature, case["parameters"]
        )
        hard_next, soft_next, diagnostics = compact_sphere_event_step(
            eta_next,
            temperature_previous,
            temperature,
            hard_value,
            soft_value,
            critical,
            stencil,
            model,
            sphere,
        )
        q = diagnostics.q
        supported_q = jnp.where(
            stencil.target_valid,
            q[stencil.target_cell_indices],
            -jnp.inf,
        )
        maximum = jnp.max(supported_q, axis=1)
        first = diagnostics.event_hard & (steps < 0)
        steps = jnp.where(first, step_index + 1, steps)
        support_q = jnp.where(first, maximum, support_q)
        return (
            eta_next,
            temperature,
            hard_next,
            soft_next,
            steps,
            support_q,
        ), None

    @jax.jit
    def run_control(initial_carry):
        return jax.lax.scan(
            one_step,
            initial_carry,
            jnp.arange(int(n_steps), dtype=jnp.int32),
        )[0]

    result = run_control(
        (
            case["initial_eta"],
            previous,
            hard,
            soft,
            event_step,
            event_support_q_max,
        )
    )
    steps = np.asarray(jax.device_get(result[4]))[: stencil.num_sites]
    support_q = np.asarray(jax.device_get(result[5]))[: stencil.num_sites]
    valid = (
        (steps > 0)
        & (steps <= int(n_steps) - max(POST_OFFSETS))
        & np.isfinite(support_q)
    )
    rows = []
    for site_id in np.flatnonzero(valid):
        linear = int(np.asarray(case["bank"].site_linear_indices)[site_id])
        rows.append(
            {
                "site_id": int(site_id),
                "linear_index": linear,
                "coordinate_zyx": [
                    int(value)
                    for value in np.unravel_index(linear, model.grid_shape)
                ],
                "event_step": int(steps[site_id]),
                "support_q_max": float(support_q[site_id]),
                "clearance_margin_q": float(
                    sphere.q_write_max - support_q[site_id]
                ),
                "orientation": int(np.asarray(case["bank"].orientations)[site_id]),
                "threshold_uniform": float(
                    np.asarray(case["bank"].threshold_uniform)[site_id]
                ),
            }
        )
    if len(rows) < 3:
        raise RuntimeError(
            "fewer than three parent-bank event sites have a 500-step tail"
        )
    rows.sort(key=lambda row: (row["clearance_margin_q"], row["site_id"]))
    chosen_positions = []
    for quantile in (0.1, 0.5, 0.9):
        index = int(round(quantile * (len(rows) - 1)))
        while index in chosen_positions and index + 1 < len(rows):
            index += 1
        chosen_positions.append(index)
    selected = []
    for label, index in zip(("low", "median", "high"), chosen_positions):
        selected.append({**rows[index], "clearance_class": label})
    selected_bank = subset_bank(
        case["bank"], [row["site_id"] for row in selected]
    )
    return selected, rows, selected_bank


def _initial_carry(case, track_post_counts):
    stencil = case["stencil"]
    initial_temperature = jnp.reshape(
        case["temperature_at_step"](0, LASER_POWER_W), (-1,)
    )
    initialize, _ = make_compact_sphere_stepper(
        case["config"], case["bank"], case["sphere_config"]
    )
    pf_state = initialize(case["initial_eta"], initial_temperature)
    owner_orientation, site_owner_ids, maximum_initial_owner = (
        owner_orientation_table(
            case["grain_ids"],
            case["initial_orientation_indices"],
            stencil,
        )
    )
    cells = int(case["initial_eta"].shape[0])
    site_shape = (stencil.num_padded_sites,)
    carry = (
        pf_state,
        jnp.asarray(case["grain_ids"], dtype=jnp.int32),
        jnp.zeros((cells,), dtype=bool),
        jnp.ones((cells,), dtype=bool),
        jnp.zeros((cells,), dtype=bool),
        jnp.zeros(site_shape, dtype=bool),
        jnp.full(site_shape, -1, dtype=jnp.int32),
        jnp.zeros(site_shape, dtype=jnp.int32),
        jnp.full(site_shape, -1, dtype=jnp.int32),
        jnp.full(site_shape, -1, dtype=jnp.int32),
    )
    return carry, owner_orientation, site_owner_ids, maximum_initial_owner


def run_lineage_case(
    case,
    output_dir=None,
    *,
    n_steps=None,
    frame_stride=None,
    track_post_counts=False,
    resolidification_gate=None,
):
    """Run one hard-forward case and return lineage-aware final diagnostics."""
    explicit_n_steps = n_steps is not None
    n_steps = int(case["n_steps"] if n_steps is None else n_steps)
    if resolidification_gate is None:
        resolidification_gate = not explicit_n_steps
    started = time.perf_counter()
    model = case["config"]
    stencil = case["stencil"]
    initialize, raw_step = make_compact_sphere_stepper(
        model, case["bank"], case["sphere_config"]
    )
    del initialize
    carry, owner_orientation, site_owner_ids, maximum_initial_owner = (
        _initial_carry(case, track_post_counts)
    )
    support_counts = jnp.sum(stencil.target_valid, axis=1).astype(jnp.int32)

    def one_step(value, step_index):
        (
            pf_state,
            owner,
            ambiguous,
            previous_solid,
            ever_liquid,
            implanted,
            event_step,
            written_cells,
            descendant_200,
            descendant_500,
        ) = value
        temperature = case["temperature_at_step"](
            step_index + 1, LASER_POWER_W
        )
        pf_next, diagnostics = raw_step(
            pf_state, temperature, case["parameters"]
        )
        temperature_flat = jnp.reshape(temperature, (-1,))
        q = jnp.sum(pf_next.eta**2, axis=1)
        dominant = jnp.argmax(pf_next.eta, axis=1).astype(jnp.int32)
        reset = temperature_flat >= LIQUIDUS_TEMPERATURE_K
        current_solid = (q >= GRAIN_Q_MIN) & ~reset
        owner_next, ambiguous_next = propagate_lineage(
            owner,
            ambiguous,
            owner_orientation,
            dominant,
            previous_solid,
            current_solid,
            reset,
            model.grid_shape,
        )
        seed = nucleus_owner_seed(
            diagnostics.threshold.event_hard,
            diagnostics.implantation.write_hard,
            diagnostics.implantation.q_after,
            stencil,
            site_owner_ids,
        )
        seeded = seed > 0
        owner_next = jnp.where(seeded, seed, owner_next)
        ambiguous_next = jnp.where(seeded, False, ambiguous_next)
        implanted_now = implanted_sites(
            diagnostics.threshold.event_hard,
            diagnostics.implantation.write_hard,
            stencil,
        )
        first_event = diagnostics.threshold.event_hard & (event_step < 0)
        event_step_next = jnp.where(first_event, step_index + 1, event_step)
        per_site_written = jnp.sum(
            diagnostics.implantation.write_hard[
                stencil.target_cell_indices
            ]
            & stencil.target_valid,
            axis=1,
        ).astype(jnp.int32)
        written_next = jnp.where(first_event, per_site_written, written_cells)
        if track_post_counts:
            counts = jnp.sum(
                owner_next[:, None] == site_owner_ids[None, :], axis=0
            ).astype(jnp.int32)
            descendant_200 = jnp.where(
                (event_step_next >= 0)
                & (step_index + 1 == event_step_next + POST_OFFSETS[0]),
                counts,
                descendant_200,
            )
            descendant_500 = jnp.where(
                (event_step_next >= 0)
                & (step_index + 1 == event_step_next + POST_OFFSETS[1]),
                counts,
                descendant_500,
            )
        return (
            pf_next,
            owner_next,
            ambiguous_next,
            current_solid,
            ever_liquid | reset,
            implanted | implanted_now,
            event_step_next,
            written_next,
            descendant_200,
            descendant_500,
        ), None

    segment = (
        int(RESOLIDIFICATION_CHECK_STRIDE_STEPS)
        if resolidification_gate
        else int(frame_stride or n_steps)
    )
    if segment <= 0 or int(n_steps) % segment != 0:
        raise ValueError("segment length must be positive and divide n_steps")
    if frame_stride is not None and int(frame_stride) % segment != 0:
        raise ValueError("frame_stride must be a multiple of the segment length")

    @jax.jit
    def run_segment(value, start_step):
        return jax.lax.scan(
            one_step,
            value,
            start_step + jnp.arange(segment, dtype=jnp.int32),
        )[0]

    @jax.jit
    def convergence_metrics(value):
        state = value[0]
        ever = value[4]
        q = jnp.sum(state.eta**2, axis=1)
        temperature = jnp.reshape(state.temperature_prev, (-1,))
        solid = (q >= GRAIN_Q_MIN) & (
            temperature < LIQUIDUS_TEMPERATURE_K
        )
        denominator = jnp.sum(ever)
        numerator = jnp.sum(solid & ever)
        fraction = numerator / jnp.maximum(denominator, 1)
        return fraction, numerator, denominator, jnp.max(temperature)

    def host_frame(value, step):
        state_host, owner_host, ambiguous_host, ever_liquid_host = jax.device_get(
            (value[0], value[1], value[2], value[4])
        )
        q_host = np.sum(np.asarray(state_host.eta) ** 2, axis=1)
        return {
            "step": int(step),
            "owner": np.asarray(owner_host, dtype=np.int32),
            "ambiguous": np.asarray(ambiguous_host, dtype=bool),
            "ever_liquid": np.asarray(ever_liquid_host, dtype=bool),
            "dominant_orientation": np.argmax(
                np.asarray(state_host.eta), axis=1
            ).astype(np.int16),
            "q": q_host.astype(np.float32),
            "temperature": np.asarray(
                state_host.temperature_prev, dtype=np.float32
            ),
        }

    frames = []
    checks = []
    consecutive = 0
    converged = False
    actual_steps = 0
    laser_off_step = int(round(LASER_OFF_TIME_S / DT_S))
    for start in range(0, int(n_steps), segment):
        carry = run_segment(carry, jnp.asarray(start, dtype=jnp.int32))
        actual_steps = start + segment
        if frame_stride is not None and actual_steps % int(frame_stride) == 0:
            frames.append(host_frame(carry, actual_steps))
        if resolidification_gate and actual_steps >= laser_off_step:
            fraction, numerator, denominator, maximum_temperature = (
                jax.device_get(convergence_metrics(carry))
            )
            row = {
                "step": int(actual_steps),
                "time_s": float(actual_steps * DT_S),
                "resolidified_fraction": float(fraction),
                "resolidified_cells": int(numerator),
                "ever_liquid_cells": int(denominator),
                "maximum_temperature_K": float(maximum_temperature),
            }
            checks.append(row)
            consecutive = (
                consecutive + 1
                if row["resolidified_fraction"]
                >= RESOLIDIFICATION_FRACTION_MIN
                else 0
            )
            if consecutive >= RESOLIDIFICATION_CONSECUTIVE_CHECKS:
                converged = True
                break

    if frame_stride is not None and (
        not frames or int(frames[-1]["step"]) != actual_steps
    ):
        frames.append(host_frame(carry, actual_steps))

    host = jax.device_get(carry)
    state = host[0]
    owner = np.asarray(host[1], dtype=np.int32)
    ambiguous = np.asarray(host[2], dtype=bool)
    ever_liquid = np.asarray(host[4], dtype=bool)
    implanted = np.asarray(host[5], dtype=bool)[: stencil.num_sites]
    event_steps = np.asarray(host[6], dtype=np.int32)[: stencil.num_sites]
    written_cells = np.asarray(host[7], dtype=np.int32)[: stencil.num_sites]
    descendant_200 = np.asarray(host[8], dtype=np.int32)[: stencil.num_sites]
    descendant_500 = np.asarray(host[9], dtype=np.int32)[: stencil.num_sites]
    eta = np.asarray(state.eta)
    temperature = np.asarray(state.temperature_prev)
    q = np.sum(eta**2, axis=1)
    final_solid = (q >= GRAIN_Q_MIN) & (
        temperature < LIQUIDUS_TEMPERATURE_K
    )
    shape = tuple(int(value) for value in model.grid_shape)
    spacing_zyx_um = tuple(
        1000.0 * float(value) for value in model.spacing[::-1]
    )
    ever_count = int(np.count_nonzero(ever_liquid))
    resolidified_count = int(np.count_nonzero(final_solid & ever_liquid))
    final_resolidified_fraction = resolidified_count / max(ever_count, 1)
    melt = {
        key: value.item()
        for key, value in jax.device_get(
            melt_envelope_metrics(
                jnp.asarray(ever_liquid), model.grid_shape, model.spacing
            )
        ).items()
    }
    cet, section_rows = strict_cet_metrics(
        owner.reshape(shape),
        ambiguous.reshape(shape),
        final_solid.reshape(shape),
        ever_liquid.reshape(shape),
        maximum_initial_owner,
        spacing_zyx_um,
    )
    site_ids_host = np.asarray(site_owner_ids)[: stencil.num_sites]
    surviving_ids = set(int(value) for value in np.unique(owner[final_solid]))
    survived = np.asarray(
        [int(value) in surviving_ids for value in site_ids_host], dtype=bool
    )
    fired = np.asarray(state.hard.fired, dtype=bool)[: stencil.num_sites]
    captured = np.asarray(state.hard.captured, dtype=bool)[: stencil.num_sites]
    support_counts_host = np.asarray(support_counts)[: stencil.num_sites]
    lifecycle_rows = []
    for site_id in range(stencil.num_sites):
        lifecycle_rows.append(
            {
                "site_id": site_id,
                "linear_index": int(np.asarray(case["bank"].site_linear_indices)[site_id]),
                "raw_event": bool(fired[site_id]),
                "implanted": bool(implanted[site_id]),
                "captured": bool(captured[site_id]),
                "preempted": bool(fired[site_id] and not implanted[site_id]),
                "survived": bool(survived[site_id]),
                "event_step": int(event_steps[site_id]),
                "written_support_cells": int(written_cells[site_id]),
                "support_cells": int(support_counts_host[site_id]),
                "written_support_fraction": float(
                    written_cells[site_id] / max(support_counts_host[site_id], 1)
                ),
                "descendant_cells_plus_200": int(descendant_200[site_id]),
                "descendant_cells_plus_500": int(descendant_500[site_id]),
            }
        )
    report = {
        "parameter_name": case["parameter_name"],
        "grid": case["grid"],
        "grid_shape_zyx": list(shape),
        "spacing_zyx_um": list(spacing_zyx_um),
        "density_m3": float(case["bank"].proposal_density_m3),
        "radius_um": float(case["sphere_config"].radius_um),
        "power_W": float(case["power_W"]),
        "scan_velocity_mm_per_s": float(case["scan_velocity_mm_per_s"]),
        "maximum_initial_owner": int(maximum_initial_owner),
        "lifecycle": {
            "site_count": int(stencil.num_sites),
            "raw_event_count": int(np.count_nonzero(fired)),
            "implanted_count": int(np.count_nonzero(implanted)),
            "captured_count": int(np.count_nonzero(captured)),
            "preempted_count": int(np.count_nonzero(fired & ~implanted)),
            "survived_count": int(np.count_nonzero(survived)),
        },
        "cet": cet,
        "melt_pool": melt,
        "resolidification": {
            "gate_enabled": bool(resolidification_gate),
            "converged": bool(converged),
            "minimum_fraction": RESOLIDIFICATION_FRACTION_MIN,
            "consecutive_checks_required": RESOLIDIFICATION_CONSECUTIVE_CHECKS,
            "check_stride_steps": RESOLIDIFICATION_CHECK_STRIDE_STEPS,
            "maximum_steps": int(n_steps),
            "actual_steps": int(actual_steps),
            "actual_time_s": float(actual_steps * DT_S),
            "final_fraction": float(final_resolidified_fraction),
            "resolidified_cells": resolidified_count,
            "ever_liquid_cells": ever_count,
            "checks": checks,
        },
        "finite": bool(np.all(np.isfinite(eta))),
        "elapsed_seconds": time.perf_counter() - started,
        "devices": [str(device) for device in jax.devices()],
    }
    result = {
        "report": report,
        "section_rows": section_rows,
        "lifecycle_rows": lifecycle_rows,
        "owner": owner,
        "ambiguous": ambiguous,
        "ever_liquid": ever_liquid,
        "final_solid": final_solid,
        "dominant_orientation": np.argmax(eta, axis=1).astype(np.int16),
        "q": q.astype(np.float32),
        "temperature": temperature.astype(np.float32),
        "frames": frames,
    }
    if output_dir is not None:
        output_dir = Path(output_dir)
        reports = output_dir / "reports"
        arrays = output_dir / "numpy"
        reports.mkdir(parents=True, exist_ok=True)
        arrays.mkdir(parents=True, exist_ok=True)
        (reports / "report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        _write_csv(reports / "cet_sections.csv", section_rows)
        _write_csv(reports / "lifecycle.csv", lifecycle_rows)
        np.savez_compressed(
            arrays / "final_lineage.npz",
            owner=owner,
            ambiguous=ambiguous,
            ever_liquid=ever_liquid,
            final_solid=final_solid,
            dominant_orientation=result["dominant_orientation"],
            q=result["q"],
            temperature=result["temperature"],
        )
    return result


def radius_site_rows(result, selected_sites):
    """Convert a three-site lineage result into radius-gate rows."""
    if len(selected_sites) != len(result["lifecycle_rows"]):
        raise ValueError("selected site count does not match radius result")
    rows = []
    for selected, lifecycle in zip(selected_sites, result["lifecycle_rows"]):
        count_200 = int(lifecycle["descendant_cells_plus_200"])
        count_500 = int(lifecycle["descendant_cells_plus_500"])
        rows.append(
            {
                "parameter_name": result["report"]["parameter_name"],
                "radius_um": result["report"]["radius_um"],
                "clearance_class": selected["clearance_class"],
                "site_id": lifecycle["site_id"],
                "linear_index": lifecycle["linear_index"],
                "raw_event": lifecycle["raw_event"],
                "implanted": lifecycle["implanted"],
                "descendant_cells_plus_200": count_200,
                "descendant_cells_plus_500": count_500,
                "site_pass": bool(
                    lifecycle["implanted"]
                    and count_500 > 0
                    and count_500 >= count_200
                ),
            }
        )
    return rows
