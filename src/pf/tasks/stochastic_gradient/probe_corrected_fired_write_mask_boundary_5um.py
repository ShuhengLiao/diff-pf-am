"""Audit hard implantation write-mask changes at the corrected Adam jump."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    build_compact_sphere_stencil,
)
from src.pf.ss316l_design.roi_vgg_design import configure_vgg_target
from src.pf.tasks.audit_ss316l_recover_q13_to_4r_events_5um import (
    LOSS_ATOL,
    LOSS_RTOL,
)
from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import (
    build_poc_problem,
    prepare_target,
)
from src.pf.tasks.stochastic_gradient.continuous_time_hard_forward_5um import (
    make_continuous_hard_forward,
)
from src.pf.tasks.stochastic_gradient.probe_continuous_boundary_pf_integration_5um import (
    CAPACITY,
)
from src.pf.tasks.stochastic_gradient.probe_corrected_fired_boundary_integration_5um import (
    EXPECTED_EVENT_BOUNDARIES,
    SOURCE_ALPHA,
    DESTINATION_ALPHA,
    _comparison,
    _default_contract,
    _event_record,
    _load_json,
    _point,
    _validate_input,
)
from src.pf.tasks.stochastic_gradient.probe_rejected_attempt_segmentation_5um import (
    _attempt_fired_labels,
)


EXPECTED_FIRED_COUNT = 202


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _validate_boundary_report(report, source_loss, destination_loss):
    if not report["attribution_valid"]:
        raise RuntimeError("fired-boundary attribution input was invalid")
    for key, expected in (
        ("A_alpha0625_baseline", source_loss),
        ("B_alpha075_baseline", destination_loss),
    ):
        value = report[key]
        if not np.isclose(
            float(value["loss"]), expected, rtol=LOSS_RTOL, atol=LOSS_ATOL
        ):
            raise RuntimeError(f"{key} loss changed")
        if int(value["fired_count"]) != EXPECTED_FIRED_COUNT:
            raise RuntimeError(f"{key} fired count changed")
        if int(value["written_count"]) != EXPECTED_FIRED_COUNT:
            raise RuntimeError(f"{key} written count changed")


def _mask_record(device_result, q, name, accepted, num_offsets):
    record = _event_record(device_result, q, name, accepted)
    _, aux = jax.device_get(device_result)
    diagnostics = aux[-1]
    masks = np.asarray(diagnostics["implantation_write_masks"], dtype=bool)
    if masks.shape != (accepted, num_offsets):
        raise RuntimeError(f"{name} write masks have the wrong shape")
    if np.any(masks[~record["fired"]]):
        raise RuntimeError(f"{name} stores masks for non-fired events")
    if np.any(np.count_nonzero(masks[record["fired"]], axis=1) == 0):
        raise RuntimeError(f"{name} has an empty fired-event write mask")
    record["write_masks"] = masks
    record["baseline_fired_eligibility_failures"] = int(
        np.asarray(diagnostics.get("baseline_fired_eligibility_failures", 0))
    )
    record["baseline_rejected_became_eligible"] = int(
        np.asarray(diagnostics.get("baseline_rejected_became_eligible", 0))
    )
    return record


def _mask_change_records(source, destination, stencil):
    fired_ids = source["fired_ids"]
    source_masks = source["write_masks"][fired_ids]
    destination_masks = destination["write_masks"][fired_ids]
    changed = np.any(source_masks != destination_masks, axis=1)
    changed_ids = fired_ids[changed]
    rows = []
    targets = np.asarray(stencil.target_cell_indices, dtype=np.int64)
    for event_id in changed_ids:
        source_mask = source["write_masks"][event_id]
        destination_mask = destination["write_masks"][event_id]
        added = np.flatnonzero((~source_mask) & destination_mask)
        removed = np.flatnonzero(source_mask & (~destination_mask))
        rows.append(
            {
                "event_id": int(event_id),
                "source_written_offset_count": int(np.count_nonzero(source_mask)),
                "destination_written_offset_count": int(
                    np.count_nonzero(destination_mask)
                ),
                "symmetric_difference_count": int(
                    np.count_nonzero(source_mask != destination_mask)
                ),
                "added_offsets": added.astype(int).tolist(),
                "added_target_cells": targets[event_id, added].astype(int).tolist(),
                "removed_offsets": removed.astype(int).tolist(),
                "removed_target_cells": targets[event_id, removed].astype(int).tolist(),
            }
        )
    return changed_ids.astype(np.int32), rows


def _replay_inputs(record, fired_labels, force_events, source_masks):
    return (
        jnp.asarray(record["q"], dtype=jnp.float32),
        jnp.asarray(record["attempt_event_ids"], dtype=jnp.int32),
        jnp.asarray(record["attempt_fractions"], dtype=jnp.float32),
        jnp.asarray(record["attempt_valid"], dtype=bool),
        jnp.asarray(record["fired"], dtype=bool),
        jnp.asarray(fired_labels, dtype=bool),
        jnp.asarray(source_masks, dtype=bool),
        jnp.asarray(force_events, dtype=bool),
    )


def _replay_output(record, baseline, forced_ids):
    comparison = _comparison(record, baseline)
    comparison.update(
        {
            "forced_event_count": int(len(forced_ids)),
            "forced_event_ids": np.asarray(forced_ids, dtype=int).tolist(),
            "baseline_fired_eligibility_failures": record[
                "baseline_fired_eligibility_failures"
            ],
            "baseline_rejected_became_eligible": record[
                "baseline_rejected_became_eligible"
            ],
        }
    )
    return comparison


def _validate_replay(record, baseline, forced_ids, source_masks):
    comparison = _comparison(record, baseline)
    if not (
        comparison["attempt_stream_matches_baseline"]
        and comparison["fired_ids_match_baseline"]
        and comparison["complete_order_matches_baseline"]
        and comparison["continuous_times_match_baseline"]
    ):
        raise RuntimeError(f"{record['name']} changed its locked event stream")
    if record["fired_ids"].size != EXPECTED_FIRED_COUNT:
        raise RuntimeError(f"{record['name']} fired count changed")
    if np.count_nonzero(record["written"]) != EXPECTED_FIRED_COUNT:
        raise RuntimeError(f"{record['name']} written count changed")
    if record["baseline_fired_eligibility_failures"] != 0:
        raise RuntimeError(f"{record['name']} has fired eligibility failures")
    forced_ids = np.asarray(forced_ids, dtype=np.int32)
    if forced_ids.size and not np.array_equal(
        record["write_masks"][forced_ids], source_masks[forced_ids]
    ):
        raise RuntimeError(f"{record['name']} did not apply the requested masks")


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    first_jump = _load_json(arguments.corrected_first_jump)
    source_point, destination_point = _validate_input(first_jump)
    source_loss = float(source_point["corrected_continuous_loss"])
    destination_loss = float(destination_point["corrected_continuous_loss"])
    _validate_boundary_report(
        _load_json(arguments.fired_boundary_integration),
        source_loss,
        destination_loss,
    )
    source_q = np.asarray(source_point["q"], dtype=np.float32)
    destination_q = np.asarray(destination_point["q"], dtype=np.float32)

    problem = build_poc_problem(arguments.tesr)
    target = prepare_target(arguments.target)
    normalization = _load_json(arguments.normalization)
    scales = {
        "vgg": float(normalization["vgg"]),
        "mask": float(normalization["mask"]),
    }
    configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")
    accepted = int(problem["bank"].accepted_count)
    stencil = build_compact_sphere_stencil(
        problem["config"], problem["bank"], problem["sphere_config"]
    )

    baseline_forward = make_continuous_hard_forward(
        problem,
        target,
        scales,
        CAPACITY,
        return_event_diagnostics=True,
        return_attempt_stream=True,
        return_write_masks=True,
    )
    replay_forward = make_continuous_hard_forward(
        problem,
        target,
        scales,
        CAPACITY,
        return_event_diagnostics=True,
        return_attempt_stream=True,
        return_write_masks=True,
        replay_attempt_stream=True,
        neutralize_rejected_attempt_segmentation=True,
        force_write_masks=True,
    )
    default_forward = make_continuous_hard_forward(
        problem, target, scales, CAPACITY
    )
    q_sample = jnp.asarray(source_q, dtype=jnp.float32)
    baseline_compiled = jax.jit(baseline_forward).lower(q_sample).compile()
    default_compiled = jax.jit(default_forward).lower(q_sample).compile()

    baselines = []
    for name, q, expected_loss in (
        ("A_alpha0625_baseline", source_q, source_loss),
        ("B_alpha075_baseline", destination_q, destination_loss),
    ):
        record = _mask_record(
            baseline_compiled(jnp.asarray(q, dtype=jnp.float32)),
            q,
            name,
            accepted,
            stencil.num_offsets,
        )
        if not np.isclose(
            record["loss"], expected_loss, rtol=LOSS_RTOL, atol=LOSS_ATOL
        ):
            raise RuntimeError(f"{name} loss changed")
        baselines.append(record)
    source, destination = baselines
    _default_contract(default_compiled(q_sample), source, accepted)
    if not np.array_equal(source["fired"], destination["fired"]):
        raise RuntimeError("baseline fired IDs changed")
    if not np.array_equal(source["sequence"], destination["sequence"]):
        raise RuntimeError("baseline firing order changed")

    changed_ids, changed_records = _mask_change_records(
        source, destination, stencil
    )
    boundary_ids = np.asarray(
        sorted(EXPECTED_EVENT_BOUNDARIES), dtype=np.int32
    )
    changed_boundary_ids = np.intersect1d(
        changed_ids, boundary_ids, assume_unique=True
    )
    source_labels = _attempt_fired_labels(source)
    destination_labels = _attempt_fired_labels(destination)
    source_force = np.asarray(source["fired"], dtype=bool)
    boundary_force = np.zeros((accepted,), dtype=bool)
    boundary_force[boundary_ids] = True
    changed_force = np.zeros((accepted,), dtype=bool)
    changed_force[changed_ids] = True
    source_masks = source["write_masks"]

    sample_inputs = _replay_inputs(
        source, source_labels, source_force, source_masks
    )
    replay_compiled = jax.jit(replay_forward).lower(*sample_inputs).compile()

    c_record = _mask_record(
        replay_compiled(*sample_inputs),
        source_q,
        "C_source_self_mask_replay",
        accepted,
        stencil.num_offsets,
    )
    _validate_replay(c_record, source, source["fired_ids"], source_masks)
    if not np.isclose(
        c_record["loss"], source["loss"], rtol=LOSS_RTOL, atol=LOSS_ATOL
    ):
        raise RuntimeError("source self-mask replay did not reproduce A")
    if not np.array_equal(c_record["write_masks"], source_masks):
        raise RuntimeError("source self-mask replay masks changed")

    d_inputs = _replay_inputs(
        destination, destination_labels, boundary_force, source_masks
    )
    d_record = _mask_record(
        replay_compiled(*d_inputs),
        destination_q,
        "D_destination_six_source_masks",
        accepted,
        stencil.num_offsets,
    )
    _validate_replay(d_record, destination, boundary_ids, source_masks)

    selectors_identical = np.array_equal(boundary_force, changed_force)
    if selectors_identical:
        e_record = d_record
    else:
        e_inputs = _replay_inputs(
            destination, destination_labels, changed_force, source_masks
        )
        e_record = _mask_record(
            replay_compiled(*e_inputs),
            destination_q,
            "E_destination_all_changed_source_masks",
            accepted,
            stencil.num_offsets,
        )
        _validate_replay(e_record, destination, changed_ids, source_masks)

    a_loss = source["loss"]
    b_loss = destination["loss"]
    c_loss = c_record["loss"]
    d_loss = d_record["loss"]
    e_loss = e_record["loss"]
    report = {
        "scope": "fixed_attempt_fired_timing_order_hard_write_mask_attribution",
        "alphas": [SOURCE_ALPHA, DESTINATION_ALPHA],
        "boundary_event_ids": boundary_ids.astype(int).tolist(),
        "baseline": {
            "A_alpha0625_loss": a_loss,
            "B_alpha075_loss": b_loss,
            "fired_count": int(source["fired_ids"].size),
            "fired_ids_identical": True,
            "complete_order_identical": True,
        },
        "write_mask_changes": {
            "changed_event_count": int(changed_ids.size),
            "changed_event_ids": changed_ids.astype(int).tolist(),
            "changed_boundary_event_count": int(changed_boundary_ids.size),
            "changed_boundary_event_ids": changed_boundary_ids.astype(int).tolist(),
            "events": changed_records,
        },
        "C_source_self_mask_replay": _replay_output(
            c_record, source, source["fired_ids"]
        ),
        "D_destination_six_source_masks": _replay_output(
            d_record, destination, boundary_ids
        ),
        "E_destination_all_changed_source_masks": _replay_output(
            e_record, destination, changed_ids
        ),
        "E_reused_D": bool(selectors_identical),
        "losses": {
            "A": a_loss,
            "B": b_loss,
            "C": c_loss,
            "D": d_loss,
            "E": e_loss,
        },
        "baseline_jump": b_loss - a_loss,
        "six_mask_frozen_jump": d_loss - a_loss,
        "all_changed_mask_frozen_jump": e_loss - a_loss,
        "six_mask_restoration": b_loss - d_loss,
        "all_changed_mask_restoration": b_loss - e_loss,
        "attribution_valid": True,
        "interpretation": "manual_write_mask_attribution_required",
        "interpretation_scope": (
            "Under fixed attempt, fired, timing, and order choices, this audit "
            "tests whether hard write-mask differences explain the loss jump; "
            "it does not identify the upstream cause of those mask differences."
        ),
        "default_forward_contract_unchanged": True,
        "temperature_replay_omitted_as_algebraically_equivalent": True,
        "no_gradient_optimizer_or_forward_physics_change": True,
    }
    _write_json(
        reports / "corrected_fired_write_mask_boundary.json", report
    )
    print(
        json.dumps(
            {
                "event": "complete",
                "A": a_loss,
                "B": b_loss,
                "C": c_loss,
                "D": d_loss,
                "E": e_loss,
                "changed_event_count": int(changed_ids.size),
                "changed_boundary_event_count": int(changed_boundary_ids.size),
                "baseline_jump": report["baseline_jump"],
                "six_mask_frozen_jump": report["six_mask_frozen_jump"],
                "all_changed_mask_frozen_jump": report[
                    "all_changed_mask_frozen_jump"
                ],
                "attribution_valid": True,
            }
        ),
        flush=True,
    )


def parser():
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument(
        "--tesr",
        type=Path,
        default=Path("data/neper/ex2_full_5um/raster.tesr"),
    )
    value.add_argument("--target", type=Path, required=True)
    value.add_argument("--normalization", type=Path, required=True)
    value.add_argument("--corrected-first-jump", type=Path, required=True)
    value.add_argument(
        "--fired-boundary-integration", type=Path, required=True
    )
    value.add_argument("--output-dir", type=Path, required=True)
    return value


if __name__ == "__main__":
    run(parser().parse_args())
