"""Isolate Euler segmentation caused by rejected continuous attempts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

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
    EXPECTED_ALPHA0_LOSS,
    EXPECTED_ALPHA0125_LOSS,
    EXPECTED_FIRED_COUNT,
    _comparison_record,
    _event_record,
    _validate_attempt_stream,
)


ALPHAS = (0.0, 0.125)
EXPECTED_ATTEMPTS = (664, 667)
EXPECTED_REJECTED = (462, 465)


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _path_point(report, alpha):
    values = [
        value
        for value in report["points"]
        if float(value["alpha"]) == float(alpha)
    ]
    if len(values) != 1:
        raise RuntimeError(f"path report has {len(values)} alpha={alpha} points")
    return values[0]


def _validate_inputs(path_report, boundary_report):
    if not path_report["path_fired_set_and_order_stable"]:
        raise RuntimeError("path fired set/order is not stable")
    points = tuple(_path_point(path_report, alpha) for alpha in ALPHAS)
    expected_losses = (EXPECTED_ALPHA0_LOSS, EXPECTED_ALPHA0125_LOSS)
    for point, expected_loss in zip(points, expected_losses, strict=True):
        if int(point["fired_event_count"]) != EXPECTED_FIRED_COUNT:
            raise RuntimeError("path point fired count changed")
        if not np.isclose(
            float(point["continuous_hard_loss"]),
            expected_loss,
            rtol=LOSS_RTOL,
            atol=LOSS_ATOL,
        ):
            raise RuntimeError("path point loss changed")
    if points[0]["fired_ids"] != points[1]["fired_ids"]:
        raise RuntimeError("path point fired IDs differ")
    if points[0]["complete_firing_order"] != points[1][
        "complete_firing_order"
    ]:
        raise RuntimeError("path point firing order differs")

    if not boundary_report["attribution_valid"]:
        raise RuntimeError("boundary-PF input attribution was invalid")
    for key, expected_loss, expected_attempts in (
        ("A_alpha0_baseline", EXPECTED_ALPHA0_LOSS, EXPECTED_ATTEMPTS[0]),
        (
            "B_alpha0125_baseline",
            EXPECTED_ALPHA0125_LOSS,
            EXPECTED_ATTEMPTS[1],
        ),
    ):
        value = boundary_report[key]
        if not np.isclose(
            float(value["loss"]),
            expected_loss,
            rtol=LOSS_RTOL,
            atol=LOSS_ATOL,
        ):
            raise RuntimeError(f"{key} loss changed")
        if int(value["processed_attempt_count"]) != expected_attempts:
            raise RuntimeError(f"{key} attempt count changed")
        if int(value["fired_count"]) != EXPECTED_FIRED_COUNT:
            raise RuntimeError(f"{key} fired count changed")
    return points


def _attempt_fired_labels(record):
    event_ids = record["attempt_event_ids"]
    fractions = record["attempt_fractions"]
    valid = record["attempt_valid"]
    labels = np.zeros(valid.shape, dtype=bool)
    for event_id in record["fired_ids"]:
        interval = int(record["interval_by_id"][event_id])
        fraction = float(record["fraction_by_id"][event_id])
        matches = (
            valid[interval]
            & (event_ids[interval] == event_id)
            & np.isclose(
                fractions[interval], fraction, rtol=0.0, atol=1.0e-6
            )
        )
        slots = np.flatnonzero(matches)
        if slots.size != 1:
            raise RuntimeError(
                f"fired event {event_id} has {slots.size} matching attempts"
            )
        labels[interval, slots[0]] = True
    if int(np.count_nonzero(labels)) != EXPECTED_FIRED_COUNT:
        raise RuntimeError("per-attempt fired labels do not close")
    if np.any(labels & (~valid)):
        raise RuntimeError("an invalid attempt slot was labeled fired")
    return labels


def _neutral_record(device_result, q, name, accepted, baseline):
    record = _event_record(device_result, q, name, accepted)
    _validate_attempt_stream(record, require_arrays=False)
    _, aux = jax.device_get(device_result)
    diagnostics = aux[-1]
    comparison = _comparison_record(record, baseline)
    comparison.update(
        {
            "baseline_fired_eligibility_failures": int(
                np.asarray(
                    diagnostics["baseline_fired_eligibility_failures"]
                )
            ),
            "baseline_rejected_became_eligible": int(
                np.asarray(
                    diagnostics["baseline_rejected_became_eligible"]
                )
            ),
        }
    )
    return record, comparison


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    path_report = _load_json(arguments.path_smoothness)
    boundary_report = _load_json(arguments.boundary_pf_integration)
    points = _validate_inputs(path_report, boundary_report)
    q_values = tuple(
        np.asarray(point["q"], dtype=np.float32) for point in points
    )

    problem = build_poc_problem(arguments.tesr)
    target = prepare_target(arguments.target)
    normalization = _load_json(arguments.normalization)
    scales = {
        "vgg": float(normalization["vgg"]),
        "mask": float(normalization["mask"]),
    }
    configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")
    accepted = int(problem["bank"].accepted_count)

    baseline_forward = make_continuous_hard_forward(
        problem,
        target,
        scales,
        CAPACITY,
        return_event_diagnostics=True,
        return_attempt_stream=True,
    )
    baseline_compiled = jax.jit(baseline_forward).lower(
        jnp.asarray(q_values[0])
    ).compile()
    baseline_records = []
    fired_labels = []
    for index, (q, expected_loss, expected_attempts) in enumerate(
        zip(q_values, (EXPECTED_ALPHA0_LOSS, EXPECTED_ALPHA0125_LOSS), EXPECTED_ATTEMPTS, strict=True)
    ):
        record = _event_record(
            baseline_compiled(jnp.asarray(q)),
            q,
            f"baseline_alpha_{ALPHAS[index]}",
            accepted,
        )
        _validate_attempt_stream(record, require_arrays=True)
        if not np.isclose(
            record["loss"], expected_loss, rtol=LOSS_RTOL, atol=LOSS_ATOL
        ):
            raise RuntimeError("baseline loss changed")
        if record["processed_attempt_count"] != expected_attempts:
            raise RuntimeError("baseline attempt count changed")
        labels = _attempt_fired_labels(record)
        rejected = record["processed_attempt_count"] - int(
            np.count_nonzero(labels)
        )
        if rejected != EXPECTED_REJECTED[index]:
            raise RuntimeError("baseline rejected-attempt count changed")
        baseline_records.append(record)
        fired_labels.append(labels)
    if not np.array_equal(
        baseline_records[0]["fired"], baseline_records[1]["fired"]
    ) or not np.array_equal(
        baseline_records[0]["sequence"], baseline_records[1]["sequence"]
    ):
        raise RuntimeError("baseline fired set/order changed")

    neutral_forward = make_continuous_hard_forward(
        problem,
        target,
        scales,
        CAPACITY,
        return_event_diagnostics=True,
        replay_attempt_stream=True,
        neutralize_rejected_attempt_segmentation=True,
    )
    baseline0 = baseline_records[0]
    neutral_compiled = jax.jit(neutral_forward).lower(
        jnp.asarray(q_values[0]),
        jnp.asarray(baseline0["attempt_event_ids"], dtype=jnp.int32),
        jnp.asarray(baseline0["attempt_fractions"], dtype=jnp.float32),
        jnp.asarray(baseline0["attempt_valid"], dtype=bool),
        jnp.asarray(baseline0["fired"], dtype=bool),
        jnp.asarray(fired_labels[0], dtype=bool),
    ).compile()

    neutral_records = []
    neutral_outputs = []
    for index, (q, baseline, labels) in enumerate(
        zip(q_values, baseline_records, fired_labels, strict=True)
    ):
        device_result = neutral_compiled(
            jnp.asarray(q),
            jnp.asarray(baseline["attempt_event_ids"], dtype=jnp.int32),
            jnp.asarray(baseline["attempt_fractions"], dtype=jnp.float32),
            jnp.asarray(baseline["attempt_valid"], dtype=bool),
            jnp.asarray(baseline["fired"], dtype=bool),
            jnp.asarray(labels, dtype=bool),
        )
        record, comparison = _neutral_record(
            device_result,
            q,
            f"rejected_neutral_alpha_{ALPHAS[index]}",
            accepted,
            baseline,
        )
        neutral_records.append(record)
        neutral_outputs.append(comparison)

    attribution_valid = all(
        value["fired_count"] == EXPECTED_FIRED_COUNT
        and value["written_count"] == EXPECTED_FIRED_COUNT
        and value["fired_ids_match_baseline"]
        and value["complete_order_match_baseline"]
        and value["continuous_times_match_baseline"]
        and value["processed_attempt_count"] == expected_attempts
        and value["baseline_fired_eligibility_failures"] == 0
        for value, expected_attempts in zip(
            neutral_outputs, EXPECTED_ATTEMPTS, strict=True
        )
    )
    a_loss = baseline_records[0]["loss"]
    b_loss = baseline_records[1]["loss"]
    c_loss = neutral_records[0]["loss"]
    d_loss = neutral_records[1]["loss"]
    baseline_jump = b_loss - a_loss
    neutral_jump = d_loss - c_loss
    report = {
        "scope": "fixed_baseline_attempt_labels_diagnostic_replay",
        "alpha0": {
            "q": q_values[0].astype(float).tolist(),
            "baseline_loss": a_loss,
            "neutral_loss": c_loss,
            "total_attempts": EXPECTED_ATTEMPTS[0],
            "fired_attempts": EXPECTED_FIRED_COUNT,
            "rejected_attempts": EXPECTED_REJECTED[0],
            "neutral_validation": neutral_outputs[0],
        },
        "alpha0125": {
            "q": q_values[1].astype(float).tolist(),
            "baseline_loss": b_loss,
            "neutral_loss": d_loss,
            "total_attempts": EXPECTED_ATTEMPTS[1],
            "fired_attempts": EXPECTED_FIRED_COUNT,
            "rejected_attempts": EXPECTED_REJECTED[1],
            "neutral_validation": neutral_outputs[1],
        },
        "A_alpha0_baseline": a_loss,
        "B_alpha0125_baseline": b_loss,
        "C_alpha0_rejected_neutral": c_loss,
        "D_alpha0125_rejected_neutral": d_loss,
        "baseline_jump": baseline_jump,
        "neutral_jump": neutral_jump,
        "jump_change": neutral_jump - baseline_jump,
        "rejected_attempt_count_difference": (
            EXPECTED_REJECTED[1] - EXPECTED_REJECTED[0]
        ),
        "attribution_valid": attribution_valid,
        "interpretation": (
            "manual_jump_comparison_required"
            if attribution_valid
            else "invalid_or_inconclusive"
        ),
        "rejected_trial_eta_and_time_discarded": True,
        "hard_lifecycle_updates_retained": True,
        "fixed_baseline_labels_not_new_production": True,
    }
    _write_json(reports / "rejected_attempt_segmentation.json", report)
    print(
        json.dumps(
            {
                "event": "complete",
                "A": a_loss,
                "B": b_loss,
                "C": c_loss,
                "D": d_loss,
                "baseline_jump": baseline_jump,
                "neutral_jump": neutral_jump,
                "jump_change": neutral_jump - baseline_jump,
                "attribution_valid": attribution_valid,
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
    value.add_argument("--path-smoothness", type=Path, required=True)
    value.add_argument("--boundary-pf-integration", type=Path, required=True)
    value.add_argument("--output-dir", type=Path, required=True)
    return value


if __name__ == "__main__":
    run(parser().parse_args())
