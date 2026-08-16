"""Recheck update 4 to 5 after rejecting attempt-only PF segmentation."""

from __future__ import annotations

import argparse
import json
import time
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
    _event_record,
    _validate_attempt_stream,
)


ALPHAS = tuple(index / 8.0 for index in range(9))
EXPECTED_CORRECTED_ALPHA0 = 1.3123482465744019
EXPECTED_CORRECTED_ALPHA0125 = 1.3123445510864258
EXPECTED_LEGACY_ALPHA0 = 1.303039789199829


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


def _validate_inputs(path_report, audit_report):
    if not path_report["path_fired_set_and_order_stable"]:
        raise RuntimeError("legacy path fired set/order is not stable")
    source = _path_point(path_report, 0.0)
    destination = _path_point(path_report, 1.0)
    if not audit_report["attribution_valid"]:
        raise RuntimeError("rejected-attempt audit attribution was invalid")
    if not np.isclose(
        float(audit_report["C_alpha0_rejected_neutral"]),
        EXPECTED_CORRECTED_ALPHA0,
        rtol=LOSS_RTOL,
        atol=LOSS_ATOL,
    ):
        raise RuntimeError("alpha=0 corrected reference changed")
    if not np.isclose(
        float(audit_report["D_alpha0125_rejected_neutral"]),
        EXPECTED_CORRECTED_ALPHA0125,
        rtol=LOSS_RTOL,
        atol=LOSS_ATOL,
    ):
        raise RuntimeError("alpha=0.125 corrected reference changed")
    for key in ("alpha0", "alpha0125"):
        validation = audit_report[key]["neutral_validation"]
        if (
            int(validation["fired_count"]) != 202
            or int(validation["written_count"]) != 202
            or int(validation["baseline_fired_eligibility_failures"]) != 0
        ):
            raise RuntimeError("rejected-attempt audit structure changed")
    return (
        np.asarray(source["q"], dtype=np.float32),
        np.asarray(destination["q"], dtype=np.float32),
    )


def _interpolated_q(source, destination, alpha):
    return np.asarray(
        source.astype(np.float64)
        + np.float64(alpha)
        * (destination.astype(np.float64) - source.astype(np.float64)),
        dtype=np.float32,
    )


def _point_output(record, reference):
    same_ids = np.array_equal(record["fired"], reference["fired"])
    same_order = np.array_equal(record["sequence"], reference["sequence"])
    fired_count = int(record["fired_ids"].size)
    rejected_count = record["processed_attempt_count"] - fired_count
    return {
        "alpha": float(record["alpha"]),
        "q": record["q"].astype(float).tolist(),
        "P_W": float(record["process"][0]),
        "v_mm_per_s": float(record["process"][1]),
        "corrected_continuous_hard_loss": record["loss"],
        "total_attempts": record["processed_attempt_count"],
        "fired_attempts": fired_count,
        "rejected_attempts": rejected_count,
        "written_events": int(np.count_nonzero(record["written"])),
        "fired_ids": record["fired_ids"].astype(int).tolist(),
        "complete_firing_order": record["sequence"].astype(int).tolist(),
        "fired_ids_identical_to_alpha0": bool(same_ids),
        "complete_order_identical_to_alpha0": bool(same_order),
    }


def _default_result(device_result):
    loss_device, aux_device = device_result
    loss_device.block_until_ready()
    loss, aux = jax.device_get((loss_device, aux_device))
    if len(aux) != 7:
        raise RuntimeError("default continuous aux contract changed")
    return float(np.asarray(loss)), tuple(np.asarray(value) for value in aux)


def _timed_once(compiled, q):
    start = time.perf_counter()
    result = compiled(jnp.asarray(q, dtype=jnp.float32))
    result[0].block_until_ready()
    return time.perf_counter() - start, result


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    path_report = _load_json(arguments.path_smoothness)
    audit_report = _load_json(arguments.rejected_attempt_audit)
    q4, q5 = _validate_inputs(path_report, audit_report)

    problem = build_poc_problem(arguments.tesr)
    target = prepare_target(arguments.target)
    normalization = _load_json(arguments.normalization)
    scales = {
        "vgg": float(normalization["vgg"]),
        "mask": float(normalization["mask"]),
    }
    configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")
    accepted = int(problem["bank"].accepted_count)

    diagnostic_forward = make_continuous_hard_forward(
        problem,
        target,
        scales,
        CAPACITY,
        return_event_diagnostics=True,
    )
    diagnostic_compiled = jax.jit(diagnostic_forward).lower(
        jnp.asarray(q4)
    ).compile()
    records = []
    for alpha in ALPHAS:
        q = _interpolated_q(q4, q5, alpha)
        record = _event_record(
            diagnostic_compiled(jnp.asarray(q)),
            q,
            f"corrected_alpha_{alpha}",
            accepted,
        )
        _validate_attempt_stream(record, require_arrays=False)
        record["alpha"] = alpha
        records.append(record)
        print(
            json.dumps(
                {
                    "event": "path_point",
                    "alpha": alpha,
                    "loss": record["loss"],
                    "attempts": record["processed_attempt_count"],
                    "fired": int(record["fired_ids"].size),
                }
            ),
            flush=True,
        )

    if not np.isclose(
        records[0]["loss"],
        EXPECTED_CORRECTED_ALPHA0,
        rtol=LOSS_RTOL,
        atol=LOSS_ATOL,
    ):
        raise RuntimeError("corrected alpha=0 loss does not reproduce audit")
    if not np.isclose(
        records[1]["loss"],
        EXPECTED_CORRECTED_ALPHA0125,
        rtol=LOSS_RTOL,
        atol=LOSS_ATOL,
    ):
        raise RuntimeError("corrected alpha=0.125 loss does not reproduce audit")

    reference = records[0]
    points = [_point_output(record, reference) for record in records]
    adjacent = []
    for previous, current in zip(points[:-1], points[1:], strict=True):
        adjacent.append(
            {
                "alpha_from": previous["alpha"],
                "alpha_to": current["alpha"],
                "loss_change": (
                    current["corrected_continuous_hard_loss"]
                    - previous["corrected_continuous_hard_loss"]
                ),
                "fired_ids_identical_across_segment": (
                    previous["fired_ids"] == current["fired_ids"]
                ),
                "complete_order_identical_across_segment": (
                    previous["complete_firing_order"]
                    == current["complete_firing_order"]
                ),
                "rejected_attempt_count_change": (
                    current["rejected_attempts"]
                    - previous["rejected_attempts"]
                ),
            }
        )
    maximum_adjacent = max(
        adjacent, key=lambda value: abs(value["loss_change"])
    )

    corrected_forward = make_continuous_hard_forward(
        problem, target, scales, CAPACITY
    )
    legacy_forward = make_continuous_hard_forward(
        problem,
        target,
        scales,
        CAPACITY,
        legacy_rejected_attempt_segmentation=True,
    )
    corrected_compiled = jax.jit(corrected_forward).lower(
        jnp.asarray(q4)
    ).compile()
    legacy_compiled = jax.jit(legacy_forward).lower(
        jnp.asarray(q4)
    ).compile()
    corrected_warm = corrected_compiled(jnp.asarray(q4))
    corrected_warm[0].block_until_ready()
    legacy_warm = legacy_compiled(jnp.asarray(q4))
    legacy_warm[0].block_until_ready()
    legacy_seconds, legacy_result = _timed_once(legacy_compiled, q4)
    corrected_seconds, corrected_result = _timed_once(corrected_compiled, q4)
    legacy_loss, _ = _default_result(legacy_result)
    corrected_loss, _ = _default_result(corrected_result)
    if not np.isclose(
        legacy_loss,
        EXPECTED_LEGACY_ALPHA0,
        rtol=LOSS_RTOL,
        atol=LOSS_ATOL,
    ):
        raise RuntimeError("legacy timing forward loss changed")
    if not np.isclose(
        corrected_loss,
        records[0]["loss"],
        rtol=LOSS_RTOL,
        atol=LOSS_ATOL,
    ):
        raise RuntimeError("corrected default/diagnostic primal mismatch")

    structure_valid = all(
        np.isfinite(point["corrected_continuous_hard_loss"])
        and point["fired_attempts"] == point["written_events"]
        for point in points
    )
    report = {
        "scope": "corrected_dynamic_continuous_forward_update4_to_update5",
        "alphas": list(ALPHAS),
        "loss_trajectory": [
            point["corrected_continuous_hard_loss"] for point in points
        ],
        "total_attempt_count_trajectory": [
            point["total_attempts"] for point in points
        ],
        "fired_count_trajectory": [
            point["fired_attempts"] for point in points
        ],
        "rejected_count_trajectory": [
            point["rejected_attempts"] for point in points
        ],
        "points": points,
        "adjacent_segments": adjacent,
        "maximum_absolute_adjacent_loss_change": {
            **maximum_adjacent,
            "absolute_loss_change": abs(maximum_adjacent["loss_change"]),
        },
        "path_fired_set_and_order_stable": all(
            point["fired_ids_identical_to_alpha0"]
            and point["complete_order_identical_to_alpha0"]
            for point in points
        ),
        "performance_smoke": {
            "alpha": 0.0,
            "legacy_wall_seconds": legacy_seconds,
            "corrected_wall_seconds": corrected_seconds,
            "corrected_over_legacy_ratio": (
                corrected_seconds / legacy_seconds
            ),
            "single_post_warmup_measurement_not_benchmark": True,
        },
        "structure_valid": structure_valid,
        "verdict": (
            "manual_path_smoothness_review_required"
            if structure_valid
            else "invalid_or_inconclusive"
        ),
        "default_forward_uses_corrected_rejected_attempt_semantics": True,
        "no_gradient_optimizer_or_legacy_production_change": True,
    }
    _write_json(
        reports / "corrected_continuous_path_smoothness.json", report
    )
    print(
        json.dumps(
            {
                "event": "complete",
                "loss_trajectory": report["loss_trajectory"],
                "maximum_absolute_adjacent_loss_change": report[
                    "maximum_absolute_adjacent_loss_change"
                ],
                "path_fired_set_and_order_stable": report[
                    "path_fired_set_and_order_stable"
                ],
                "corrected_over_legacy_ratio": report[
                    "performance_smoke"
                ]["corrected_over_legacy_ratio"],
                "verdict": report["verdict"],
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
    value.add_argument("--rejected-attempt-audit", type=Path, required=True)
    value.add_argument("--output-dir", type=Path, required=True)
    return value


if __name__ == "__main__":
    run(parser().parse_args())
