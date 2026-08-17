"""Diagnose oscillation in the 100-step continuous-time Adam trajectory."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.ss316l_design.parameters import DT_S
from src.pf.ss316l_design.roi_vgg_design import configure_vgg_target
from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import (
    build_poc_problem,
    prepare_target,
)
from src.pf.tasks.stochastic_gradient.continuous_time_hard_forward_5um import (
    make_continuous_hard_forward,
    make_crossing_preflight,
)
from src.pf.tasks.stochastic_gradient.run_continuous_time_custom_vjp_adam_smoke_5um import (
    _capacity,
    _compile,
    _load_json,
)


BASE_UPDATES = (0, 50, 91, 94, 99)
FOCUS_UPDATES = (0, 50, 90, 91, 92, 93, 94, 95, 99, 100)
ALPHAS = (-0.5, 0.25, 0.5, 1.0)
LOSS_ATOL = 1.0e-6
LOSS_RTOL = 1.0e-6
CSV_FIELDS = (
    "base_update",
    "direction",
    "alpha",
    "q_logP",
    "q_logv",
    "P",
    "v",
    "total_loss",
    "delta_loss",
    "VGG_loss",
    "melt_loss",
    "fired",
    "written",
    "fired_ids_changed",
    "fired_symmetric_difference",
    "common_fired_events",
    "common_event_median_firing_time_shift_us",
)


def _load_trajectory(path):
    required = {
        "update",
        "q_logP",
        "q_logv",
        "P",
        "v",
        "total_loss",
        "VGG_loss",
        "melt_loss",
        "fired",
        "written",
        "gradient_qP",
        "gradient_qv",
    }
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise RuntimeError("Adam trajectory is missing required fields")
        raw_rows = list(reader)
    if len(raw_rows) != 101:
        raise RuntimeError(f"expected 101 trajectory rows, got {len(raw_rows)}")

    rows = []
    for expected_update, row in enumerate(raw_rows):
        update = int(row["update"])
        if update != expected_update:
            raise RuntimeError("Adam trajectory updates are not exactly 0...100")
        gradient = None
        if update < 100:
            if row["gradient_qP"] == "" or row["gradient_qv"] == "":
                raise RuntimeError(f"update {update} lacks a gradient")
            gradient = np.asarray(
                (float(row["gradient_qP"]), float(row["gradient_qv"])),
                dtype=np.float64,
            )
        rows.append(
            {
                "update": update,
                "q": np.asarray(
                    (float(row["q_logP"]), float(row["q_logv"])),
                    dtype=np.float64,
                ),
                "P": float(row["P"]),
                "v": float(row["v"]),
                "loss": float(row["total_loss"]),
                "vgg_loss": float(row["VGG_loss"]),
                "melt_loss": float(row["melt_loss"]),
                "fired": int(row["fired"]),
                "written": int(row["written"]),
                "gradient": gradient,
            }
        )
    return rows


def _cosine(left, right):
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm == 0.0 or right_norm == 0.0:
        return np.nan
    return float(np.dot(left, right) / (left_norm * right_norm))


def _trajectory_audit(rows):
    q = np.asarray([row["q"] for row in rows], dtype=np.float64)
    loss = np.asarray([row["loss"] for row in rows], dtype=np.float64)
    fired = np.asarray([row["fired"] for row in rows], dtype=np.int32)
    gradient = np.asarray(
        [row["gradient"] for row in rows[:-1]], dtype=np.float64
    )
    dq = np.diff(q, axis=0)
    delta_loss = np.diff(loss)
    gradient_cosine = np.asarray(
        [_cosine(gradient[index], gradient[index + 1]) for index in range(99)]
    )
    step_cosine = np.asarray(
        [_cosine(dq[index], dq[index + 1]) for index in range(99)]
    )
    adam_gradient_cosine = np.asarray(
        [_cosine(-gradient[index], dq[index]) for index in range(100)]
    )
    g_dot_dq = np.sum(gradient * dq, axis=1)

    focus = []
    for update in FOCUS_UPDATES:
        row = rows[update]
        focus.append(
            {
                "update": update,
                "loss": row["loss"],
                "P": row["P"],
                "v": row["v"],
                "fired": row["fired"],
                "gradient": (
                    None if row["gradient"] is None else row["gradient"].tolist()
                ),
                "dq": None if update == 100 else dq[update].tolist(),
                "delta_loss": None if update == 100 else float(delta_loss[update]),
            }
        )

    summary = {
        "loss_decreasing_steps": int(np.count_nonzero(delta_loss < 0.0)),
        "loss_increasing_steps": int(np.count_nonzero(delta_loss > 0.0)),
        "fired_count_change_steps": int(np.count_nonzero(np.diff(fired) != 0)),
        "adam_steps_aligned_with_negative_gradient": int(
            np.count_nonzero(g_dot_dq < 0.0)
        ),
        "adam_steps_opposed_to_negative_gradient": int(
            np.count_nonzero(g_dot_dq > 0.0)
        ),
        "adjacent_gradient_sign_flips": int(
            np.count_nonzero(gradient_cosine < 0.0)
        ),
        "adjacent_step_sign_flips": int(np.count_nonzero(step_cosine < 0.0)),
        "median_adam_negative_gradient_cosine": float(
            np.nanmedian(adam_gradient_cosine)
        ),
        "initial_loss": float(loss[0]),
        "best_loss": float(np.min(loss)),
        "best_update": int(np.argmin(loss)),
        "final_loss": float(loss[-1]),
    }
    return summary, focus, dq


def _directions(rows, dq):
    result = {}
    for update in BASE_UPDATES:
        adam = np.asarray(dq[update], dtype=np.float64)
        gradient = np.asarray(rows[update]["gradient"], dtype=np.float64)
        adam_norm = float(np.linalg.norm(adam))
        gradient_norm = float(np.linalg.norm(gradient))
        if adam_norm == 0.0 or gradient_norm == 0.0:
            raise RuntimeError(f"zero direction norm at update {update}")
        raw = -gradient * (adam_norm / gradient_norm)
        alpha_one = np.asarray(rows[update]["q"] + adam, dtype=np.float32)
        expected = np.asarray(rows[update + 1]["q"], dtype=np.float32)
        if not np.array_equal(alpha_one, expected):
            raise RuntimeError(
                f"alpha=1 Adam candidate does not reproduce update {update + 1}"
            )
        result[update] = {
            "adam": adam,
            "raw_negative_gradient": raw,
            "adam_raw_cosine": _cosine(adam, raw),
        }
    return result


def _forward_record(device_result, name):
    loss_device, aux_device = device_result
    loss_device.block_until_ready()
    loss, aux = jax.device_get((loss_device, aux_device))
    (
        process,
        fired,
        written,
        overflow,
        unused_max_crossings,
        invalid_times,
        ordering_errors,
        components,
        diagnostics,
    ) = aux
    del unused_max_crossings
    process = np.asarray(process, dtype=np.float64)
    fired = np.asarray(fired, dtype=bool)
    written = np.asarray(written, dtype=bool)
    loss = float(np.asarray(loss))
    vgg_loss = float(np.asarray(components["vgg_loss"]))
    melt_loss = float(np.asarray(components["melt_loss"]))
    if not np.all(np.isfinite((loss, vgg_loss, melt_loss, *process))):
        raise RuntimeError(f"{name} produced non-finite output")
    if int(np.asarray(overflow)) != 0:
        raise RuntimeError(f"{name} overflowed the existing event capacity")
    if int(np.asarray(invalid_times)) != 0 or int(np.asarray(ordering_errors)) != 0:
        raise RuntimeError(f"{name} produced invalid event timing")
    if not np.array_equal(fired, written):
        raise RuntimeError(f"{name} fired/written event sets differ")

    fired_ids = np.flatnonzero(fired).astype(np.int32)
    intervals = np.asarray(diagnostics["fire_interval"], dtype=np.int32)
    fractions = np.asarray(diagnostics["fire_fraction"], dtype=np.float64)
    firing_times = intervals[fired_ids].astype(np.float64) + fractions[fired_ids]
    if not np.all(np.isfinite(firing_times)):
        raise RuntimeError(f"{name} has non-finite firing times")
    return {
        "process": process,
        "loss": loss,
        "vgg_loss": vgg_loss,
        "melt_loss": melt_loss,
        "fired": fired,
        "written": written,
        "fired_ids": fired_ids,
        "firing_times": firing_times,
    }


def _compare_events(baseline, candidate):
    baseline_ids = baseline["fired_ids"]
    candidate_ids = candidate["fired_ids"]
    symmetric = np.setxor1d(
        baseline_ids, candidate_ids, assume_unique=True
    )
    common = np.intersect1d(
        baseline_ids, candidate_ids, assume_unique=True
    )
    baseline_positions = {
        int(event_id): index for index, event_id in enumerate(baseline_ids)
    }
    candidate_positions = {
        int(event_id): index for index, event_id in enumerate(candidate_ids)
    }
    shifts = np.asarray(
        [
            candidate["firing_times"][candidate_positions[int(event_id)]]
            - baseline["firing_times"][baseline_positions[int(event_id)]]
            for event_id in common
        ],
        dtype=np.float64,
    )
    median_shift_us = (
        np.nan if shifts.size == 0 else float(np.median(shifts) * DT_S * 1.0e6)
    )
    return {
        "changed": bool(symmetric.size),
        "symmetric_difference": int(symmetric.size),
        "common_count": int(common.size),
        "median_shift_us": median_shift_us,
    }


def _write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _probe_lookup(probe_rows, base_update, direction, alpha):
    matches = [
        row
        for row in probe_rows
        if row["base_update"] == base_update
        and row["direction"] == direction
        and row["alpha"] == alpha
    ]
    if len(matches) != 1:
        raise RuntimeError("probe lookup did not return exactly one row")
    return matches[0]


def _point_summary(probe_rows, update):
    result = {}
    for direction in ("adam", "raw_negative_gradient"):
        quarter = _probe_lookup(probe_rows, update, direction, 0.25)
        half = _probe_lookup(probe_rows, update, direction, 0.5)
        full = _probe_lookup(probe_rows, update, direction, 1.0)
        result[direction] = {
            "small_best_delta": min(
                quarter["delta_loss"], half["delta_loss"]
            ),
            "quarter_delta": quarter["delta_loss"],
            "half_delta": half["delta_loss"],
            "full_delta": full["delta_loss"],
            "full_event_difference": full["fired_symmetric_difference"],
            "full_median_shift_us": full[
                "common_event_median_firing_time_shift_us"
            ],
        }
    return result


def _interpret(probe_rows):
    summaries = {
        update: _point_summary(probe_rows, update) for update in BASE_UPDATES
    }
    step_too_large = []
    momentum = []
    both_small_fail = []
    full_event_changes = []
    for update, summary in summaries.items():
        adam = summary["adam"]
        raw = summary["raw_negative_gradient"]
        if adam["small_best_delta"] < 0.0 and adam["full_delta"] >= 0.0:
            step_too_large.append(update)
        if raw["small_best_delta"] < 0.0 and adam["small_best_delta"] >= 0.0:
            momentum.append(update)
        if raw["small_best_delta"] >= 0.0 and adam["small_best_delta"] >= 0.0:
            both_small_fail.append(update)
        if adam["full_event_difference"] > 0:
            full_event_changes.append(update)

    q94 = summaries[94]
    q94_adam = q94["adam"]
    q94_raw = q94["raw_negative_gradient"]
    if q94_adam["small_best_delta"] < 0.0 and q94_adam["full_delta"] >= 0.0:
        direct_cause = (
            "At q94, a reduced Adam step lowers the hard loss, while the full "
            "recorded step raises it. The best point was lost because the actual "
            "update crossed the local descending interval."
        )
        next_change = (
            "Reduce the accepted Adam update scale; do not change the custom VJP."
        )
    elif q94_raw["small_best_delta"] < 0.0 and q94_adam["small_best_delta"] >= 0.0:
        direct_cause = (
            "At q94, the raw negative-gradient direction has a descending small "
            "step, but the Adam direction does not. Adam history/adaptation carried "
            "the update away from the useful local direction."
        )
        next_change = (
            "Change only the Adam history handling; keep the custom VJP unchanged."
        )
    elif q94_raw["small_best_delta"] >= 0.0 and q94_adam["small_best_delta"] >= 0.0:
        direct_cause = (
            "At q94, neither tested direction gives a descending small step. The "
            "local backward direction is not reliable for the hard objective at "
            "this point."
        )
        next_change = (
            "Return to the gradient/event mismatch; do not tune the learning rate."
        )
    else:
        direct_cause = (
            "At q94, the full Adam step is not uniquely worse than its reduced "
            "versions, so step overshoot is not established by this probe."
        )
        next_change = (
            "Do not change production optimization until the reported mixed local "
            "behavior is resolved."
        )
    return {
        "point_summaries": summaries,
        "step_too_large_support_updates": step_too_large,
        "momentum_support_updates": momentum,
        "both_small_directions_fail_updates": both_small_fail,
        "full_adam_event_change_updates": full_event_changes,
        "q94_direct_cause": direct_cause,
        "next_change": next_change,
    }


def _format_vector(value):
    if value is None:
        return "-"
    return f"({value[0]:.6g}, {value[1]:.6g})"


def _write_report(path, trajectory, focus, directions, interpretation):
    point_summaries = interpretation["point_summaries"]
    lines = [
        "# Continuous-time Adam oscillation diagnosis",
        "",
        "## Existing trajectory",
        "",
        f"- Loss-decreasing updates: {trajectory['loss_decreasing_steps']}/100",
        f"- Loss-increasing updates: {trajectory['loss_increasing_steps']}/100",
        f"- Fired-count changes: {trajectory['fired_count_change_steps']}/100",
        (
            "- Adam updates opposed to the current negative gradient: "
            f"{trajectory['adam_steps_opposed_to_negative_gradient']}/100"
        ),
        f"- Best: update {trajectory['best_update']}, loss {trajectory['best_loss']:.10f}",
        f"- Final loss: {trajectory['final_loss']:.10f}",
        "",
        "The trajectory is not failing at every update: many small decreases are "
        "erased by fewer, larger increases.",
        "",
        "## Focused trajectory rows",
        "",
        "| update | loss | P (W) | v (mm/s) | fired | gradient | dq | next delta loss |",
        "|---:|---:|---:|---:|---:|:---|:---|---:|",
    ]
    for row in focus:
        delta = "-" if row["delta_loss"] is None else f"{row['delta_loss']:+.8f}"
        lines.append(
            f"| {row['update']} | {row['loss']:.8f} | {row['P']:.4f} | "
            f"{row['v']:.4f} | {row['fired']} | {_format_vector(row['gradient'])} | "
            f"{_format_vector(row['dq'])} | {delta} |"
        )

    lines.extend(
        [
            "",
            "## Directional probes",
            "",
            "| base | direction | cos(Adam, direction) | delta L at 0.25x | delta L at 0.5x | delta L at 1.0x | 1.0x fired-ID diff | 1.0x median time shift (us) |",
            "|---:|:---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for update in BASE_UPDATES:
        for direction in ("adam", "raw_negative_gradient"):
            summary = point_summaries[update][direction]
            cosine = (
                1.0
                if direction == "adam"
                else directions[update]["adam_raw_cosine"]
            )
            lines.append(
                f"| {update} | {direction} | {cosine:.6f} | "
                f"{summary['quarter_delta']:+.8f} | {summary['half_delta']:+.8f} | "
                f"{summary['full_delta']:+.8f} | {summary['full_event_difference']} | "
                f"{summary['full_median_shift_us']:+.6f} |"
            )

    q94 = point_summaries[94]["adam"]
    lines.extend(
        [
            "",
            "## Why q94 -> q95 failed",
            "",
            interpretation["q94_direct_cause"],
            "",
            (
                "For the full q94 Adam step, the fired-ID symmetric difference is "
                f"{q94['full_event_difference']} and the common-event median firing-time "
                f"shift is {q94['full_median_shift_us']:+.6f} us."
            ),
            "",
            "## Cross-point consistency",
            "",
            (
                "- Reduced-step-helps/full-step-fails support: "
                f"{interpretation['step_too_large_support_updates']}"
            ),
            (
                "- Raw-gradient-helps/Adam-small-step-fails support: "
                f"{interpretation['momentum_support_updates']}"
            ),
            (
                "- Both small directions fail: "
                f"{interpretation['both_small_directions_fail_updates']}"
            ),
            (
                "- Full Adam steps with changed fired IDs: "
                f"{interpretation['full_adam_event_change_updates']}"
            ),
            "",
            "## Single next change",
            "",
            interpretation["next_change"],
            "",
        ]
    )
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    rows = _load_trajectory(arguments.adam_trajectory)
    summary = _load_json(arguments.adam_summary)
    if not summary.get("passed") or int(summary.get("completed_updates", -1)) != 100:
        raise RuntimeError("100-step Adam summary is not complete and passing")
    trajectory, focus, dq = _trajectory_audit(rows)
    directions = _directions(rows, dq)
    print(json.dumps({"event": "trajectory", **trajectory}), flush=True)
    for row in focus:
        print(json.dumps({"event": "focus", **row}), flush=True)

    normalization = _load_json(arguments.normalization)
    problem = build_poc_problem(arguments.tesr)
    target = prepare_target(arguments.target)
    scales = {
        "vgg": float(normalization["vgg"]),
        "mask": float(normalization["mask"]),
    }
    configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")

    q_sample = jnp.asarray(rows[0]["q"], dtype=jnp.float32)
    preflight = jax.jit(make_crossing_preflight(problem)).lower(q_sample).compile()
    observed = int(np.asarray(jax.device_get(preflight(q_sample))))
    capacity = _capacity(observed)
    forward = make_continuous_hard_forward(
        problem,
        target,
        scales,
        capacity,
        return_loss_components=True,
        return_event_diagnostics=True,
    )
    compiled, compile_info = _compile(forward, q_sample)
    print(
        json.dumps(
            {
                "event": "compiled",
                "physical_gpu": arguments.physical_gpu,
                "capacity": capacity,
                "compile": compile_info,
            }
        ),
        flush=True,
    )

    baselines = {}
    for update in BASE_UPDATES:
        record = _forward_record(
            compiled(jnp.asarray(rows[update]["q"], dtype=jnp.float32)),
            f"q{update}",
        )
        if not np.isclose(
            record["loss"], rows[update]["loss"], rtol=LOSS_RTOL, atol=LOSS_ATOL
        ):
            raise RuntimeError(f"q{update} diagnostic loss changed")
        baselines[update] = record
        print(
            json.dumps(
                {
                    "event": "baseline",
                    "update": update,
                    "loss": record["loss"],
                    "fired": int(record["fired_ids"].size),
                }
            ),
            flush=True,
        )

    probe_rows = []
    for update in BASE_UPDATES:
        baseline = baselines[update]
        for direction_name in ("adam", "raw_negative_gradient"):
            direction = directions[update][direction_name]
            for alpha in ALPHAS:
                q = np.asarray(
                    rows[update]["q"] + alpha * direction, dtype=np.float32
                )
                candidate = _forward_record(
                    compiled(jnp.asarray(q, dtype=jnp.float32)),
                    f"q{update}_{direction_name}_{alpha}",
                )
                events = _compare_events(baseline, candidate)
                row = {
                    "base_update": update,
                    "direction": direction_name,
                    "alpha": alpha,
                    "q_logP": float(q[0]),
                    "q_logv": float(q[1]),
                    "P": float(candidate["process"][0]),
                    "v": float(candidate["process"][1]),
                    "total_loss": candidate["loss"],
                    "delta_loss": candidate["loss"] - baseline["loss"],
                    "VGG_loss": candidate["vgg_loss"],
                    "melt_loss": candidate["melt_loss"],
                    "fired": int(candidate["fired_ids"].size),
                    "written": int(np.count_nonzero(candidate["written"])),
                    "fired_ids_changed": events["changed"],
                    "fired_symmetric_difference": events[
                        "symmetric_difference"
                    ],
                    "common_fired_events": events["common_count"],
                    "common_event_median_firing_time_shift_us": events[
                        "median_shift_us"
                    ],
                }
                probe_rows.append(row)
                print(json.dumps({"event": "probe", **row}), flush=True)

    interpretation = _interpret(probe_rows)
    csv_path = reports / "adam_directional_probe.csv"
    report_path = reports / "adam_oscillation_diagnosis.md"
    _write_csv(csv_path, probe_rows)
    _write_report(
        report_path,
        trajectory,
        focus,
        directions,
        interpretation,
    )
    print(
        json.dumps(
            {
                "event": "complete",
                "probe_count": len(probe_rows),
                "q94_direct_cause": interpretation["q94_direct_cause"],
                "next_change": interpretation["next_change"],
                "csv": str(csv_path),
                "report": str(report_path),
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
    value.add_argument("--adam-trajectory", type=Path, required=True)
    value.add_argument("--adam-summary", type=Path, required=True)
    value.add_argument("--physical-gpu", type=int, default=1)
    value.add_argument("--output-dir", type=Path, required=True)
    return value


if __name__ == "__main__":
    run(parser().parse_args())
