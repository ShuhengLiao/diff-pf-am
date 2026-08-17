"""Run a 50-step small-update Adam continuation from the 100-step q94 best."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from src.pf.ss316l_design.roi_vgg_design import configure_vgg_target
from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import (
    build_poc_problem,
    prepare_target,
)
from src.pf.tasks.stochastic_gradient.continuous_time_hard_forward_5um import (
    make_continuous_hard_forward,
    make_crossing_preflight,
)
from src.pf.tasks.stochastic_gradient.run_continuous_time_custom_vjp_adam_100step_5um import (
    BETA1,
    BETA2,
    LEARNING_RATE,
    _legacy_evaluation,
    _record,
    _valid,
)
from src.pf.tasks.stochastic_gradient.run_continuous_time_custom_vjp_adam_smoke_5um import (
    _capacity,
    _compile,
    _gpu_info,
    _load_json,
    _time_call,
    _write_json,
)


SOURCE_UPDATE = 94
N_UPDATES = 50
FIRST_FACTOR = 0.25
SECOND_FACTOR = 0.125
SWITCH_AFTER_UPDATE = 25
IMPROVEMENT_THRESHOLD = 1.0e-5
EXPECTED_Q94_LOSS = 1.2941644191741943
EXPECTED_Q94_LEGACY_LOSS = 1.2989342212677002
EXISTING_LEGACY_BEST = 1.2966525554656982
FIRST_STEP_RTOL = 1.0e-6
FIRST_STEP_ATOL = 1.0e-6
CSV_FIELDS = (
    "continuation_update",
    "applied_update",
    "learning_rate_factor",
    "effective_learning_rate",
    "q_logP",
    "q_logv",
    "P",
    "v",
    "total_loss",
    "VGG_loss",
    "melt_loss",
    "overflow_loss",
    "overflow_weighted_contribution",
    "fired",
    "written",
    "fired_id_symmetric_difference_from_previous",
    "gradient_qP",
    "gradient_qv",
    "gradient_norm",
    "step_qP",
    "step_qv",
    "step_norm",
    "value_and_grad_wall_time",
    "final_forward_wall_time",
    "best_so_far_loss",
    "best_so_far_update",
)


def _load_source_trajectory(path):
    required = {
        "update",
        "q_logP",
        "q_logv",
        "total_loss",
        "gradient_qP",
        "gradient_qv",
    }
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise RuntimeError("source trajectory lacks required fields")
        raw_rows = list(reader)
    if len(raw_rows) != 101:
        raise RuntimeError(f"expected 101 source rows, got {len(raw_rows)}")

    rows = []
    for expected_update, row in enumerate(raw_rows):
        update = int(row["update"])
        if update != expected_update:
            raise RuntimeError("source updates are not exactly 0...100")
        gradient = None
        if update < 100:
            gradient = np.asarray(
                (float(row["gradient_qP"]), float(row["gradient_qv"])),
                dtype=np.float32,
            )
        rows.append(
            {
                "update": update,
                "q": np.asarray(
                    (float(row["q_logP"]), float(row["q_logv"])),
                    dtype=np.float32,
                ),
                "loss": float(row["total_loss"]),
                "gradient": gradient,
            }
        )
    return rows


def _load_c3_first_step(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    matches = [
        row
        for row in rows
        if int(row["base_update"]) == SOURCE_UPDATE
        and row["direction"] == "adam"
        and float(row["alpha"]) == FIRST_FACTOR
    ]
    if len(matches) != 1:
        raise RuntimeError("C3 does not contain exactly one q94 Adam 0.25x row")
    row = matches[0]
    return {
        "q": np.asarray(
            (float(row["q_logP"]), float(row["q_logv"])), dtype=np.float32
        ),
        "loss": float(row["total_loss"]),
        "delta_loss": float(row["delta_loss"]),
    }


def _restore_q94_optimizer_state(source_rows):
    optimizer = optax.adam(LEARNING_RATE, b1=BETA1, b2=BETA2)
    q = jnp.asarray(source_rows[0]["q"], dtype=jnp.float32)
    optimizer_state = optimizer.init(q)
    for update in range(SOURCE_UPDATE):
        gradient = jnp.asarray(
            source_rows[update]["gradient"], dtype=jnp.float32
        )
        updates, optimizer_state = optimizer.update(
            gradient, optimizer_state, q
        )
        q = optax.apply_updates(q, updates)
        expected = np.asarray(source_rows[update + 1]["q"], dtype=np.float32)
        if not np.array_equal(np.asarray(q), expected):
            raise RuntimeError(
                f"optimizer reconstruction diverged at source update {update + 1}"
            )

    q94 = jnp.asarray(source_rows[SOURCE_UPDATE]["q"], dtype=jnp.float32)
    if not np.array_equal(np.asarray(q), np.asarray(q94)):
        raise RuntimeError("restored optimizer state does not end at q94")
    source_gradient = jnp.asarray(
        source_rows[SOURCE_UPDATE]["gradient"], dtype=jnp.float32
    )
    original_updates, unused_state = optimizer.update(
        source_gradient, optimizer_state, q94
    )
    del unused_state
    reconstructed_q95 = optax.apply_updates(q94, original_updates)
    expected_q95 = np.asarray(
        source_rows[SOURCE_UPDATE + 1]["q"], dtype=np.float32
    )
    if not np.array_equal(np.asarray(reconstructed_q95), expected_q95):
        raise RuntimeError("restored q94 state does not reproduce q95")
    return optimizer, optimizer_state, q94


def _scale_updates(updates, factor):
    factor_value = jnp.asarray(factor, dtype=jnp.float32)
    return jax.tree.map(lambda leaf: leaf * factor_value, updates)


def _factor_for_applied_update(applied_update):
    return (
        FIRST_FACTOR
        if applied_update <= SWITCH_AFTER_UPDATE
        else SECOND_FACTOR
    )


def _symmetric_difference_count(previous, current):
    if previous is None:
        return ""
    return int(np.count_nonzero(np.logical_xor(previous, current)))


def _row(
    continuation_update,
    record,
    best,
    previous_fired,
    *,
    applied_update="",
    factor="",
    step=None,
    final_forward_seconds="",
):
    gradient = record["gradient"]
    return {
        "continuation_update": continuation_update,
        "applied_update": applied_update,
        "learning_rate_factor": factor,
        "effective_learning_rate": (
            "" if factor == "" else LEARNING_RATE * float(factor)
        ),
        "q_logP": float(record["q"][0]),
        "q_logv": float(record["q"][1]),
        "P": record["P"],
        "v": record["v"],
        "total_loss": record["loss"],
        "VGG_loss": record["vgg_loss"],
        "melt_loss": record["melt_loss"],
        "overflow_loss": record["overflow_loss"],
        "overflow_weighted_contribution": record[
            "overflow_weighted_contribution"
        ],
        "fired": record["fired_count"],
        "written": record["written_count"],
        "fired_id_symmetric_difference_from_previous": (
            _symmetric_difference_count(previous_fired, record["fired"])
        ),
        "gradient_qP": "" if gradient is None else float(gradient[0]),
        "gradient_qv": "" if gradient is None else float(gradient[1]),
        "gradient_norm": (
            "" if record["gradient_norm"] is None else record["gradient_norm"]
        ),
        "step_qP": "" if step is None else float(step[0]),
        "step_qv": "" if step is None else float(step[1]),
        "step_norm": "" if step is None else float(np.linalg.norm(step)),
        "value_and_grad_wall_time": (
            ""
            if record["value_and_grad_seconds"] is None
            else record["value_and_grad_seconds"]
        ),
        "final_forward_wall_time": final_forward_seconds,
        "best_so_far_loss": best["loss"],
        "best_so_far_update": best["update"],
    }


def _write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _top_loss_jumps(rows, count=5):
    losses = np.asarray([float(row["total_loss"]) for row in rows])
    delta = np.diff(losses)
    order = np.argsort(np.abs(delta))[::-1][:count]
    return [
        {
            "applied_update": int(index + 1),
            "delta_loss": float(delta[index]),
            "fired_id_symmetric_difference": int(
                rows[index + 1][
                    "fired_id_symmetric_difference_from_previous"
                ]
            ),
        }
        for index in order
    ]


def _summarize(rows, best, first_step_validation, legacy, timings):
    losses = np.asarray([float(row["total_loss"]) for row in rows])
    delta = np.diff(losses)
    meaningful_limit = EXPECTED_Q94_LOSS - IMPROVEMENT_THRESHOLD
    last_ten = losses[-10:]
    last_ten_median = float(np.median(last_ten))
    last_ten_meaningful_count = int(
        np.count_nonzero(last_ten <= meaningful_limit)
    )
    best_meaningful = bool(best["loss"] <= meaningful_limit)
    sustained = bool(
        best_meaningful
        and last_ten_median <= meaningful_limit
        and last_ten_meaningful_count >= 6
    )
    if sustained:
        verdict = "sustained_progress"
    elif best_meaningful:
        verdict = "short_term_improvement_only"
    else:
        verdict = "no_improvement"

    phase_one_abs = np.abs(delta[:SWITCH_AFTER_UPDATE])
    phase_two_abs = np.abs(delta[SWITCH_AFTER_UPDATE:])
    phase_one_median = float(np.median(phase_one_abs))
    phase_two_median = float(np.median(phase_two_abs))
    return {
        "scope": "q94_small_step_adam_continuation_50step",
        "passed": True,
        "run_exit_code": 0,
        "completed_updates": N_UPDATES,
        "source_update": SOURCE_UPDATE,
        "q94_loss": EXPECTED_Q94_LOSS,
        "improvement_threshold": IMPROVEMENT_THRESHOLD,
        "verdict": verdict,
        "sustained_progress": sustained,
        "first_step_validation": first_step_validation,
        "count_below_q94": int(np.count_nonzero(losses[1:] < EXPECTED_Q94_LOSS)),
        "count_meaningfully_below_q94": int(
            np.count_nonzero(losses[1:] <= meaningful_limit)
        ),
        "best": {
            "update": int(best["update"]),
            "q": np.asarray(best["q"], dtype=np.float64).tolist(),
            "P": best["P"],
            "v": best["v"],
            "loss": best["loss"],
            "vgg_loss": best["vgg_loss"],
            "melt_loss": best["melt_loss"],
            "fired": best["fired_count"],
            "written": best["written_count"],
        },
        "final": {
            "update": N_UPDATES,
            "q": [float(rows[-1]["q_logP"]), float(rows[-1]["q_logv"])],
            "P": float(rows[-1]["P"]),
            "v": float(rows[-1]["v"]),
            "loss": float(rows[-1]["total_loss"]),
            "fired": int(rows[-1]["fired"]),
            "written": int(rows[-1]["written"]),
        },
        "last_ten": {
            "updates": [int(row["continuation_update"]) for row in rows[-10:]],
            "median_loss": last_ten_median,
            "meaningfully_below_q94_count": last_ten_meaningful_count,
        },
        "largest_single_step_increase": {
            "applied_update": int(np.argmax(delta) + 1),
            "delta_loss": float(np.max(delta)),
        },
        "largest_single_step_decrease": {
            "applied_update": int(np.argmin(delta) + 1),
            "delta_loss": float(np.min(delta)),
        },
        "phase_one": {
            "factor": FIRST_FACTOR,
            "net_loss_change": float(losses[SWITCH_AFTER_UPDATE] - losses[0]),
            "median_absolute_delta_loss": phase_one_median,
        },
        "phase_two": {
            "factor": SECOND_FACTOR,
            "net_loss_change": float(losses[-1] - losses[SWITCH_AFTER_UPDATE]),
            "median_absolute_delta_loss": phase_two_median,
        },
        "oscillation_reduced_after_lr_change": bool(
            phase_two_median < phase_one_median
        ),
        "top_five_absolute_loss_jumps": _top_loss_jumps(rows),
        "legacy_evaluation_at_continuous_best": {
            **legacy,
            "q94_legacy_loss": EXPECTED_Q94_LEGACY_LOSS,
            "existing_legacy_best_loss": EXISTING_LEGACY_BEST,
            "below_q94_legacy": bool(
                legacy["total_loss"] < EXPECTED_Q94_LEGACY_LOSS
            ),
            "below_existing_legacy_best": bool(
                legacy["total_loss"] < EXISTING_LEGACY_BEST
            ),
        },
        "production_continuation_recommended": sustained,
        "timing": timings,
    }


def _write_report(path, summary):
    best = summary["best"]
    final = summary["final"]
    last_ten = summary["last_ten"]
    phase_one = summary["phase_one"]
    phase_two = summary["phase_two"]
    legacy = summary["legacy_evaluation_at_continuous_best"]
    verdict_text = {
        "sustained_progress": "持续推进",
        "short_term_improvement_only": "只有短期改善",
        "no_improvement": "没有改善",
    }[summary["verdict"]]
    event_jump_count = sum(
        item["fired_id_symmetric_difference"] > 0
        for item in summary["top_five_absolute_loss_jumps"]
    )
    lines = [
        "# q94 small-step Adam continuation",
        "",
        "## 结论",
        "",
        f"本轮判定：**{verdict_text}**。",
        "",
        (
            f"50步中有 {summary['count_below_q94']} 步低于 q94，"
            f"其中 {summary['count_meaningfully_below_q94']} 步达到 1e-5 改善阈值。"
        ),
        (
            f"最佳点为 continuation update {best['update']}，loss={best['loss']:.10f}；"
            f"final loss={final['loss']:.10f}。"
        ),
        (
            f"最后10步 median={last_ten['median_loss']:.10f}，其中 "
            f"{last_ten['meaningfully_below_q94_count']}/10 达到改善阈值。"
        ),
        "",
        "## 第一步复现",
        "",
        (
            f"q94 的 0.25x continuation 第一步 loss变化为 "
            f"{summary['first_step_validation']['delta_loss']:+.10f}，"
            "与C3 candidate一致。"
        ),
        "",
        "## 两阶段稳定性",
        "",
        (
            f"前25步净变化 {phase_one['net_loss_change']:+.10f}，"
            f"median(|delta L|)={phase_one['median_absolute_delta_loss']:.10f}。"
        ),
        (
            f"后25步净变化 {phase_two['net_loss_change']:+.10f}，"
            f"median(|delta L|)={phase_two['median_absolute_delta_loss']:.10f}。"
        ),
        (
            "改为0.125x后震荡幅度"
            + (
                "减小。"
                if summary["oscillation_reduced_after_lr_change"]
                else "没有减小。"
            )
        ),
        (
            f"按绝对loss变化最大的5步中，有 {event_jump_count}/5 "
            "伴随 fired-ID 改变。"
        ),
        "",
        "## Legacy复评",
        "",
        (
            f"continuous best的legacy loss={legacy['total_loss']:.10f}，"
            f"相对q94 legacy={legacy['q94_legacy_loss']:.10f}，"
            f"相对既有legacy best={legacy['existing_legacy_best_loss']:.10f}。"
        ),
        (
            "continuous改善传递到了legacy integer production。"
            if legacy["below_q94_legacy"]
            else "continuous改善没有降低q94的legacy integer loss。"
        ),
        "",
        "## 下一步",
        "",
        (
            "值得把“大步找区域、小步continuation”加入后续完整production验证。"
            if summary["production_continuation_recommended"]
            else "当前不应把该continuation schedule加入完整production run。"
        ),
        "",
    ]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    csv_path = reports / "continuous_time_custom_vjp_adam_continuation_50step.csv"
    summary_path = reports / "continuation_summary.json"
    report_path = reports / "adam_continuation_report.md"

    source_rows = _load_source_trajectory(arguments.adam_trajectory)
    source_summary = _load_json(arguments.adam_summary)
    if not source_summary.get("passed") or int(
        source_summary.get("completed_updates", -1)
    ) != 100:
        raise RuntimeError("source 100-step Adam run is not complete and passing")
    if int(source_summary.get("best", {}).get("update", -1)) != SOURCE_UPDATE:
        raise RuntimeError("source best is no longer q94")
    if not np.isclose(
        source_rows[SOURCE_UPDATE]["loss"],
        EXPECTED_Q94_LOSS,
        rtol=0.0,
        atol=0.0,
    ):
        raise RuntimeError("source q94 loss changed")
    c3 = _load_c3_first_step(arguments.c3_probes)
    optimizer, optimizer_state, q_device = _restore_q94_optimizer_state(
        source_rows
    )

    normalization = _load_json(arguments.normalization)
    problem = build_poc_problem(arguments.tesr)
    target = prepare_target(arguments.target)
    scales = {
        "vgg": float(normalization["vgg"]),
        "mask": float(normalization["mask"]),
    }
    configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")
    gpu = _gpu_info(arguments.physical_gpu)

    preflight = jax.jit(make_crossing_preflight(problem)).lower(q_device).compile()
    observed = int(np.asarray(jax.device_get(preflight(q_device))))
    capacity = _capacity(observed)
    forward = make_continuous_hard_forward(
        problem,
        target,
        scales,
        capacity,
        return_loss_components=True,
    )
    value_and_grad = jax.value_and_grad(forward, has_aux=True)
    forward_compiled, forward_compile = _compile(forward, q_device)
    vg_compiled, vg_compile = _compile(value_and_grad, q_device)

    rows = []
    best = None
    previous_fired = None
    peak_memory_samples = []
    first_step_validation = None

    for continuation_update in range(N_UPDATES):
        value, seconds, peak = _time_call(
            vg_compiled, q_device, arguments.physical_gpu
        )
        peak_memory_samples.append(peak)
        record = _record(q_device, value, value_and_grad_seconds=seconds)
        if not _valid(record, require_gradient=True):
            raise RuntimeError(
                f"invalid continuation state at update {continuation_update}"
            )
        if best is None or record["loss"] < best["loss"]:
            best = {**record, "update": continuation_update}

        if continuation_update == 0:
            source_gradient = source_rows[SOURCE_UPDATE]["gradient"]
            if not np.allclose(
                record["gradient"],
                source_gradient,
                rtol=FIRST_STEP_RTOL,
                atol=FIRST_STEP_ATOL,
            ):
                raise RuntimeError("fresh q94 gradient does not reproduce source g94")
        elif continuation_update == 1:
            delta_loss = record["loss"] - EXPECTED_Q94_LOSS
            if not np.isclose(
                record["loss"], c3["loss"], rtol=FIRST_STEP_RTOL, atol=FIRST_STEP_ATOL
            ) or not np.isclose(
                delta_loss,
                c3["delta_loss"],
                rtol=FIRST_STEP_RTOL,
                atol=FIRST_STEP_ATOL,
            ):
                raise RuntimeError("first continuation loss does not reproduce C3")
            if delta_loss >= 0.0:
                raise RuntimeError("first continuation step did not lower hard loss")
            first_step_validation = {
                "passed": True,
                "q": np.asarray(record["q"], dtype=np.float64).tolist(),
                "loss": record["loss"],
                "delta_loss": delta_loss,
                "expected_c3_loss": c3["loss"],
                "expected_c3_delta_loss": c3["delta_loss"],
            }

        applied_update = continuation_update + 1
        factor = _factor_for_applied_update(applied_update)
        unscaled_updates, optimizer_state_next = optimizer.update(
            value[1], optimizer_state, q_device
        )
        scaled_updates = _scale_updates(unscaled_updates, factor)
        q_next = optax.apply_updates(q_device, scaled_updates)
        step = np.asarray(jax.device_get(q_next - q_device), dtype=np.float64)
        if continuation_update == 0:
            if not np.array_equal(np.asarray(jax.device_get(q_next)), c3["q"]):
                raise RuntimeError("first scaled q does not reproduce C3 candidate")
            original_q95 = optax.apply_updates(q_device, unscaled_updates)
            expected_q95 = source_rows[SOURCE_UPDATE + 1]["q"]
            if not np.array_equal(
                np.asarray(jax.device_get(original_q95)), expected_q95
            ):
                raise RuntimeError("fresh q94 update does not reproduce source q95")

        row = _row(
            continuation_update,
            record,
            best,
            previous_fired,
            applied_update=applied_update,
            factor=factor,
            step=step,
        )
        rows.append(row)
        print(json.dumps({"event": "state", **row}), flush=True)
        _write_csv(csv_path, rows)
        _write_json(
            summary_path,
            {
                "scope": "q94_small_step_adam_continuation_50step",
                "passed": False,
                "run_exit_code": None,
                "status": "running",
                "completed_updates": continuation_update,
                "first_step_validation": first_step_validation,
            },
        )
        previous_fired = record["fired"].copy()
        q_device = q_next
        optimizer_state = optimizer_state_next

    final_value, final_seconds, final_peak = _time_call(
        forward_compiled, q_device, arguments.physical_gpu
    )
    peak_memory_samples.append(final_peak)
    final_record = _record(q_device, (final_value, None))
    if not _valid(final_record, require_gradient=False):
        raise RuntimeError("invalid final continuation forward")
    if best is None or final_record["loss"] < best["loss"]:
        best = {**final_record, "update": N_UPDATES}
    final_row = _row(
        N_UPDATES,
        final_record,
        best,
        previous_fired,
        final_forward_seconds=final_seconds,
    )
    rows.append(final_row)
    print(json.dumps({"event": "state", **final_row}), flush=True)
    _write_csv(csv_path, rows)
    if first_step_validation is None:
        raise RuntimeError("first-step validation was not completed")

    legacy = _legacy_evaluation(problem, target, scales, best["q"])
    timings_array = np.asarray(
        [
            float(row["value_and_grad_wall_time"])
            for row in rows
            if row["value_and_grad_wall_time"] != ""
        ],
        dtype=np.float64,
    )
    timing = {
        "value_and_grad_samples_seconds": timings_array.tolist(),
        "value_and_grad_median_seconds": float(np.median(timings_array)),
        "value_and_grad_mean_seconds": float(np.mean(timings_array)),
        "final_forward_seconds": final_seconds,
        "peak_gpu_memory_mib": max(
            value for value in peak_memory_samples if value is not None
        ),
        "compile": {
            "value_and_grad": vg_compile,
            "final_forward": forward_compile,
        },
        "gpu": gpu,
        "capacity": capacity,
    }
    summary = _summarize(
        rows, best, first_step_validation, legacy, timing
    )
    _write_json(summary_path, summary)
    _write_report(report_path, summary)
    print(
        json.dumps(
            {
                "event": "complete",
                "passed": True,
                "completed_updates": N_UPDATES,
                "verdict": summary["verdict"],
                "best_update": best["update"],
                "best_loss": best["loss"],
                "final_loss": final_record["loss"],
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
    value.add_argument("--c3-probes", type=Path, required=True)
    value.add_argument("--physical-gpu", type=int, default=1)
    value.add_argument("--output-dir", type=Path, required=True)
    return value


if __name__ == "__main__":
    run(parser().parse_args())
