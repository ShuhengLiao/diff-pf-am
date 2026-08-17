"""Continue the original-LR production Adam trajectory from update 100 to 1000."""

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


SOURCE_UPDATES = 100
TOTAL_UPDATES = 1000
CONTINUATION_UPDATES = TOTAL_UPDATES - SOURCE_UPDATES
ADAM_EPSILON = 1.0e-8
MEANINGFUL_IMPROVEMENT = 1.0e-5
EXPECTED_Q94_LOSS = 1.2941644191741943
EXPECTED_Q100_LOSS = 1.3065434694290161
Q94_LEGACY_LOSS = 1.2989342212677002
EXISTING_LEGACY_BEST = 1.2966525554656982
CSV_FIELDS = (
    "update",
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


def _load_source_rows(path):
    required = set(CSV_FIELDS) - {"step_qP", "step_qv", "step_norm"}
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise RuntimeError("source trajectory lacks required fields")
        rows = list(reader)
    if len(rows) != SOURCE_UPDATES + 1:
        raise RuntimeError(f"expected 101 source rows, got {len(rows)}")
    if [int(row["update"]) for row in rows] != list(range(101)):
        raise RuntimeError("source trajectory updates are not exactly 0...100")
    for row in rows[:SOURCE_UPDATES]:
        if row["gradient_qP"] == "" or row["gradient_qv"] == "":
            raise RuntimeError("source trajectory is missing a reconstruction gradient")
    if rows[-1]["gradient_qP"] != "" or rows[-1]["gradient_qv"] != "":
        raise RuntimeError("source q100 row must be the final forward without gradient")
    return rows


def _q_from_row(row):
    return np.asarray(
        (float(row["q_logP"]), float(row["q_logv"])), dtype=np.float32
    )


def _gradient_from_row(row):
    return np.asarray(
        (float(row["gradient_qP"]), float(row["gradient_qv"])),
        dtype=np.float32,
    )


def _restore_q100_optimizer_state(source_rows):
    optimizer = optax.adam(LEARNING_RATE, b1=BETA1, b2=BETA2)
    q = jnp.asarray(_q_from_row(source_rows[0]), dtype=jnp.float32)
    optimizer_state = optimizer.init(q)
    for update in range(SOURCE_UPDATES):
        gradient = jnp.asarray(
            _gradient_from_row(source_rows[update]), dtype=jnp.float32
        )
        updates, optimizer_state = optimizer.update(
            gradient, optimizer_state, q
        )
        q = optax.apply_updates(q, updates)
        expected = _q_from_row(source_rows[update + 1])
        if not np.array_equal(np.asarray(q), expected):
            raise RuntimeError(
                f"optimizer reconstruction diverged at source update {update + 1}"
            )
    count = int(np.asarray(jax.device_get(optimizer_state[0].count)))
    if count != SOURCE_UPDATES:
        raise RuntimeError(f"restored Adam count is {count}, expected 100")
    return optimizer, optimizer_state, q


def _source_output_rows(source_rows):
    output = []
    best_loss = np.inf
    best_update = -1
    for update, source in enumerate(source_rows[:SOURCE_UPDATES]):
        loss = float(source["total_loss"])
        if loss < best_loss:
            best_loss = loss
            best_update = update
        step = _q_from_row(source_rows[update + 1]) - _q_from_row(source)
        row = {field: source.get(field, "") for field in CSV_FIELDS}
        row.update(
            {
                "step_qP": float(step[0]),
                "step_qv": float(step[1]),
                "step_norm": float(np.linalg.norm(step.astype(np.float64))),
                "final_forward_wall_time": "",
                "best_so_far_loss": best_loss,
                "best_so_far_update": best_update,
            }
        )
        output.append(row)
    return output


def _row(update, record, best_loss, best_update, *, step=None, final_seconds=""):
    gradient = record["gradient"]
    return {
        "update": update,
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
        "final_forward_wall_time": final_seconds,
        "best_so_far_loss": best_loss,
        "best_so_far_update": best_update,
    }


def _write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _checkpoint_rows(rows):
    selected = []
    for update in range(0, TOTAL_UPDATES + 1, 100):
        row = rows[update]
        selected.append(
            {
                "update": update,
                "current_loss": float(row["total_loss"]),
                "best_so_far_loss": float(row["best_so_far_loss"]),
                "best_so_far_update": int(row["best_so_far_update"]),
                "P": float(row["P"]),
                "v": float(row["v"]),
                "fired": int(row["fired"]),
            }
        )
    return selected


def _block_statistics(rows):
    blocks = []
    for end in range(100, TOTAL_UPDATES + 1, 100):
        start = end - 99
        losses = np.asarray(
            [float(rows[update]["total_loss"]) for update in range(start, end + 1)]
        )
        blocks.append(
            {
                "updates": f"{start}-{end}",
                "minimum_loss": float(np.min(losses)),
                "median_loss": float(np.median(losses)),
            }
        )
    return blocks


def _best_refreshes(rows):
    running_best = min(float(row["total_loss"]) for row in rows[:101])
    meaningful_best = running_best
    refreshes = []
    meaningful = []
    for row in rows[101:]:
        update = int(row["update"])
        loss = float(row["total_loss"])
        if loss < running_best:
            refreshes.append({"update": update, "loss": loss})
            running_best = loss
        if loss <= meaningful_best - MEANINGFUL_IMPROVEMENT:
            meaningful.append({"update": update, "loss": loss})
            meaningful_best = loss
    return refreshes, meaningful


def _case(refreshes, meaningful):
    late_meaningful = [item for item in meaningful if item["update"] > 500]
    if len(meaningful) >= 2 and late_meaningful:
        return {
            "case": 1,
            "label": "sustained_long_term_exploration",
            "next_step": "design_best_preserving_schedule_or_refinement",
        }
    if not late_meaningful:
        return {
            "case": 2,
            "label": "early_improvement_then_stalled",
            "next_step": "design_learning_rate_schedule_or_continuation",
        }
    return {
        "case": 3,
        "label": "sparse_late_improvement",
        "next_step": "design_learning_rate_schedule_or_continuation",
    }


def _summarize(rows, legacy, timing, restore_validation):
    losses = np.asarray([float(row["total_loss"]) for row in rows])
    best_update = int(np.argmin(losses))
    best_row = rows[best_update]
    refreshes, meaningful = _best_refreshes(rows)
    classification = _case(refreshes, meaningful)
    last_refresh = None if not refreshes else int(refreshes[-1]["update"])
    last_meaningful = None if not meaningful else int(meaningful[-1]["update"])
    improvement_after_100 = float(
        float(rows[100]["best_so_far_loss"]) - float(best_row["total_loss"])
    )
    best_at_500 = float(rows[500]["best_so_far_loss"])
    after_500_minimum = float(np.min(losses[501:]))
    fired = np.asarray([int(row["fired"]) for row in rows])
    return {
        "scope": "production_pf_custom_vjp_adam_1000step",
        "passed": True,
        "run_exit_code": 0,
        "completed_updates": TOTAL_UPDATES,
        "stop_reason": "completed_1000_updates",
        "adam": {
            "learning_rate": LEARNING_RATE,
            "beta1": BETA1,
            "beta2": BETA2,
            "epsilon": ADAM_EPSILON,
            "restored_count": SOURCE_UPDATES,
            "continuation_updates": CONTINUATION_UPDATES,
        },
        "restore_validation": restore_validation,
        "classification": classification,
        "checkpoint_rows": _checkpoint_rows(rows),
        "global_best": {
            "update": best_update,
            "loss": float(best_row["total_loss"]),
            "q": [float(best_row["q_logP"]), float(best_row["q_logv"])],
            "P": float(best_row["P"]),
            "v": float(best_row["v"]),
            "vgg_loss": float(best_row["VGG_loss"]),
            "melt_loss": float(best_row["melt_loss"]),
            "fired": int(best_row["fired"]),
            "written": int(best_row["written"]),
        },
        "post_100": {
            "global_best_refresh_count": len(refreshes),
            "meaningful_refresh_count": len(meaningful),
            "refreshes": refreshes,
            "meaningful_refreshes": meaningful,
            "last_refresh_update": last_refresh,
            "last_meaningful_refresh_update": last_meaningful,
            "last_meaningful_refresh_distance_from_1000": (
                None if last_meaningful is None else TOTAL_UPDATES - last_meaningful
            ),
            "minimum_loss": float(np.min(losses[101:])),
            "best_improvement_from_update_100": improvement_after_100,
            "best_improvement_per_100_updates": improvement_after_100 / 9.0,
            "meaningful_improvement_threshold": MEANINGFUL_IMPROVEMENT,
        },
        "after_500": {
            "global_best_refresh_count": sum(
                item["update"] > 500 for item in refreshes
            ),
            "meaningful_refresh_count": sum(
                item["update"] > 500 for item in meaningful
            ),
            "best_so_far_at_500": best_at_500,
            "minimum_loss": after_500_minimum,
            "meaningful_progress": bool(
                after_500_minimum <= best_at_500 - MEANINGFUL_IMPROVEMENT
            ),
        },
        "final": {
            "update": TOTAL_UPDATES,
            "loss": float(rows[-1]["total_loss"]),
            "q": [float(rows[-1]["q_logP"]), float(rows[-1]["q_logv"])],
            "P": float(rows[-1]["P"]),
            "v": float(rows[-1]["v"]),
            "fired": int(rows[-1]["fired"]),
            "written": int(rows[-1]["written"]),
        },
        "blocks": _block_statistics(rows),
        "fired_count_range": [int(np.min(fired)), int(np.max(fired))],
        "nonfinite_seen": False,
        "forward_failure_seen": False,
        "legacy_evaluation_at_global_continuous_best": {
            **legacy,
            "q94_legacy_loss": Q94_LEGACY_LOSS,
            "existing_legacy_best_loss": EXISTING_LEGACY_BEST,
            "below_q94_legacy": bool(legacy["total_loss"] < Q94_LEGACY_LOSS),
            "below_existing_legacy_best": bool(
                legacy["total_loss"] < EXISTING_LEGACY_BEST
            ),
        },
        "timing": timing,
    }


def _write_report(path, summary):
    best = summary["global_best"]
    post = summary["post_100"]
    after_500 = summary["after_500"]
    legacy = summary["legacy_evaluation_at_global_continuous_best"]
    classification = summary["classification"]
    lines = [
        "# 5 µm original-LR Adam 1000-step long run",
        "",
        "## 结论",
        "",
        (
            f"本轮属于 Case {classification['case']}："
            f"`{classification['label']}`。"
        ),
        (
            f"1000-step global continuous best 为 {best['loss']:.10f}，"
            f"出现在 update {best['update']}。"
        ),
        (
            f"update 100 以后严格刷新 global best {post['global_best_refresh_count']} 次，"
            f"其中达到 {MEANINGFUL_IMPROVEMENT:.0e} 改善尺度的刷新 "
            f"{post['meaningful_refresh_count']} 次。"
        ),
        (
            f"update 500 以后严格刷新 {after_500['global_best_refresh_count']} 次，"
            f"有意义刷新 {after_500['meaningful_refresh_count']} 次。"
        ),
        "",
        "## 七个直接答案",
        "",
        (
            "1. update 100 后 global best "
            + (
                f"继续改善了 {post['best_improvement_from_update_100']:.10f}。"
                if post["best_improvement_from_update_100"]
                >= MEANINGFUL_IMPROVEMENT
                else "没有出现达到 1e-5 尺度的继续改善。"
            )
        ),
        (
            "2. "
            + (
                f"update 94 不是最终 best；后续 best 在 update {best['update']}。"
                if best["update"] > SOURCE_UPDATES
                else "update 94 仍是整个 1000-step trajectory 的 best。"
            )
        ),
        (
            "3. 后 500 step "
            + (
                "仍有达到 1e-5 尺度的实际推进。"
                if after_500["meaningful_progress"]
                else "没有达到 1e-5 尺度的实际推进。"
            )
        ),
        (
            "4. best-so-far "
            + (
                "在较晚阶段仍下降，具有长期推进证据。"
                if classification["case"] == 1
                else (
                    "仅有稀疏的晚期改善，没有形成稳定下降趋势。"
                    if classification["case"] == 3
                    else "没有形成贯穿长跑的下降趋势。"
                )
            )
        ),
        (
            f"5. global continuous best={best['loss']:.10f}，"
            f"update={best['update']}。"
        ),
        (
            "6. 该点的 legacy integer loss="
            f"{legacy['total_loss']:.10f}，"
            + (
                "超过现有 legacy best。"
                if legacy["below_existing_legacy_best"]
                else "没有超过现有 legacy best。"
            )
        ),
        f"7. 下一步建议：`{classification['next_step']}`。",
        "",
        "## 100-step checkpoints",
        "",
        "| update | current loss | best-so-far | best update | P | v | fired |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["checkpoint_rows"]:
        lines.append(
            f"| {row['update']} | {row['current_loss']:.10f} | "
            f"{row['best_so_far_loss']:.10f} | {row['best_so_far_update']} | "
            f"{row['P']:.6f} | {row['v']:.6f} | {row['fired']} |"
        )
    lines.extend(
        [
            "",
            "## 100-step blocks",
            "",
            "| updates | minimum loss | median loss |",
            "|---:|---:|---:|",
        ]
    )
    for block in summary["blocks"]:
        lines.append(
            f"| {block['updates']} | {block['minimum_loss']:.10f} | "
            f"{block['median_loss']:.10f} |"
        )
    lines.extend(
        [
            "",
            "## Legacy integer reevaluation",
            "",
            (
                f"continuous best 的 legacy total loss={legacy['total_loss']:.10f}，"
                f"VGG={legacy['vgg_loss']:.10f}，melt={legacy['melt_loss']:.10f}，"
                f"fired={legacy['fired_count']}。"
            ),
            (
                f"它相对 q94 legacy={Q94_LEGACY_LOSS:.10f}，"
                f"相对 existing legacy best={EXISTING_LEGACY_BEST:.10f}。"
            ),
            "",
            "## 下一步",
            "",
            f"建议：`{classification['next_step']}`。",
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
    csv_path = reports / "continuous_time_custom_vjp_adam_1000step.csv"
    summary_path = reports / "adam_1000step_summary.json"
    report_path = reports / "adam_1000step_report.md"

    source_rows = _load_source_rows(arguments.source_trajectory)
    source_summary = _load_json(arguments.source_summary)
    if not source_summary.get("passed") or int(
        source_summary.get("completed_updates", -1)
    ) != SOURCE_UPDATES:
        raise RuntimeError("source 100-step Adam run is not complete and passing")
    if not np.isclose(
        float(source_rows[-1]["total_loss"]),
        EXPECTED_Q100_LOSS,
        rtol=0.0,
        atol=0.0,
    ):
        raise RuntimeError("source q100 loss changed")
    optimizer, optimizer_state, q_device = _restore_q100_optimizer_state(
        source_rows
    )
    restored_q100 = np.asarray(jax.device_get(q_device), dtype=np.float32)
    expected_q100 = _q_from_row(source_rows[-1])
    if not np.array_equal(restored_q100, expected_q100):
        raise RuntimeError("restored q100 does not equal the source trajectory")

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

    rows = _source_output_rows(source_rows)
    best_loss = min(float(row["total_loss"]) for row in rows)
    best_update = int(
        np.argmin([float(row["total_loss"]) for row in rows])
    )
    peak_memory_samples = []
    continuation_times = []
    restore_validation = {
        "q100_exact": True,
        "adam_count": SOURCE_UPDATES,
        "learning_rate": LEARNING_RATE,
        "source_q100_loss": EXPECTED_Q100_LOSS,
        "fresh_q100_loss": None,
        "fresh_q100_loss_matches": False,
    }

    for update in range(SOURCE_UPDATES, TOTAL_UPDATES):
        value, seconds, peak = _time_call(
            vg_compiled, q_device, arguments.physical_gpu
        )
        peak_memory_samples.append(peak)
        continuation_times.append(seconds)
        record = _record(q_device, value, value_and_grad_seconds=seconds)
        if not _valid(record, require_gradient=True):
            raise RuntimeError(f"invalid long-run state at update {update}")
        if update == SOURCE_UPDATES:
            matches = bool(
                np.isclose(
                    record["loss"], EXPECTED_Q100_LOSS, rtol=1.0e-6, atol=1.0e-6
                )
            )
            restore_validation["fresh_q100_loss"] = record["loss"]
            restore_validation["fresh_q100_loss_matches"] = matches
            if not matches:
                raise RuntimeError("fresh q100 loss does not reproduce source q100")

        if record["loss"] < best_loss:
            best_loss = record["loss"]
            best_update = update
        updates, optimizer_state_next = optimizer.update(
            value[1], optimizer_state, q_device
        )
        q_next = optax.apply_updates(q_device, updates)
        step = np.asarray(jax.device_get(q_next - q_device), dtype=np.float64)
        row = _row(
            update,
            record,
            best_loss,
            best_update,
            step=step,
        )
        rows.append(row)
        print(json.dumps({"event": "state", **row}), flush=True)
        _write_csv(csv_path, rows)
        _write_json(
            summary_path,
            {
                "scope": "production_pf_custom_vjp_adam_1000step",
                "passed": False,
                "run_exit_code": None,
                "status": "running",
                "completed_updates": update + 1,
                "best_so_far_update": best_update,
                "best_so_far_loss": best_loss,
                "restore_validation": restore_validation,
            },
        )
        q_device = q_next
        optimizer_state = optimizer_state_next

    final_value, final_seconds, final_peak = _time_call(
        forward_compiled, q_device, arguments.physical_gpu
    )
    peak_memory_samples.append(final_peak)
    final_record = _record(q_device, (final_value, None))
    if not _valid(final_record, require_gradient=False):
        raise RuntimeError("invalid final long-run forward")
    if final_record["loss"] < best_loss:
        best_loss = final_record["loss"]
        best_update = TOTAL_UPDATES
    rows.append(
        _row(
            TOTAL_UPDATES,
            final_record,
            best_loss,
            best_update,
            final_seconds=final_seconds,
        )
    )
    _write_csv(csv_path, rows)
    print(json.dumps({"event": "state", **rows[-1]}), flush=True)
    if len(rows) != TOTAL_UPDATES + 1:
        raise RuntimeError(f"expected 1001 output rows, got {len(rows)}")

    losses = np.asarray([float(row["total_loss"]) for row in rows])
    global_best_update = int(np.argmin(losses))
    global_best_q = np.asarray(
        (
            float(rows[global_best_update]["q_logP"]),
            float(rows[global_best_update]["q_logv"]),
        ),
        dtype=np.float64,
    )
    legacy = _legacy_evaluation(problem, target, scales, global_best_q)
    times = np.asarray(continuation_times, dtype=np.float64)
    timing = {
        "continuation_value_and_grad_samples_seconds": times.tolist(),
        "continuation_value_and_grad_median_seconds": float(np.median(times)),
        "continuation_value_and_grad_mean_seconds": float(np.mean(times)),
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
        "preflight_max_crossings": observed,
    }
    summary = _summarize(rows, legacy, timing, restore_validation)
    _write_json(summary_path, summary)
    _write_report(report_path, summary)
    print(
        json.dumps(
            {
                "event": "complete",
                "passed": True,
                "completed_updates": TOTAL_UPDATES,
                "case": summary["classification"]["case"],
                "best_update": summary["global_best"]["update"],
                "best_loss": summary["global_best"]["loss"],
                "final_loss": summary["final"]["loss"],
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
    value.add_argument("--source-trajectory", type=Path, required=True)
    value.add_argument("--source-summary", type=Path, required=True)
    value.add_argument("--physical-gpu", type=int, default=1)
    value.add_argument("--output-dir", type=Path, required=True)
    return value


if __name__ == "__main__":
    run(parser().parse_args())
