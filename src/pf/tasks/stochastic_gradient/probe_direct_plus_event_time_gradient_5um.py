"""Probe direct thermal/PF plus Event-Time descent at SS316L Recover q6."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.ss316l_design.roi_vgg_design import configure_vgg_target
from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import (
    POC_N_STEPS,
    build_poc_problem,
    prepare_target,
)
from src.pf.tasks.stochastic_gradient.event_time_utility_rollout_5um import (
    FIXED_STEP,
)
from src.pf.tasks.stochastic_gradient.probe_event_time_gradient_5um import (
    GRADIENT_EPSILON,
    Q13,
    _make_pure_event_time_component_evaluator,
)
from src.pf.tasks.stochastic_gradient.probe_event_time_terminal_loss_5um import (
    _make_replay_forward,
)
from src.pf.tasks.stochastic_gradient.probe_event_time_zero_gradient_5um import (
    _make_hard_evaluator,
)
from src.pf.tasks.stochastic_gradient.probe_q5_q6_timing_contribution_5um import (
    EXPECTED_Q6_FIRED,
    EXPECTED_Q6_LOSS,
    EXPECTED_Q6_PROCESS,
    _assert_loss,
    _assert_process,
    _load_partial_rollout,
)


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _gradient_record(gradient):
    values = np.asarray(gradient, dtype=np.float64)
    return {
        "dL_dlogP": float(values[0]),
        "dL_dlogv": float(values[1]),
        "norm": float(np.linalg.norm(values)),
    }


def _make_dynamic_direct_evaluator(problem, target, scales, padded_count):
    def objective(log_shift, schedule_steps, selected_sites):
        replay_forward, _ = _make_replay_forward(
            problem, target, scales, log_shift
        )
        loss, implanted = replay_forward(schedule_steps, selected_sites)
        return loss, implanted

    zero_q = jnp.zeros((2,), dtype=jnp.float32)
    zero_schedule = jnp.full((padded_count,), -1, dtype=jnp.int32)
    zero_selected = jnp.zeros((padded_count,), dtype=bool)
    compiled = jax.jit(
        jax.value_and_grad(objective, argnums=0, has_aux=True)
    ).lower(zero_q, zero_schedule, zero_selected).compile()

    def evaluate(log_shift, schedule_steps, selected_sites):
        (loss_device, implanted_device), gradient_device = compiled(
            jnp.asarray(log_shift, dtype=jnp.float32),
            jnp.asarray(schedule_steps, dtype=jnp.int32),
            jnp.asarray(selected_sites, dtype=bool),
        )
        loss_device.block_until_ready()
        loss, implanted, gradient = jax.device_get(
            (loss_device, implanted_device, gradient_device)
        )
        loss = float(np.asarray(loss))
        implanted = int(np.asarray(implanted))
        gradient = np.asarray(gradient, dtype=np.float64)
        if not np.all(np.isfinite((loss, *gradient))):
            raise FloatingPointError(
                "fixed-schedule loss or direct gradient is non-finite"
            )
        return {"loss": loss, "implanted": implanted, "gradient": gradient}

    return evaluate


def _make_direct_evaluator(
    problem,
    target,
    scales,
    schedule_steps,
    selected_sites,
):
    schedule_steps = np.asarray(schedule_steps, dtype=np.int32)
    selected_sites = np.asarray(selected_sites, dtype=bool)
    evaluate_dynamic = _make_dynamic_direct_evaluator(
        problem, target, scales, schedule_steps.size
    )

    def evaluate(log_shift):
        return evaluate_dynamic(log_shift, schedule_steps, selected_sites)

    return evaluate


def _candidate_record(q, result):
    return {
        "q": np.asarray(q, dtype=np.float64).tolist(),
        "P_W": float(result["process"][0]),
        "v_mm_per_s": float(result["process"][1]),
        "production_hard_loss": float(result["loss"]),
        "fired_event_count": int(np.count_nonzero(result["fired"])),
    }


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    rollout_rows, shifts = _load_partial_rollout(arguments.partial_rollout)
    q6_shift = np.asarray(shifts[6], dtype=np.float64)
    _assert_loss(
        float(rollout_rows[6]["hard_loss"]),
        EXPECTED_Q6_LOSS,
        "partial rollout q6 loss",
    )

    normalization = json.loads(
        Path(arguments.normalization).read_text(encoding="utf-8")
    )
    problem = build_poc_problem(arguments.tesr)
    target = prepare_target(arguments.target)
    scales = {
        "vgg": float(normalization["vgg"]),
        "mask": float(normalization["mask"]),
    }
    configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")

    evaluate_hard = _make_hard_evaluator(problem, target, scales)
    q6_hard = evaluate_hard(q6_shift)
    _assert_process(q6_hard["process"], EXPECTED_Q6_PROCESS, "q6 process")
    _assert_loss(q6_hard["loss"], EXPECTED_Q6_LOSS, "q6 hard loss")
    q6_fired_ids = np.flatnonzero(q6_hard["fired"]).astype(np.int32)
    if q6_fired_ids.size != EXPECTED_Q6_FIRED:
        raise RuntimeError(
            f"q6 fired count changed: {q6_fired_ids.size} vs {EXPECTED_Q6_FIRED}"
        )

    evaluate_event_time = _make_pure_event_time_component_evaluator(
        problem, target, scales
    )
    event_time = evaluate_event_time(q6_shift)
    _assert_loss(event_time["loss"], q6_hard["loss"], "q6 Event-Time primal")
    if not np.array_equal(event_time["fired_ids"], q6_fired_ids):
        raise RuntimeError("Event-Time and production q6 fired IDs differ")
    firing_steps = np.asarray(event_time["firing_steps"], dtype=np.int32)
    if np.any((firing_steps < 1) | (firing_steps > POC_N_STEPS)):
        raise RuntimeError("q6 firing step lies outside the simulation")

    _, padded_count = _make_replay_forward(
        problem,
        target,
        scales,
        jnp.asarray(q6_shift, dtype=jnp.float32),
    )
    schedule = np.full((padded_count,), -1, dtype=np.int32)
    selected = np.zeros((padded_count,), dtype=bool)
    schedule[q6_fired_ids] = firing_steps
    selected[q6_fired_ids] = True

    evaluate_direct = _make_direct_evaluator(
        problem,
        target,
        scales,
        schedule,
        selected,
    )
    direct = evaluate_direct(q6_shift)
    if direct["implanted"] != EXPECTED_Q6_FIRED:
        raise RuntimeError(
            f"fixed schedule implanted {direct['implanted']} of {EXPECTED_Q6_FIRED}"
        )
    if direct["loss"] != q6_hard["loss"]:
        raise RuntimeError(
            "fixed-schedule primal does not exactly reproduce q6 production loss: "
            f"{direct['loss']} vs {q6_hard['loss']}"
        )

    g_direct = direct["gradient"]
    g_et = np.asarray(event_time["g_et"], dtype=np.float64)
    g_combined = g_direct + g_et
    if not np.all(np.isfinite(np.concatenate((g_direct, g_et, g_combined)))):
        raise FloatingPointError("direct, Event-Time, or combined gradient is non-finite")
    g_direct_norm = float(np.linalg.norm(g_direct))
    g_combined_norm = float(np.linalg.norm(g_combined))
    if g_direct_norm <= GRADIENT_EPSILON:
        raise FloatingPointError("direct thermal/PF gradient cannot be normalized")
    if g_combined_norm <= GRADIENT_EPSILON:
        raise FloatingPointError("combined gradient cannot be normalized")

    direction = -g_combined / g_combined_norm
    q6 = Q13 + q6_shift
    q_down = q6 + FIXED_STEP * direction
    q_up = q6 - FIXED_STEP * direction
    down = evaluate_hard(q_down - Q13)
    up = evaluate_hard(q_up - Q13)
    passed = bool(
        down["loss"] < q6_hard["loss"] and down["loss"] < up["loss"]
    )

    summary = {
        "q6_hard_loss": float(q6_hard["loss"]),
        "g_direct": _gradient_record(g_direct),
        "g_ET": _gradient_record(g_et),
        "g_combined": _gradient_record(g_combined),
        "q_down": _candidate_record(q_down, down),
        "q_up": _candidate_record(q_up, up),
        "pass": passed,
    }
    _write_json(reports / "direct_plus_event_time_gradient_probe.json", summary)
    print(
        json.dumps(
            {
                "event": "complete",
                "fixed_schedule_implanted_count": direct["implanted"],
                **summary,
            }
        ),
        flush=True,
    )


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tesr", type=Path, default=Path("data/neper/ex2_full_5um/raster.tesr")
    )
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, required=True)
    parser.add_argument("--partial-rollout", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
