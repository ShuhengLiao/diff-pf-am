"""Probe an end-to-end continuous-time nucleation gradient at 5 um."""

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
from src.pf.tasks.demo_ss316l_event_time_sensitivity_q13_4r_5um import (
    THERMAL_ENDPOINT_ATOL_K,
    _make_fixed_bracket_guard_function,
)
from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import (
    POC_N_STEPS,
    build_poc_problem,
    prepare_target,
)
from src.pf.tasks.stochastic_gradient.event_time_utility_rollout_5um import (
    FIXED_STEP,
)
from src.pf.tasks.stochastic_gradient.probe_continuous_time_nucleation_replay_5um import (
    EXPECTED_CURRENT_LOSS,
    EXPECTED_CURRENT_PROCESS,
    EXPECTED_EVENT_COUNT,
    _build_dense_schedule_jax,
    _continuous_times,
    _make_continuous_replay_forward,
)
from src.pf.tasks.stochastic_gradient.probe_event_time_gradient_5um import Q13
from src.pf.tasks.stochastic_gradient.probe_event_time_terminal_loss_5um import (
    _event_result,
)
from src.pf.tasks.validate_ss316l_event_time_e2e_backward_q13_5um import (
    _make_event_time_forward,
)


EXPECTED_CONTINUOUS_LOSS = 1.30159592628479
MAX_EVENTS_PER_STEP = 8
CONTINUOUS_EPSILON = FIXED_STEP / 64.0
PRODUCTION_STEP = FIXED_STEP / 16.0
GRADIENT_EPSILON = 1.0e-12


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _assert_loss(actual, expected, name):
    if not np.isclose(actual, expected, rtol=LOSS_RTOL, atol=LOSS_ATOL):
        raise RuntimeError(f"{name} changed: {actual} vs {expected}")


def _load_current(terminal_path, replay_path):
    terminal = _load_json(terminal_path)
    replay = _load_json(replay_path)
    current = terminal["current"]
    q = np.asarray(current["q"], dtype=np.float64)
    process = np.asarray((current["P_W"], current["v_mm_per_s"]), dtype=np.float64)
    loss = float(current["production_hard_loss"])
    fired_count = int(current["fired_event_count"])
    if q.shape != (2,) or not np.all(np.isfinite(q)):
        raise RuntimeError("terminal current q is not a finite two-vector")
    if not np.allclose(process, EXPECTED_CURRENT_PROCESS, rtol=0.0, atol=1.0e-5):
        raise RuntimeError("terminal current process changed")
    _assert_loss(loss, EXPECTED_CURRENT_LOSS, "terminal current loss")
    if fired_count != EXPECTED_EVENT_COUNT:
        raise RuntimeError("terminal current fired count changed")

    replay_current = replay["points"]["current"]
    if replay.get("scope") != "fixed_201_event_continuous_time_replay_with_hard_q_write_mask":
        raise RuntimeError("continuous replay scope changed")
    if not np.allclose(
        np.asarray(replay_current["q"], dtype=np.float64), q, rtol=0.0, atol=0.0
    ):
        raise RuntimeError("continuous replay current q changed")
    continuous_loss = float(replay_current["continuous_replay_loss_C"])
    _assert_loss(
        continuous_loss,
        EXPECTED_CONTINUOUS_LOSS,
        "continuous replay current loss",
    )
    if int(replay["event_validation"]["common_event_count"]) != EXPECTED_EVENT_COUNT:
        raise RuntimeError("continuous replay event count changed")
    return q, process, loss, continuous_loss


def _validate_production(name, result, expected_q=None):
    if result["event_transition_mismatch_count"] != 0:
        raise RuntimeError(f"{name} event transition mismatch is nonzero")
    if not np.array_equal(result["fired"], result["first_fire_step"] >= 0):
        raise RuntimeError(f"{name} fired set and first steps disagree")
    fired_steps = result["first_fire_step"][result["fired"]]
    if np.any((fired_steps < 1) | (fired_steps > POC_N_STEPS)):
        raise RuntimeError(f"{name} firing step lies outside the simulation")
    values = np.asarray((result["loss"], *result["process"]), dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise FloatingPointError(f"{name} production result is non-finite")
    if expected_q is not None and np.asarray(expected_q).shape != (2,):
        raise ValueError("expected_q must have shape (2,)")


def _production_record(q, result, current_ids):
    ids = np.flatnonzero(result["fired"]).astype(np.int32)
    common = np.intersect1d(current_ids, ids, assume_unique=True)
    new = np.setdiff1d(ids, current_ids, assume_unique=True)
    lost = np.setdiff1d(current_ids, ids, assume_unique=True)
    return {
        "q": np.asarray(q, dtype=np.float64).tolist(),
        "P_W": float(result["process"][0]),
        "v_mm_per_s": float(result["process"][1]),
        "production_hard_loss": float(result["loss"]),
        "fired_event_count": int(ids.size),
        "common_event_count": int(common.size),
        "new_event_count": int(new.size),
        "lost_event_count": int(lost.size),
    }


def _continuous_record(devices):
    loss, process, scheduled, written, overflow, maximum, finite_times = jax.device_get(
        devices
    )
    record = {
        "loss": float(np.asarray(loss)),
        "P_W": float(np.asarray(process)[0]),
        "v_mm_per_s": float(np.asarray(process)[1]),
        "scheduled_event_count": int(np.asarray(scheduled)),
        "written_event_count": int(np.asarray(written)),
        "slot_overflow_count": int(np.asarray(overflow)),
        "maximum_events_in_one_step": int(np.asarray(maximum)),
        "all_firing_times_finite": bool(np.asarray(finite_times)),
    }
    numerical = np.asarray(
        (record["loss"], record["P_W"], record["v_mm_per_s"]),
        dtype=np.float64,
    )
    if not np.all(np.isfinite(numerical)):
        raise FloatingPointError("continuous objective result is non-finite")
    return record


def _validate_continuous_structure(name, record):
    if record["scheduled_event_count"] != EXPECTED_EVENT_COUNT:
        raise RuntimeError(f"{name} did not schedule 201/201 events")
    if record["written_event_count"] != EXPECTED_EVENT_COUNT:
        raise RuntimeError(f"{name} did not write 201/201 events")
    if record["slot_overflow_count"] != 0:
        raise RuntimeError(f"{name} exceeded the static event-slot capacity")
    if record["maximum_events_in_one_step"] > MAX_EVENTS_PER_STEP:
        raise RuntimeError(f"{name} maximum slot occupancy is invalid")
    if not record["all_firing_times_finite"]:
        raise FloatingPointError(f"{name} firing times are non-finite")


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    current_q, expected_process, expected_loss, expected_continuous = _load_current(
        arguments.terminal_diagnostic, arguments.continuous_replay
    )
    normalization = _load_json(arguments.normalization)
    problem = build_poc_problem(arguments.tesr)
    target = prepare_target(arguments.target)
    scales = {
        "vgg": float(normalization["vgg"]),
        "mask": float(normalization["mask"]),
    }
    configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")

    accepted = int(problem["bank"].accepted_count)
    zero_shift = jnp.zeros((2,), dtype=jnp.float32)
    zero_timing = jnp.zeros((accepted,), dtype=jnp.float32)
    event_forward, _, _ = _make_event_time_forward(problem, target, scales)
    event_compiled = jax.jit(event_forward).lower(zero_shift, zero_timing).compile()

    def evaluate_production(q):
        shift = np.asarray(q, dtype=np.float64) - Q13
        result = _event_result(
            event_compiled(jnp.asarray(shift, dtype=jnp.float32), zero_timing),
            accepted,
        )
        _validate_production("production", result, q)
        return result

    current_production = evaluate_production(current_q)
    _assert_loss(current_production["loss"], expected_loss, "current production loss")
    if not np.allclose(
        current_production["process"], expected_process, rtol=0.0, atol=1.0e-5
    ):
        raise RuntimeError("current production process changed")
    current_ids = np.flatnonzero(current_production["fired"]).astype(np.int32)
    if current_ids.size != EXPECTED_EVENT_COUNT:
        raise RuntimeError("current production fired count changed")
    current_steps = current_production["first_fire_step"][current_ids]
    exact_guards = np.stack(
        (
            current_production["guard_before_fire"][current_ids],
            current_production["guard_at_fire"][current_ids],
        ),
        axis=1,
    )
    exact_times = _continuous_times(
        current_production, current_ids, "current"
    )

    guard_function = _make_fixed_bracket_guard_function(
        problem, current_ids, current_steps
    )
    current_q_jax = jnp.asarray(current_q, dtype=jnp.float32)
    modeled_guards = np.asarray(
        jax.jit(guard_function)(current_q_jax), dtype=np.float64
    )
    endpoint_error = float(np.max(np.abs(modeled_guards - exact_guards)))
    if endpoint_error > THERMAL_ENDPOINT_ATOL_K:
        raise RuntimeError(
            "modeled thermal guard differs from production endpoints: "
            f"{endpoint_error} K"
        )
    modeled_denominator = modeled_guards[:, 1] - modeled_guards[:, 0]
    if np.any(~np.isfinite(modeled_denominator)) or np.any(
        np.abs(modeled_denominator) <= 1.0e-12
    ):
        raise RuntimeError("modeled firing bracket denominator is invalid")
    modeled_times = (
        current_steps.astype(np.float64) - 1.0
        - modeled_guards[:, 0] / modeled_denominator
    )
    calibration_values = exact_times - modeled_times
    calibration = jax.lax.stop_gradient(
        jnp.asarray(calibration_values, dtype=jnp.float32)
    )
    fixed_step_bases = jnp.asarray(current_steps - 1, dtype=jnp.float32)
    fixed_event_ids = jnp.asarray(current_ids, dtype=jnp.int32)

    def continuous_firing_times(q):
        guards = guard_function(q)
        denominator = guards[:, 1] - guards[:, 0]
        modeled = fixed_step_bases - guards[:, 0] / denominator
        return modeled + calibration

    calibrated_current_times = np.asarray(
        jax.jit(continuous_firing_times)(current_q_jax), dtype=np.float64
    )
    calibrated_time_error = float(
        np.max(np.abs(calibrated_current_times - exact_times))
    )
    if not np.array_equal(
        np.ceil(calibrated_current_times).astype(np.int32), current_steps
    ):
        raise RuntimeError("calibrated current firing times changed timestep")

    replay_forward = _make_continuous_replay_forward(
        problem, target, scales, MAX_EVENTS_PER_STEP
    )

    def objective(q):
        firing_times = continuous_firing_times(q)
        schedule_ids, schedule_fractions, schedule_valid, overflow = (
            _build_dense_schedule_jax(
                fixed_event_ids,
                firing_times,
                MAX_EVENTS_PER_STEP,
            )
        )
        loss, process, scheduled, written = replay_forward(
            q - jnp.asarray(Q13, dtype=q.dtype),
            schedule_ids,
            schedule_fractions,
            schedule_valid,
        )
        maximum = jnp.max(
            jnp.sum(schedule_valid, axis=1, dtype=jnp.int32)
        )
        auxiliary = (
            process,
            scheduled,
            written,
            overflow,
            maximum,
            jnp.all(jnp.isfinite(firing_times)),
        )
        return loss, auxiliary

    forward_compiled = jax.jit(objective).lower(current_q_jax).compile()
    value_grad_compiled = jax.jit(
        jax.value_and_grad(objective, has_aux=True)
    ).lower(current_q_jax).compile()

    current_devices, gradient_device = value_grad_compiled(current_q_jax)
    current_devices[0].block_until_ready()
    current_record = _continuous_record(
        (current_devices[0], *current_devices[1])
    )
    _validate_continuous_structure("current", current_record)
    _assert_loss(
        current_record["loss"], expected_continuous, "current continuous primal"
    )
    gradient = np.asarray(jax.device_get(gradient_device), dtype=np.float64)
    gradient_norm = float(np.linalg.norm(gradient))
    gradient_valid = bool(
        np.all(np.isfinite(gradient)) and gradient_norm > GRADIENT_EPSILON
    )

    report = {
        "scope": "fixed_201_event_end_to_end_continuous_time_gradient",
        "current": {
            "q": current_q.tolist(),
            "P_W": float(current_production["process"][0]),
            "v_mm_per_s": float(current_production["process"][1]),
            "production_hard_loss": float(current_production["loss"]),
            "fired_event_count": int(current_ids.size),
            "continuous": current_record,
        },
        "gradient": {
            "g_continuous": gradient.tolist(),
            "norm": gradient_norm,
            "finite_and_nonzero": gradient_valid,
        },
        "structure_validation": {
            "fixed_event_count": int(current_ids.size),
            "static_event_capacity_per_step": MAX_EVENTS_PER_STEP,
            "observed_maximum_events_in_one_step": current_record[
                "maximum_events_in_one_step"
            ],
            "slot_overflow_count": current_record["slot_overflow_count"],
            "scheduled_event_count": current_record["scheduled_event_count"],
            "written_event_count": current_record["written_event_count"],
            "modeled_guard_endpoint_max_abs_error_K": endpoint_error,
            "guard_endpoint_tolerance_K": THERMAL_ENDPOINT_ATOL_K,
            "calibration_is_current_only_stop_gradient_constant": True,
            "calibrated_current_time_max_abs_error_step": calibrated_time_error,
            "ceil_and_sort_are_forward_routing_only": True,
            "timing_tangent_enters_through_within_step_fraction": True,
        },
        "continuous_sanity": None,
        "production_candidates": None,
        "gates": {
            "current_continuous_primal_reproduced": True,
            "gradient_finite_and_nonzero": gradient_valid,
            "continuous_down_better_than_current_and_up": False,
            "production_down_better_than_current_and_up": False,
        },
        "passed": False,
    }

    if gradient_valid:
        direction = -gradient / gradient_norm
        q_continuous_down = current_q + CONTINUOUS_EPSILON * direction
        q_continuous_up = current_q - CONTINUOUS_EPSILON * direction
        continuous_records = {}
        for name, q in (
            ("current", current_q),
            ("down", q_continuous_down),
            ("up", q_continuous_up),
        ):
            devices = forward_compiled(jnp.asarray(q, dtype=jnp.float32))
            devices[0].block_until_ready()
            record = _continuous_record((devices[0], *devices[1]))
            _validate_continuous_structure(f"continuous {name}", record)
            continuous_records[name] = {"q": np.asarray(q).tolist(), **record}
        continuous_gate = bool(
            continuous_records["down"]["loss"]
            < continuous_records["current"]["loss"]
            and continuous_records["down"]["loss"]
            < continuous_records["up"]["loss"]
        )

        q_production_down = current_q + PRODUCTION_STEP * direction
        q_production_up = current_q - PRODUCTION_STEP * direction
        down_production = evaluate_production(q_production_down)
        up_production = evaluate_production(q_production_up)
        down_record = _production_record(
            q_production_down, down_production, current_ids
        )
        up_record = _production_record(q_production_up, up_production, current_ids)
        production_gate = bool(
            down_record["production_hard_loss"] < current_production["loss"]
            and down_record["production_hard_loss"]
            < up_record["production_hard_loss"]
        )
        report["continuous_sanity"] = {
            "epsilon": CONTINUOUS_EPSILON,
            "direction": direction.tolist(),
            "states": continuous_records,
        }
        report["production_candidates"] = {
            "step": PRODUCTION_STEP,
            "down": down_record,
            "up": up_record,
        }
        report["gates"][
            "continuous_down_better_than_current_and_up"
        ] = continuous_gate
        report["gates"][
            "production_down_better_than_current_and_up"
        ] = production_gate

    report["passed"] = bool(all(report["gates"].values()))
    _write_json(reports / "continuous_time_gradient_probe.json", report)
    print(json.dumps({"event": "complete", **report}), flush=True)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tesr", type=Path, default=Path("data/neper/ex2_full_5um/raster.tesr")
    )
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, required=True)
    parser.add_argument("--terminal-diagnostic", type=Path, required=True)
    parser.add_argument("--continuous-replay", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
