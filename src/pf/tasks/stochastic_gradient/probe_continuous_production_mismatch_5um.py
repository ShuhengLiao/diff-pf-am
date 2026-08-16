"""Trace continuous-versus-production mismatch at two existing down points."""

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
from src.pf.tasks.stochastic_gradient.probe_continuous_time_gradient_5um import (
    MAX_EVENTS_PER_STEP,
)
from src.pf.tasks.stochastic_gradient.probe_continuous_time_nucleation_replay_5um import (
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


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _assert_close(actual, expected, name):
    if not np.isclose(actual, expected, rtol=LOSS_RTOL, atol=LOSS_ATOL):
        raise RuntimeError(f"{name} changed: {actual} vs {expected}")


def _load_points(path):
    report = _load_json(path)
    current_q = np.asarray(report["current"]["q"], dtype=np.float64)
    direction = np.asarray(
        report["continuous_sanity"]["direction"], dtype=np.float64
    )
    epsilon = float(report["continuous_sanity"]["epsilon"])
    h64 = report["continuous_sanity"]["states"]["down"]
    h16 = report["production_candidates"]["down"]
    production_step = float(report["production_candidates"]["step"])
    points = {
        "h64_down": {
            "q": np.asarray(h64["q"], dtype=np.float64),
            "expected_ad_continuous_loss": float(h64["loss"]),
            "expected_production_loss": None,
            "step": epsilon,
        },
        "h16_down": {
            "q": np.asarray(h16["q"], dtype=np.float64),
            "expected_ad_continuous_loss": None,
            "expected_production_loss": float(h16["production_hard_loss"]),
            "step": production_step,
        },
    }
    if current_q.shape != (2,) or direction.shape != (2,):
        raise RuntimeError("current q or direction is not a two-vector")
    if not np.all(np.isfinite(np.concatenate((current_q, direction)))):
        raise FloatingPointError("current q or direction is non-finite")
    direction_norm = float(np.linalg.norm(direction))
    if not np.isclose(direction_norm, 1.0, rtol=1.0e-6, atol=1.0e-6):
        raise RuntimeError("recorded continuous direction is not normalized")
    for name, point in points.items():
        if point["q"].shape != (2,) or not np.all(np.isfinite(point["q"])):
            raise RuntimeError(f"{name} q is invalid")
        expected_q = current_q + point["step"] * direction
        if not np.allclose(point["q"], expected_q, rtol=0.0, atol=1.0e-12):
            raise RuntimeError(f"{name} q does not match its recorded step")
    return {
        "source": report,
        "current_q": current_q,
        "direction": direction,
        "current_production_loss": float(
            report["current"]["production_hard_loss"]
        ),
        "current_ad_continuous_loss": float(report["current"]["continuous"]["loss"]),
        "points": points,
    }


def _validate_production(name, result):
    if result["event_transition_mismatch_count"] != 0:
        raise RuntimeError(f"{name} event transition mismatch is nonzero")
    if not np.array_equal(result["fired"], result["first_fire_step"] >= 0):
        raise RuntimeError(f"{name} fired set and first steps disagree")
    fired_steps = result["first_fire_step"][result["fired"]]
    if np.any((fired_steps < 1) | (fired_steps > POC_N_STEPS)):
        raise RuntimeError(f"{name} firing step lies outside the simulation")
    finite = np.asarray((result["loss"], *result["process"]), dtype=np.float64)
    if not np.all(np.isfinite(finite)):
        raise FloatingPointError(f"{name} production result is non-finite")


def _event_set_record(current_ids, point_ids):
    common = np.intersect1d(current_ids, point_ids, assume_unique=True)
    new = np.setdiff1d(point_ids, current_ids, assume_unique=True)
    lost = np.setdiff1d(current_ids, point_ids, assume_unique=True)
    return {
        "fired_event_count": int(point_ids.size),
        "common_event_count": int(common.size),
        "new_event_count": int(new.size),
        "lost_event_count": int(lost.size),
        "new_event_ids": new.tolist(),
        "lost_event_ids": lost.tolist(),
        "identical_to_current": bool(np.array_equal(point_ids, current_ids)),
    }


def _step_change_record(current_steps, point_steps):
    difference = point_steps - current_steps
    absolute = np.abs(difference)
    return {
        "unchanged_count": int(np.count_nonzero(difference == 0)),
        "changed_count": int(np.count_nonzero(difference != 0)),
        "earlier_count": int(np.count_nonzero(difference < 0)),
        "later_count": int(np.count_nonzero(difference > 0)),
        "mean_absolute_step_change": float(np.mean(absolute)),
        "max_absolute_step_change": int(np.max(absolute)),
    }


def _make_schedule_builder(event_ids):
    fixed_ids = jnp.asarray(event_ids, dtype=jnp.int32)

    @jax.jit
    def build(times):
        return _build_dense_schedule_jax(
            fixed_ids,
            times,
            MAX_EVENTS_PER_STEP,
        )

    def evaluate(times, name):
        times = np.asarray(times, dtype=np.float32)
        if times.shape != (EXPECTED_EVENT_COUNT,) or not np.all(np.isfinite(times)):
            raise RuntimeError(f"{name} times are invalid")
        devices = build(jnp.asarray(times, dtype=jnp.float32))
        dense_ids, fractions, valid, overflow = jax.device_get(devices)
        record = {
            "event_ids": np.asarray(dense_ids, dtype=np.int32),
            "fractions": np.asarray(fractions, dtype=np.float32),
            "valid": np.asarray(valid, dtype=bool),
            "overflow_count": int(np.asarray(overflow)),
        }
        record["maximum_events_in_one_step"] = int(
            np.max(np.sum(record["valid"], axis=1))
        )
        if record["overflow_count"] != 0:
            raise RuntimeError(f"{name} schedule exceeded slot capacity")
        if int(np.count_nonzero(record["valid"])) != EXPECTED_EVENT_COUNT:
            raise RuntimeError(f"{name} schedule does not contain 201 events")
        return record

    return evaluate


def _run_replay(compiled, q, schedule, name):
    devices = compiled(
        jnp.asarray(np.asarray(q) - Q13, dtype=jnp.float32),
        jnp.asarray(schedule["event_ids"], dtype=jnp.int32),
        jnp.asarray(schedule["fractions"], dtype=jnp.float32),
        jnp.asarray(schedule["valid"], dtype=bool),
    )
    devices[0].block_until_ready()
    loss, process, scheduled, written = jax.device_get(devices)
    record = {
        "loss": float(np.asarray(loss)),
        "P_W": float(np.asarray(process)[0]),
        "v_mm_per_s": float(np.asarray(process)[1]),
        "scheduled_event_count": int(np.asarray(scheduled)),
        "written_event_count": int(np.asarray(written)),
        "slot_overflow_count": schedule["overflow_count"],
        "maximum_events_in_one_step": schedule[
            "maximum_events_in_one_step"
        ],
    }
    if not np.all(
        np.isfinite((record["loss"], record["P_W"], record["v_mm_per_s"]))
    ):
        raise FloatingPointError(f"{name} replay is non-finite")
    if record["scheduled_event_count"] != EXPECTED_EVENT_COUNT:
        raise RuntimeError(f"{name} did not schedule 201/201 events")
    if record["written_event_count"] != EXPECTED_EVENT_COUNT:
        raise RuntimeError(f"{name} did not write 201/201 events")
    print(json.dumps({"event": "replay", "name": name, **record}), flush=True)
    return record


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    inputs = _load_points(arguments.continuous_gradient)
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

    def production(q, name):
        result = _event_result(
            event_compiled(
                jnp.asarray(np.asarray(q) - Q13, dtype=jnp.float32),
                zero_timing,
            ),
            accepted,
        )
        _validate_production(name, result)
        return result

    current = production(inputs["current_q"], "current")
    _assert_close(
        current["loss"], inputs["current_production_loss"], "current production"
    )
    current_ids = np.flatnonzero(current["fired"]).astype(np.int32)
    if current_ids.size != EXPECTED_EVENT_COUNT:
        raise RuntimeError("current production does not contain 201 events")
    current_steps = current["first_fire_step"][current_ids]
    current_exact_times = _continuous_times(current, current_ids, "current")

    guard_function = _make_fixed_bracket_guard_function(
        problem, current_ids, current_steps
    )
    current_q_jax = jnp.asarray(inputs["current_q"], dtype=jnp.float32)
    modeled_current_guards = np.asarray(
        jax.jit(guard_function)(current_q_jax), dtype=np.float64
    )
    exact_current_guards = np.stack(
        (
            current["guard_before_fire"][current_ids],
            current["guard_at_fire"][current_ids],
        ),
        axis=1,
    )
    endpoint_error = float(
        np.max(np.abs(modeled_current_guards - exact_current_guards))
    )
    if endpoint_error > THERMAL_ENDPOINT_ATOL_K:
        raise RuntimeError("modeled current guards do not reproduce production")
    denominator = modeled_current_guards[:, 1] - modeled_current_guards[:, 0]
    modeled_current_times = (
        current_steps.astype(np.float64)
        - 1.0
        - modeled_current_guards[:, 0] / denominator
    )
    calibration = jax.lax.stop_gradient(
        jnp.asarray(current_exact_times - modeled_current_times, dtype=jnp.float32)
    )
    step_bases = jnp.asarray(current_steps - 1, dtype=jnp.float32)

    @jax.jit
    def evaluate_ad_times(q):
        guards = guard_function(q)
        delta = guards[:, 1] - guards[:, 0]
        return step_bases - guards[:, 0] / delta + calibration

    schedule_builder = _make_schedule_builder(current_ids)
    replay_forward = _make_continuous_replay_forward(
        problem, target, scales, MAX_EVENTS_PER_STEP
    )
    sample = schedule_builder(current_exact_times, "current_sample")
    replay_compiled = jax.jit(replay_forward).lower(
        zero_shift,
        jnp.asarray(sample["event_ids"], dtype=jnp.int32),
        jnp.asarray(sample["fractions"], dtype=jnp.float32),
        jnp.asarray(sample["valid"], dtype=bool),
    ).compile()

    current_ad_times = np.asarray(
        evaluate_ad_times(current_q_jax), dtype=np.float64
    )
    current_ad_schedule = schedule_builder(current_ad_times, "current_ad")
    current_ad_replay = _run_replay(
        replay_compiled,
        inputs["current_q"],
        current_ad_schedule,
        "current_ad_continuous",
    )
    _assert_close(
        current_ad_replay["loss"],
        inputs["current_ad_continuous_loss"],
        "current AD continuous replay",
    )

    point_reports = {}
    for name, point in inputs["points"].items():
        result = production(point["q"], name)
        if point["expected_production_loss"] is not None:
            _assert_close(
                result["loss"],
                point["expected_production_loss"],
                f"{name} production",
            )
        point_ids = np.flatnonzero(result["fired"]).astype(np.int32)
        event_set = _event_set_record(current_ids, point_ids)
        point_report = {
            "q": point["q"].tolist(),
            "step": point["step"],
            "P_W": float(result["process"][0]),
            "v_mm_per_s": float(result["process"][1]),
            "production_hard_loss": float(result["loss"]),
            "production_delta_from_current": float(result["loss"] - current["loss"]),
            "event_set": event_set,
            "attribution_valid": False,
            "firing_step_changes": None,
            "timing_comparison": None,
            "replays": None,
            "decomposition": None,
            "verdict": "inconclusive_fired_set_changed",
        }
        if not event_set["identical_to_current"]:
            point_reports[name] = point_report
            continue

        point_steps = result["first_fire_step"][current_ids]
        exact_times = _continuous_times(result, current_ids, name)
        ad_times = np.asarray(
            evaluate_ad_times(jnp.asarray(point["q"], dtype=jnp.float32)),
            dtype=np.float64,
        )
        if not np.all(np.isfinite(ad_times)):
            raise FloatingPointError(f"{name} AD firing times are non-finite")
        if np.any((ad_times <= 0.0) | (ad_times > POC_N_STEPS)):
            raise RuntimeError(f"{name} AD firing times leave the simulation")
        exact_mapped = np.ceil(exact_times).astype(np.int32)
        ad_mapped = np.ceil(ad_times).astype(np.int32)
        exact_match = exact_mapped == point_steps
        ad_match = ad_mapped == point_steps
        timing_difference = ad_times - exact_times
        point_report["firing_step_changes"] = _step_change_record(
            current_steps, point_steps
        )
        point_report["timing_comparison"] = {
            "exact_ceil_match_count": int(np.count_nonzero(exact_match)),
            "exact_ceil_mismatch_event_ids": current_ids[~exact_match].tolist(),
            "ad_ceil_match_count": int(np.count_nonzero(ad_match)),
            "ad_ceil_mismatch_event_ids": current_ids[~ad_match].tolist(),
            "ad_minus_exact_mean_step": float(np.mean(timing_difference)),
            "ad_minus_exact_mean_absolute_step": float(
                np.mean(np.abs(timing_difference))
            ),
            "ad_minus_exact_max_absolute_step": float(
                np.max(np.abs(timing_difference))
            ),
        }
        if not np.all(exact_match):
            point_report["verdict"] = "inconclusive_exact_crossing_mismatch"
            point_reports[name] = point_report
            continue

        schedules = {
            "current_integer": schedule_builder(
                current_steps.astype(np.float32), f"{name}_current_integer"
            ),
            "point_integer": schedule_builder(
                point_steps.astype(np.float32), f"{name}_point_integer"
            ),
            "exact_continuous": schedule_builder(
                exact_times, f"{name}_exact_continuous"
            ),
            "ad_continuous": schedule_builder(
                ad_times, f"{name}_ad_continuous"
            ),
        }
        replays = {
            schedule_name: _run_replay(
                replay_compiled,
                point["q"],
                schedule,
                f"{name}_{schedule_name}",
            )
            for schedule_name, schedule in schedules.items()
        }
        if point["expected_ad_continuous_loss"] is not None:
            _assert_close(
                replays["ad_continuous"]["loss"],
                point["expected_ad_continuous_loss"],
                f"{name} AD continuous replay",
            )
        ad_time_effect = (
            replays["exact_continuous"]["loss"]
            - replays["ad_continuous"]["loss"]
        )
        integer_effect = (
            replays["point_integer"]["loss"]
            - replays["exact_continuous"]["loss"]
        )
        production_residual = result["loss"] - replays["point_integer"]["loss"]
        total = result["loss"] - replays["ad_continuous"]["loss"]
        closure = ad_time_effect + integer_effect + production_residual
        closure_error = closure - total
        integer_reproduces = bool(
            np.isclose(
                replays["point_integer"]["loss"],
                result["loss"],
                rtol=LOSS_RTOL,
                atol=LOSS_ATOL,
            )
        )
        if not np.isclose(closure, total, rtol=1.0e-6, atol=1.0e-6):
            raise RuntimeError(f"{name} decomposition does not close")
        if not integer_reproduces:
            verdict = "integer_replay_does_not_reproduce_production"
        elif name == "h64_down" and result["loss"] < current["loss"]:
            verdict = "smaller_step_descends_in_production"
        elif name == "h64_down":
            verdict = "continuous_descent_becomes_integer_production_nondescending"
        else:
            verdict = "integer_schedule_reproduces_h16_production"
        point_report.update(
            {
                "attribution_valid": True,
                "replays": replays,
                "decomposition": {
                    "ad_time_effect_exact_minus_ad": float(ad_time_effect),
                    "integer_schedule_effect_integer_minus_exact": float(
                        integer_effect
                    ),
                    "production_residual": float(production_residual),
                    "production_minus_ad_continuous": float(total),
                    "closure_sum": float(closure),
                    "closure_error": float(closure_error),
                    "integer_replay_reproduces_production": integer_reproduces,
                    "loss_tolerance_rtol": LOSS_RTOL,
                    "loss_tolerance_atol": LOSS_ATOL,
                },
                "verdict": verdict,
            }
        )
        point_reports[name] = point_report

    h64 = point_reports["h64_down"]
    if h64["verdict"] == "smaller_step_descends_in_production":
        overall = "h16_failure_includes_step_size_effect"
    elif h64["verdict"] == "continuous_descent_becomes_integer_production_nondescending":
        overall = "continuous_integer_mismatch_present_at_h64_scale"
    else:
        overall = "inconclusive_at_h64_scale"
    report = {
        "scope": "same_q_fixed_201_event_continuous_integer_production_mismatch",
        "current": {
            "q": inputs["current_q"].tolist(),
            "P_W": float(current["process"][0]),
            "v_mm_per_s": float(current["process"][1]),
            "production_hard_loss": float(current["loss"]),
            "fired_event_count": int(current_ids.size),
            "ad_continuous_replay": current_ad_replay,
        },
        "fixed_bracket_calibration": {
            "current_only_stop_gradient_constant": True,
            "modeled_guard_endpoint_max_abs_error_K": endpoint_error,
            "guard_endpoint_tolerance_K": THERMAL_ENDPOINT_ATOL_K,
        },
        "points": point_reports,
        "overall_verdict": overall,
        "no_new_parameter_points": True,
        "no_gradient_or_surrogate_added": True,
    }
    _write_json(reports / "continuous_production_mismatch.json", report)
    print(json.dumps({"event": "complete", **report}), flush=True)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tesr", type=Path, default=Path("data/neper/ex2_full_5um/raster.tesr")
    )
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, required=True)
    parser.add_argument("--continuous-gradient", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
