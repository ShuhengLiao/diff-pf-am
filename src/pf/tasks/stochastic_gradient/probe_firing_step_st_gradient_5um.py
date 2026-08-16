"""Probe a seven-step firing-timestep ST gradient at the terminal 5 um point."""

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
    POC_N_STEPS,
    build_poc_problem,
    prepare_target,
)
from src.pf.tasks.stochastic_gradient.probe_direct_plus_event_time_gradient_5um import (
    _gradient_record,
    _make_dynamic_direct_evaluator,
)
from src.pf.tasks.stochastic_gradient.probe_event_time_gradient_5um import (
    GRADIENT_EPSILON,
    Q13,
    _make_pure_event_time_component_evaluator,
)
from src.pf.tasks.stochastic_gradient.probe_event_time_terminal_loss_5um import (
    _make_firing_step_st_forward,
    _make_replay_forward,
    _seven_step_weights,
)
from src.pf.tasks.stochastic_gradient.probe_event_time_zero_gradient_5um import (
    _make_hard_evaluator,
)
from src.pf.tasks.stochastic_gradient.probe_terminal_schedule_change_5um import (
    EXPECTED_FIRED_COUNT,
    _make_schedule_evaluator,
)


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


def _load_terminal_diagnostic(path):
    report = _load_json(path)
    current_q = np.asarray(report["current"]["q"], dtype=np.float64)
    old_q = np.asarray(report["candidate"]["q"], dtype=np.float64)
    if current_q.shape != (2,) or old_q.shape != (2,):
        raise RuntimeError("terminal diagnostic q vectors must have shape (2,)")
    if not np.all(np.isfinite(np.concatenate((current_q, old_q)))):
        raise RuntimeError("terminal diagnostic q vectors are non-finite")
    current_loss = float(report["current"]["production_hard_loss"])
    old_loss = float(report["candidate"]["production_hard_loss"])
    h16_step = float(report["h16_step"])
    schedule_penalty = float(report["decomposition"]["schedule_change_delta"])
    if not np.all(
        np.isfinite((current_loss, old_loss, h16_step, schedule_penalty))
    ):
        raise RuntimeError("terminal diagnostic scalars are non-finite")
    if h16_step <= 0.0 or schedule_penalty <= 0.0:
        raise RuntimeError("terminal h/16 step or schedule penalty is invalid")
    if int(report["current"]["fired_event_count"]) != EXPECTED_FIRED_COUNT:
        raise RuntimeError("terminal current fired count changed")
    if int(report["candidate"]["fired_event_count"]) != EXPECTED_FIRED_COUNT:
        raise RuntimeError("terminal candidate fired count changed")
    return current_q, old_q, current_loss, old_loss, h16_step, schedule_penalty


def _schedule_arrays(event_time, hard_fired, padded_count):
    fired_ids = np.asarray(event_time["fired_ids"], dtype=np.int32)
    firing_steps = np.asarray(event_time["firing_steps"], dtype=np.int32)
    if not np.array_equal(fired_ids, np.flatnonzero(hard_fired)):
        raise RuntimeError("Event-Time and production fired IDs differ")
    if np.any((firing_steps < 1) | (firing_steps > POC_N_STEPS)):
        raise RuntimeError("current firing step lies outside the simulation")
    schedule = np.full((padded_count,), -1, dtype=np.int32)
    selected = np.zeros((padded_count,), dtype=bool)
    continuous = np.zeros((padded_count,), dtype=np.float32)
    schedule[fired_ids] = firing_steps
    selected[fired_ids] = True
    continuous[fired_ids] = np.asarray(
        event_time["continuous_firing_steps"], dtype=np.float32
    )
    return fired_ids, firing_steps, schedule, selected, continuous


def _make_step_st_evaluator(
    problem,
    target,
    scales,
    current_shift,
    schedule,
    selected,
    continuous,
    frozen_write_masks,
):
    forward, padded_count, _ = _make_firing_step_st_forward(
        problem, target, scales, jnp.asarray(current_shift, dtype=jnp.float32)
    )
    if padded_count != schedule.size:
        raise RuntimeError("ST and reference padded site counts differ")

    def objective(continuous_steps):
        loss, implanted, weights = forward(
            schedule, selected, continuous_steps, frozen_write_masks
        )
        return loss, (implanted, weights)

    continuous_device = jnp.asarray(continuous, dtype=jnp.float32)
    compiled = jax.jit(
        jax.value_and_grad(objective, has_aux=True)
    ).lower(continuous_device).compile()

    def evaluate():
        (loss_aux, cotangent_device) = compiled(continuous_device)
        (loss_device, (implanted_device, weights_device)) = loss_aux
        loss_device.block_until_ready()
        loss, implanted, weights, cotangent = jax.device_get(
            (
                loss_device,
                implanted_device,
                weights_device,
                cotangent_device,
            )
        )
        values = np.concatenate(
            (
                np.asarray((loss,), dtype=np.float64),
                np.asarray(weights, dtype=np.float64).ravel(),
                np.asarray(cotangent, dtype=np.float64),
            )
        )
        if not np.all(np.isfinite(values)):
            raise FloatingPointError("ST loss, weights, or cotangent is non-finite")
        return {
            "loss": float(np.asarray(loss)),
            "implanted": int(np.asarray(implanted)),
            "weights": np.asarray(weights, dtype=np.float64),
            "cotangent": np.asarray(cotangent, dtype=np.float64),
        }

    return evaluate


def _validate_timing_paths(
    firing_steps,
    continuous_steps,
    fired_ids,
    frozen_write_masks,
    stencil,
):
    def one_event_weights(continuous, step):
        return _seven_step_weights(
            continuous[None], step[None], jnp.ones((1,), dtype=bool)
        )[0]

    steps_device = jnp.asarray(firing_steps, dtype=jnp.int32)
    continuous_device = jnp.asarray(continuous_steps, dtype=jnp.float32)
    weight_values = jax.vmap(one_event_weights)(
        continuous_device, steps_device
    )
    weight_derivatives = jax.vmap(jax.jacfwd(one_event_weights))(
        continuous_device, steps_device
    )
    weight_values, weight_derivatives = (
        np.asarray(value, dtype=np.float64)
        for value in jax.device_get((weight_values, weight_derivatives))
    )
    if not np.all(np.isfinite(weight_values)):
        raise FloatingPointError("seven-step timing weights are non-finite")
    if not np.allclose(np.sum(weight_values, axis=1), 1.0, rtol=1e-6, atol=1e-6):
        raise RuntimeError("seven-step timing weights are not normalized")

    frozen = np.asarray(frozen_write_masks, dtype=bool)[fired_ids]
    kernel = np.asarray(stencil.kernel_weights, dtype=np.float64)[fired_ids]
    valid_kernel = kernel * frozen.astype(np.float64)
    mask_counts = np.count_nonzero(frozen, axis=1)
    masks_nonempty = bool(np.all(mask_counts > 0))
    late_records = {}
    late_paths_pass = True
    for offset, column in ((1, 4), (2, 5), (3, 6)):
        derivatives = weight_derivatives[:, column]
        derivative_nonzero = bool(np.all(np.abs(derivatives) > 0.0))
        implantation_tangent_l1 = float(
            np.sum(np.abs(derivatives)[:, None] * valid_kernel)
        )
        path_nonzero = implantation_tangent_l1 > 0.0
        late_paths_pass = late_paths_pass and derivative_nonzero and path_nonzero
        late_records[f"k_plus_{offset}"] = {
            "minimum_absolute_weight_derivative": float(
                np.min(np.abs(derivatives))
            ),
            "implantation_tangent_l1": implantation_tangent_l1,
            "weight_derivative_nonzero_for_all_events": derivative_nonzero,
            "implantation_tangent_path_nonzero": path_nonzero,
        }
    return {
        "all_frozen_write_masks_nonempty": masks_nonempty,
        "minimum_frozen_write_mask_cells": int(np.min(mask_counts)),
        "maximum_frozen_write_mask_cells": int(np.max(mask_counts)),
        "weights_finite_and_normalized": True,
        "late_tangent_paths": late_records,
        "all_late_tangent_paths_nonzero": bool(late_paths_pass),
    }


def _candidate_schedule_metrics(current_ids, current_steps, candidate):
    candidate_ids = np.flatnonzero(candidate["fired"]).astype(np.int32)
    common = np.intersect1d(current_ids, candidate_ids, assume_unique=True)
    current_lookup = np.full(
        (max(int(np.max(current_ids)), int(np.max(candidate_ids))) + 1,),
        -1,
        dtype=np.int32,
    )
    current_lookup[current_ids] = current_steps
    candidate_steps = candidate["first_fire_step"][common]
    differences = candidate_steps - current_lookup[common]
    return {
        "fired_event_count": int(candidate_ids.size),
        "common_event_count": int(common.size),
        "common_firing_step_changed_count": int(np.count_nonzero(differences)),
        "common_mean_absolute_firing_step_change": float(
            np.mean(np.abs(differences)) if common.size else 0.0
        ),
    }


def _candidate_record(q, hard, schedule, current_ids, current_steps):
    return {
        "q": np.asarray(q, dtype=np.float64).tolist(),
        "P_W": float(hard["process"][0]),
        "v_mm_per_s": float(hard["process"][1]),
        "production_hard_loss": float(hard["loss"]),
        **_candidate_schedule_metrics(
            current_ids, current_steps, schedule
        ),
    }


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    (
        current_q,
        old_q,
        expected_current_loss,
        expected_old_loss,
        h16_step,
        known_schedule_penalty,
    ) = _load_terminal_diagnostic(arguments.terminal_diagnostic)
    normalization = _load_json(arguments.normalization)
    problem = build_poc_problem(arguments.tesr)
    target = prepare_target(arguments.target)
    scales = {
        "vgg": float(normalization["vgg"]),
        "mask": float(normalization["mask"]),
    }
    configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")

    current_shift = current_q - Q13
    evaluate_hard = _make_hard_evaluator(problem, target, scales)
    evaluate_schedule = _make_schedule_evaluator(problem, target, scales)
    evaluate_event_time = _make_pure_event_time_component_evaluator(
        problem, target, scales
    )

    current_hard = evaluate_hard(current_shift)
    _assert_loss(current_hard["loss"], expected_current_loss, "current hard loss")
    if np.count_nonzero(current_hard["fired"]) != EXPECTED_FIRED_COUNT:
        raise RuntimeError("current production fired count changed")
    current_schedule_result = evaluate_schedule(current_shift)
    _assert_loss(
        current_schedule_result["loss"], current_hard["loss"], "current schedule primal"
    )
    event_time = evaluate_event_time(current_shift)
    _assert_loss(event_time["loss"], current_hard["loss"], "Event-Time primal")

    reference_forward, padded_count = _make_replay_forward(
        problem,
        target,
        scales,
        jnp.asarray(current_shift, dtype=jnp.float32),
        return_write_masks=True,
    )
    (
        fired_ids,
        firing_steps,
        schedule,
        selected,
        continuous,
    ) = _schedule_arrays(event_time, current_hard["fired"], padded_count)
    if fired_ids.size != EXPECTED_FIRED_COUNT:
        raise RuntimeError("current Event-Time fired count changed")
    if not np.array_equal(
        current_schedule_result["first_fire_step"][fired_ids], firing_steps
    ):
        raise RuntimeError("current production and Event-Time firing steps differ")

    reference_compiled = jax.jit(reference_forward).lower(
        jnp.asarray(schedule), jnp.asarray(selected)
    ).compile()
    reference_devices = reference_compiled(schedule, selected)
    reference_devices[0].block_until_ready()
    reference_loss, reference_implanted, frozen_write_masks = jax.device_get(
        reference_devices
    )
    reference_loss = float(np.asarray(reference_loss))
    reference_implanted = int(np.asarray(reference_implanted))
    frozen_write_masks = np.asarray(frozen_write_masks, dtype=bool)
    _assert_loss(reference_loss, current_hard["loss"], "reference replay")

    stencil = build_compact_sphere_stencil(
        problem["config"], problem["bank"], problem["sphere_config"]
    )
    path_validation = _validate_timing_paths(
        firing_steps,
        event_time["continuous_firing_steps"],
        fired_ids,
        frozen_write_masks,
        stencil,
    )

    evaluate_step_st = _make_step_st_evaluator(
        problem,
        target,
        scales,
        current_shift,
        schedule,
        selected,
        continuous,
        frozen_write_masks,
    )
    step_st = evaluate_step_st()
    hard_primal_exact = bool(step_st["loss"] == current_hard["loss"])
    fired_cotangent = step_st["cotangent"][fired_ids]
    ds_dq = np.asarray(event_time["dtstar_dq"], dtype=np.float64)
    g_step_st = fired_cotangent @ ds_dq
    g_step_st = np.asarray(g_step_st, dtype=np.float64)

    evaluate_direct = _make_dynamic_direct_evaluator(
        problem, target, scales, padded_count
    )
    direct = evaluate_direct(current_shift, schedule, selected)
    if direct["implanted"] != EXPECTED_FIRED_COUNT:
        raise RuntimeError("current direct replay did not implant 201/201 events")
    if direct["loss"] != current_hard["loss"]:
        raise RuntimeError("current direct replay did not exactly reproduce production")
    g_direct = np.asarray(direct["gradient"], dtype=np.float64)
    g_new = g_direct + g_step_st
    gradients_finite = bool(
        np.all(np.isfinite(np.concatenate((g_direct, g_step_st, g_new))))
    )
    g_step_st_norm = float(np.linalg.norm(g_step_st))
    g_new_norm = float(np.linalg.norm(g_new))
    old_delta = old_q - current_q
    timing_prediction = float(np.dot(g_step_st, old_delta))

    down_record = None
    up_record = None
    direction = None
    if gradients_finite and g_new_norm > GRADIENT_EPSILON:
        direction = -g_new / g_new_norm
        q_down = current_q + h16_step * direction
        q_up = current_q - h16_step * direction
        down_hard = evaluate_hard(q_down - Q13)
        up_hard = evaluate_hard(q_up - Q13)
        down_schedule = evaluate_schedule(q_down - Q13)
        up_schedule = evaluate_schedule(q_up - Q13)
        _assert_loss(down_schedule["loss"], down_hard["loss"], "down production")
        _assert_loss(up_schedule["loss"], up_hard["loss"], "up production")
        down_record = _candidate_record(
            q_down, down_hard, down_schedule, fired_ids, firing_steps
        )
        up_record = _candidate_record(
            q_up, up_hard, up_schedule, fired_ids, firing_steps
        )

    gates = {
        "hard_primal_exact": hard_primal_exact,
        "hard_implantation_201_of_201": bool(
            reference_implanted == EXPECTED_FIRED_COUNT
            and step_st["implanted"] == EXPECTED_FIRED_COUNT
        ),
        "frozen_write_masks_valid": bool(
            path_validation["all_frozen_write_masks_nonempty"]
        ),
        "seven_step_tangent_paths_valid": bool(
            path_validation["weights_finite_and_normalized"]
            and path_validation["all_late_tangent_paths_nonzero"]
        ),
        "g_step_ST_finite_nonzero": bool(
            np.all(np.isfinite(g_step_st))
            and g_step_st_norm > GRADIENT_EPSILON
        ),
        "timing_prediction_positive": bool(timing_prediction > 0.0),
        "g_new_finite_nonzero": bool(
            gradients_finite and g_new_norm > GRADIENT_EPSILON
        ),
        "down_below_current": bool(
            down_record is not None
            and down_record["production_hard_loss"] < current_hard["loss"]
        ),
        "down_below_up": bool(
            down_record is not None
            and up_record is not None
            and down_record["production_hard_loss"]
            < up_record["production_hard_loss"]
        ),
    }
    passed = bool(all(gates.values()))
    report = {
        "current": {
            "q": current_q.tolist(),
            "P_W": float(current_hard["process"][0]),
            "v_mm_per_s": float(current_hard["process"][1]),
            "production_hard_loss": float(current_hard["loss"]),
            "fired_event_count": int(fired_ids.size),
        },
        "old_failed_candidate": {
            "q": old_q.tolist(),
            "production_hard_loss": expected_old_loss,
            "delta_q": old_delta.tolist(),
            "known_schedule_penalty": known_schedule_penalty,
        },
        "h16_step": h16_step,
        "reference_replay": {
            "loss": reference_loss,
            "implanted_count": reference_implanted,
        },
        "step_ST_primal": {
            "loss": step_st["loss"],
            "implanted_count": step_st["implanted"],
            "exact_hard_primal": hard_primal_exact,
        },
        "backward_path_validation": path_validation,
        "g_direct": _gradient_record(g_direct),
        "g_step_ST": _gradient_record(g_step_st),
        "g_new": _gradient_record(g_new),
        "timing_prediction_old_failed_direction": timing_prediction,
        "descent_direction": None if direction is None else direction.tolist(),
        "q_down": down_record,
        "q_up": up_record,
        "gates": gates,
        "pass": passed,
    }
    _write_json(reports / "firing_step_st_gradient_probe.json", report)
    print(json.dumps({"event": "complete", **report}), flush=True)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tesr", type=Path, default=Path("data/neper/ex2_full_5um/raster.tesr")
    )
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, required=True)
    parser.add_argument("--terminal-diagnostic", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
