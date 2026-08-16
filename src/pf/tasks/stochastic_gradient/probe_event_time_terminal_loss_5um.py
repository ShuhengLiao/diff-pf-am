"""Measure terminal-loss change from common-event timing alone at Recover q13."""

from __future__ import annotations

import argparse
import json
from math import prod
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.implantation import (
    apply_compact_spheres,
    scatter_compact_spheres,
)
from src.pf.gaussian_nucleation.compact_sphere.integrator import (
    make_subcycled_ac_integrator,
)
from src.pf.gaussian_nucleation.compact_sphere.state import (
    CompactSphereHardState,
    CompactSpherePFState,
)
from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    build_compact_sphere_stencil,
)
from src.pf.gaussian_nucleation.compact_sphere.threshold import (
    initialize_lifecycle,
)
from src.pf.ss316l_design.roi_vgg_design import (
    _two_level_remat_scan,
    configure_vgg_target,
    melt_soft_mask,
    overflow_relu_loss,
    xz_center_slice,
)
from src.pf.tasks.audit_ss316l_recover_q13_to_4r_events_5um import (
    EXPECTED_POINTS,
    LOSS_ATOL,
    LOSS_RTOL,
)
from src.pf.tasks.demo_ss316l_event_time_sensitivity_q13_4r_5um import (
    _continuous_crossing,
    _fixed_path_sensitivity,
)
from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import (
    POC_N_STEPS,
    POC_REMAT_CHUNK_STEPS,
    build_poc_problem,
    prepare_target,
)
from src.pf.tasks.validate_ss316l_event_time_e2e_backward_q13_5um import (
    _locked_process,
    _make_event_time_forward,
    _make_loss_snapshot,
)


EXPECTED_Q13_LOSS = 1.5752023458480835
EXPECTED_4R_LOSS = 1.5188887119293213
EXPECTED_4R_PROCESS = np.asarray(
    (197.10145568847656, 384.5888671875), dtype=np.float64
)


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _validate_q13_poc(summary):
    q13_loss = float(summary["q13_loss"])
    hard_4r_loss = float(summary["candidate_losses"]["local"])
    direction = np.asarray(summary["d_local"], dtype=np.float64)
    radius = float(summary["radius_4r"])
    delta_q = radius * direction
    if not np.isclose(
        q13_loss, EXPECTED_Q13_LOSS, rtol=LOSS_RTOL, atol=LOSS_ATOL
    ):
        raise RuntimeError("q13 POC baseline loss changed")
    if not np.isclose(
        hard_4r_loss, EXPECTED_4R_LOSS, rtol=LOSS_RTOL, atol=LOSS_ATOL
    ):
        raise RuntimeError("q13 POC local 4r loss changed")
    if direction.shape != (2,) or not np.all(np.isfinite(direction)):
        raise RuntimeError("q13 POC local direction is invalid")
    if not np.isfinite(radius) or radius <= 0.0:
        raise RuntimeError("q13 POC 4r radius is invalid")
    process = np.asarray(
        jax.device_get(
            _locked_process(jnp.asarray(delta_q, dtype=jnp.float32))
        ),
        dtype=np.float64,
    )
    if not np.allclose(process, EXPECTED_4R_PROCESS, rtol=0.0, atol=1.0e-5):
        raise RuntimeError(f"local 4r process changed: {process.tolist()}")
    return delta_q


def _event_result(device_result, accepted):
    values = jax.device_get(
        (
            device_result["process"],
            device_result["L_ref"],
            device_result["hard_fired"][:accepted],
            device_result["first_fire_step"],
            device_result["guard_before_fire"],
            device_result["guard_at_fire"],
            device_result["event_transition_mismatch_count"],
        )
    )
    return {
        "process": np.asarray(values[0], dtype=np.float64),
        "loss": float(np.asarray(values[1])),
        "fired": np.asarray(values[2], dtype=bool),
        "first_fire_step": np.asarray(values[3], dtype=np.int32),
        "guard_before_fire": np.asarray(values[4], dtype=np.float64),
        "guard_at_fire": np.asarray(values[5], dtype=np.float64),
        "event_transition_mismatch_count": int(np.asarray(values[6])),
    }


def _validate_production_result(name, result, expected_process, expected_loss):
    if not np.allclose(
        result["process"], expected_process, rtol=0.0, atol=1.0e-5
    ):
        raise RuntimeError(f"{name} process changed")
    if not np.isclose(
        result["loss"], expected_loss, rtol=LOSS_RTOL, atol=LOSS_ATOL
    ):
        raise RuntimeError(
            f"{name} loss changed: {result['loss']} vs {expected_loss}"
        )
    if result["event_transition_mismatch_count"] != 0:
        raise RuntimeError(f"{name} event_hard differs from fired transition")
    fired = result["fired"]
    steps = result["first_fire_step"]
    if not np.array_equal(fired, steps >= 0):
        raise RuntimeError(f"{name} fired set disagrees with firing steps")


@jax.custom_jvp
def _exact_primal_surrogate(hard_value, surrogate_value):
    """Return the hard primal while propagating only the surrogate tangent."""
    del surrogate_value
    return hard_value


@_exact_primal_surrogate.defjvp
def _exact_primal_surrogate_jvp(primals, tangents):
    hard_value, _ = primals
    _, surrogate_tangent = tangents
    return hard_value, surrogate_tangent


def _make_replay_forward(
    problem,
    target,
    scales,
    log_shift,
    *,
    return_write_masks=False,
):
    shape = tuple(int(value) for value in problem["shape_zyx"])
    if int(prod(shape)) != int(problem["initial_eta"].shape[0]):
        raise ValueError("problem shape does not match initial_eta")
    accepted = int(problem["bank"].accepted_count)
    stencil = build_compact_sphere_stencil(
        problem["config"], problem["bank"], problem["sphere_config"]
    )
    integrate_ac = make_subcycled_ac_integrator(
        problem["config"], problem["sphere_config"]
    )
    temperature_at_step = problem["temperature_for_process"]
    boundary_indices = problem["artificial_boundary_indices"]
    parameters = problem["parameters"]
    initial_eta = jnp.asarray(problem["initial_eta"])
    process = _locked_process(jnp.asarray(log_shift, dtype=jnp.float32))
    sphere_config = problem["sphere_config"]
    model_config = problem["config"]

    def forward(schedule_steps, selected_sites):
        schedule_steps = jnp.asarray(schedule_steps, dtype=jnp.int32)
        selected_sites = jnp.asarray(selected_sites, dtype=bool)
        expected_shape = (stencil.num_padded_sites,)
        if schedule_steps.shape != expected_shape:
            raise ValueError("schedule_steps must match padded bank sites")
        if selected_sites.shape != expected_shape:
            raise ValueError("selected_sites must match padded bank sites")
        initial_temperature = temperature_at_step(0, process)
        hard, soft = initialize_lifecycle(stencil, initial_eta.dtype)
        state = CompactSpherePFState(
            eta=initial_eta,
            temperature_prev=jnp.reshape(initial_temperature, (-1,)),
            hard=hard,
            soft=soft,
        )
        initial_flat = jnp.reshape(initial_temperature, (-1,))
        base_carry = (
            state,
            xz_center_slice(initial_flat, shape),
            initial_flat[boundary_indices],
        )
        if return_write_masks:
            carry = base_carry + (
                jnp.zeros(
                    (stencil.num_padded_sites, stencil.num_offsets),
                    dtype=bool,
                ),
            )
        else:
            carry = base_carry

        def one_step(value, step_id):
            if return_write_masks:
                state_value, maximum_xz, maximum_boundary, write_masks = value
            else:
                state_value, maximum_xz, maximum_boundary = value
            temperature = temperature_at_step(step_id + 1, process)
            eta_ac = integrate_ac(
                state_value.eta,
                state_value.temperature_prev,
                temperature,
                parameters,
            )
            previous_flat = jnp.reshape(state_value.temperature_prev, (-1,))
            current_flat = jnp.reshape(temperature, (-1,))
            q_dense = jnp.sum(eta_ac**2, axis=1)
            q_site = q_dense[stencil.site_linear_indices]
            previous_site = previous_flat[stencil.site_linear_indices]
            current_site = current_flat[stencil.site_linear_indices]
            molten = (
                selected_sites
                & stencil.site_valid
                & (
                    current_site
                    > model_config.nucleation.liquidus_temperature
                )
                & (q_site < sphere_config.q_arm_max)
            )
            armed = state_value.hard.armed | molten
            available = (
                selected_sites
                & stencil.site_valid
                & armed
                & (~state_value.hard.fired)
                & (~state_value.hard.captured)
            )
            step_number = step_id.astype(jnp.int32) + 1
            due = schedule_steps == step_number
            cooling = current_site < previous_site
            event_hard = (
                available
                & due
                & cooling
                & (q_site < sphere_config.q_nucleation_max)
            )
            captured_now = (
                available
                & (~event_hard)
                & (q_site >= sphere_config.q_capture_min)
            )
            hard_next = CompactSphereHardState(
                armed=armed,
                fired=state_value.hard.fired | event_hard,
                captured=state_value.hard.captured | captured_now,
            )
            eta_hard, _, implantation = apply_compact_spheres(
                eta_ac,
                event_hard,
                jnp.zeros(event_hard.shape, dtype=initial_eta.dtype),
                stencil,
                sphere_config,
                fused_scatter=False,
            )
            state_next = CompactSpherePFState(
                eta=eta_hard,
                temperature_prev=current_flat,
                hard=hard_next,
                soft=state_value.soft,
            )
            next_value = (
                state_next,
                jnp.maximum(
                    maximum_xz, xz_center_slice(current_flat, shape)
                ),
                jnp.maximum(
                    maximum_boundary, current_flat[boundary_indices]
                ),
            )
            if return_write_masks:
                event_write_mask = (
                    event_hard[:, None]
                    & implantation.write_hard[
                        stencil.target_cell_indices
                    ]
                    & stencil.target_valid
                )
                next_value = next_value + (
                    write_masks | event_write_mask,
                )
            return next_value

        final = _two_level_remat_scan(
            one_step,
            carry,
            POC_N_STEPS,
            chunk_steps=POC_REMAT_CHUNK_STEPS,
            prevent_cse=True,
            offload_outer_state=False,
        )
        if return_write_masks:
            final_state, maximum_xz, maximum_boundary, write_masks = final
        else:
            final_state, maximum_xz, maximum_boundary = final
        eta_xz = xz_center_slice(final_state.eta, shape)
        result = {
            "process": process,
            "eta_xz": eta_xz,
            "melt_mask_soft_xz": melt_soft_mask(maximum_xz),
            "overflow_loss": overflow_relu_loss(maximum_boundary),
        }
        loss = _make_loss_snapshot(result, target, scales)["L_ref"]
        implanted = jnp.sum(
            final_state.hard.fired[:accepted], dtype=jnp.int32
        )
        if return_write_masks:
            return loss, implanted, write_masks
        return loss, implanted

    return forward, int(stencil.num_padded_sites)


def _seven_step_weights(continuous_steps, schedule_steps, selected_sites):
    offsets = jnp.arange(-3, 4, dtype=jnp.int32)
    candidate_steps = schedule_steps[:, None] + offsets[None, :]
    valid = (
        selected_sites[:, None]
        & (candidate_steps >= 1)
        & (candidate_steps <= POC_N_STEPS)
    )
    centers = candidate_steps.astype(continuous_steps.dtype) - 0.5
    logits = -jnp.abs(continuous_steps[:, None] - centers)
    masked_logits = jnp.where(
        valid,
        logits,
        jnp.asarray(-1.0e30, dtype=logits.dtype),
    )
    weights = jax.nn.softmax(masked_logits, axis=1) * valid.astype(logits.dtype)
    denominator = jnp.sum(weights, axis=1, keepdims=True)
    return jnp.where(denominator > 0.0, weights / denominator, 0.0)


def _make_firing_step_st_forward(
    problem,
    target,
    scales,
    log_shift,
):
    """Return a hard replay with a frozen-mask seven-step timing tangent."""
    shape = tuple(int(value) for value in problem["shape_zyx"])
    if int(prod(shape)) != int(problem["initial_eta"].shape[0]):
        raise ValueError("problem shape does not match initial_eta")
    accepted = int(problem["bank"].accepted_count)
    stencil = build_compact_sphere_stencil(
        problem["config"], problem["bank"], problem["sphere_config"]
    )
    integrate_ac = make_subcycled_ac_integrator(
        problem["config"], problem["sphere_config"]
    )
    temperature_at_step = problem["temperature_for_process"]
    boundary_indices = problem["artificial_boundary_indices"]
    parameters = problem["parameters"]
    initial_eta = jnp.asarray(problem["initial_eta"])
    process = _locked_process(jnp.asarray(log_shift, dtype=jnp.float32))
    sphere_config = problem["sphere_config"]
    model_config = problem["config"]

    def forward(
        schedule_steps,
        selected_sites,
        continuous_steps,
        frozen_write_masks,
    ):
        schedule_steps = jnp.asarray(schedule_steps, dtype=jnp.int32)
        selected_sites = jnp.asarray(selected_sites, dtype=bool)
        continuous_steps = jnp.asarray(
            continuous_steps, dtype=initial_eta.dtype
        )
        frozen_write_masks = jnp.asarray(frozen_write_masks, dtype=bool)
        site_shape = (stencil.num_padded_sites,)
        mask_shape = (stencil.num_padded_sites, stencil.num_offsets)
        if schedule_steps.shape != site_shape:
            raise ValueError("schedule_steps must match padded bank sites")
        if selected_sites.shape != site_shape:
            raise ValueError("selected_sites must match padded bank sites")
        if continuous_steps.shape != site_shape:
            raise ValueError("continuous_steps must match padded bank sites")
        if frozen_write_masks.shape != mask_shape:
            raise ValueError("frozen_write_masks must match the compact stencil")

        timing_weights = _seven_step_weights(
            continuous_steps, schedule_steps, selected_sites
        )
        surrogate_stencil = stencil._replace(
            target_valid=frozen_write_masks
        )
        initial_temperature = temperature_at_step(0, process)
        hard, soft = initialize_lifecycle(stencil, initial_eta.dtype)
        state = CompactSpherePFState(
            eta=initial_eta,
            temperature_prev=jnp.reshape(initial_temperature, (-1,)),
            hard=hard,
            soft=soft,
        )
        initial_flat = jnp.reshape(initial_temperature, (-1,))
        carry = (
            state,
            xz_center_slice(initial_flat, shape),
            initial_flat[boundary_indices],
        )

        def one_step(value, step_id):
            state_value, maximum_xz, maximum_boundary = value
            temperature = temperature_at_step(step_id + 1, process)
            eta_ac = integrate_ac(
                state_value.eta,
                state_value.temperature_prev,
                temperature,
                parameters,
            )
            previous_flat = jnp.reshape(state_value.temperature_prev, (-1,))
            current_flat = jnp.reshape(temperature, (-1,))
            q_dense = jnp.sum(eta_ac**2, axis=1)
            q_site = q_dense[stencil.site_linear_indices]
            previous_site = previous_flat[stencil.site_linear_indices]
            current_site = current_flat[stencil.site_linear_indices]
            molten = (
                selected_sites
                & stencil.site_valid
                & (
                    current_site
                    > model_config.nucleation.liquidus_temperature
                )
                & (q_site < sphere_config.q_arm_max)
            )
            armed = state_value.hard.armed | molten
            available = (
                selected_sites
                & stencil.site_valid
                & armed
                & (~state_value.hard.fired)
                & (~state_value.hard.captured)
            )
            step_number = step_id.astype(jnp.int32) + 1
            due = schedule_steps == step_number
            cooling = current_site < previous_site
            event_hard = (
                available
                & due
                & cooling
                & (q_site < sphere_config.q_nucleation_max)
            )
            captured_now = (
                available
                & (~event_hard)
                & (q_site >= sphere_config.q_capture_min)
            )
            hard_next = CompactSphereHardState(
                armed=armed,
                fired=state_value.hard.fired | event_hard,
                captured=state_value.hard.captured | captured_now,
            )
            eta_hard, _, _ = apply_compact_spheres(
                eta_ac,
                event_hard,
                jnp.zeros(event_hard.shape, dtype=initial_eta.dtype),
                stencil,
                sphere_config,
                fused_scatter=False,
            )

            relative = step_number - schedule_steps + 3
            in_window = selected_sites & (relative >= 0) & (relative < 7)
            gathered = jnp.take_along_axis(
                timing_weights,
                jnp.clip(relative, 0, 6)[:, None],
                axis=1,
            )[:, 0]
            event_surrogate = jnp.where(in_window, gathered, 0.0)
            oriented, event_weight = scatter_compact_spheres(
                event_surrogate,
                surrogate_stencil,
                eta_ac.dtype,
            )
            eta_surrogate = (
                (1.0 - event_weight)[:, None] * eta_ac + oriented
            )
            eta_next = _exact_primal_surrogate(eta_hard, eta_surrogate)
            state_next = CompactSpherePFState(
                eta=eta_next,
                temperature_prev=current_flat,
                hard=hard_next,
                soft=state_value.soft,
            )
            return (
                state_next,
                jnp.maximum(
                    maximum_xz, xz_center_slice(current_flat, shape)
                ),
                jnp.maximum(
                    maximum_boundary, current_flat[boundary_indices]
                ),
            )

        final_state, maximum_xz, maximum_boundary = _two_level_remat_scan(
            one_step,
            carry,
            POC_N_STEPS,
            chunk_steps=POC_REMAT_CHUNK_STEPS,
            prevent_cse=True,
            offload_outer_state=False,
        )
        eta_xz = xz_center_slice(final_state.eta, shape)
        result = {
            "process": process,
            "eta_xz": eta_xz,
            "melt_mask_soft_xz": melt_soft_mask(maximum_xz),
            "overflow_loss": overflow_relu_loss(maximum_boundary),
        }
        loss = _make_loss_snapshot(result, target, scales)["L_ref"]
        implanted = jnp.sum(
            final_state.hard.fired[:accepted], dtype=jnp.int32
        )
        return loss, implanted, timing_weights

    return forward, int(stencil.num_padded_sites), int(stencil.num_offsets)


def _run_replay(compiled, schedule, selected, common_count, name):
    loss_device, implanted_device = compiled(schedule, selected)
    loss_device.block_until_ready()
    loss, implanted = jax.device_get((loss_device, implanted_device))
    loss = float(np.asarray(loss))
    implanted = int(np.asarray(implanted))
    skipped = int(common_count - implanted)
    if not np.isfinite(loss):
        raise FloatingPointError(f"{name} replay loss is non-finite")
    if implanted < 0 or skipped < 0 or implanted + skipped != common_count:
        raise RuntimeError(f"{name} replay event counts are inconsistent")
    print(
        json.dumps(
            {
                "event": "replay_complete",
                "replay": name,
                "loss": loss,
                "implanted_count": implanted,
                "skipped_count": skipped,
            }
        ),
        flush=True,
    )
    return {"loss": loss, "implanted_count": implanted, "skipped_count": skipped}


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    q13_poc = _load_json(arguments.q13_poc_summary)
    delta_q = _validate_q13_poc(q13_poc)
    normalization = _load_json(arguments.normalization)
    problem = build_poc_problem(arguments.tesr)
    target = prepare_target(arguments.target)
    scales = {
        "vgg": float(normalization["vgg"]),
        "mask": float(normalization["mask"]),
    }
    configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")

    accepted = int(problem["bank"].accepted_count)
    zero_q = jnp.zeros((2,), dtype=jnp.float32)
    zero_timing = jnp.zeros((accepted,), dtype=jnp.float32)
    event_forward, _, _ = _make_event_time_forward(problem, target, scales)
    event_compiled = jax.jit(event_forward).lower(zero_q, zero_timing).compile()
    q13 = _event_result(event_compiled(zero_q, zero_timing), accepted)
    hard_4r = _event_result(
        event_compiled(jnp.asarray(delta_q, dtype=jnp.float32), zero_timing),
        accepted,
    )
    expected_q13_process = np.asarray(
        (
            EXPECTED_POINTS["q13"]["P_W"],
            EXPECTED_POINTS["q13"]["v_mm_per_s"],
        ),
        dtype=np.float64,
    )
    _validate_production_result(
        "q13", q13, expected_q13_process, EXPECTED_Q13_LOSS
    )
    _validate_production_result(
        "hard_4r", hard_4r, EXPECTED_4R_PROCESS, EXPECTED_4R_LOSS
    )
    print(
        json.dumps(
            {
                "event": "production_complete",
                "q13_loss": q13["loss"],
                "hard_4r_loss": hard_4r["loss"],
            }
        ),
        flush=True,
    )

    common_ids = np.flatnonzero(q13["fired"] & hard_4r["fired"]).astype(
        np.int32
    )
    common_count = int(common_ids.size)
    if common_count == 0:
        raise RuntimeError("q13 and hard 4r have no common fired events")
    q13_steps = q13["first_fire_step"][common_ids]
    hard_4r_steps = hard_4r["first_fire_step"][common_ids]
    q13_guards = np.stack(
        (
            q13["guard_before_fire"][common_ids],
            q13["guard_at_fire"][common_ids],
        ),
        axis=1,
    )
    dtstar_dq, _ = _fixed_path_sensitivity(
        problem, common_ids, q13_steps, q13_guards
    )
    q13_tstar = _continuous_crossing(
        q13_steps, q13_guards[:, 0], q13_guards[:, 1]
    )
    predicted_tstar = q13_tstar + dtstar_dq @ delta_q
    if not np.all(np.isfinite(predicted_tstar)):
        raise FloatingPointError("predicted firing times are non-finite")
    predicted_steps = np.ceil(predicted_tstar).astype(np.int32)
    if np.any((predicted_steps < 1) | (predicted_steps > POC_N_STEPS)):
        raise RuntimeError("predicted firing steps are outside the simulation")
    predicted_step_mae = float(
        np.mean(np.abs(predicted_steps - hard_4r_steps))
    )

    replay_forward, padded_count = _make_replay_forward(
        problem, target, scales, delta_q
    )
    selected = np.zeros((padded_count,), dtype=bool)
    selected[common_ids] = True
    control_schedule = np.full((padded_count,), -1, dtype=np.int32)
    event_time_schedule = np.full((padded_count,), -1, dtype=np.int32)
    control_schedule[common_ids] = q13_steps
    event_time_schedule[common_ids] = predicted_steps
    compiled_replay = jax.jit(replay_forward).lower(
        jnp.asarray(control_schedule), jnp.asarray(selected)
    ).compile()
    control = _run_replay(
        compiled_replay,
        jnp.asarray(control_schedule),
        jnp.asarray(selected),
        common_count,
        "control",
    )
    event_time = _run_replay(
        compiled_replay,
        jnp.asarray(event_time_schedule),
        jnp.asarray(selected),
        common_count,
        "event_time",
    )

    denominator = q13["loss"] - hard_4r["loss"]
    if not np.isfinite(denominator) or denominator <= 0.0:
        raise RuntimeError("q13 to hard 4r loss improvement is not positive")
    timing_fraction = (control["loss"] - event_time["loss"]) / denominator
    if not np.isfinite(timing_fraction):
        raise FloatingPointError("timing fraction is non-finite")
    passed = bool(
        event_time["loss"] < control["loss"] and timing_fraction >= 0.70
    )
    summary = {
        "points": {
            "q13": {
                "P_W": float(q13["process"][0]),
                "v_mm_per_s": float(q13["process"][1]),
                "hard_loss": q13["loss"],
            },
            "hard_4r": {
                "P_W": float(hard_4r["process"][0]),
                "v_mm_per_s": float(hard_4r["process"][1]),
                "hard_loss": hard_4r["loss"],
            },
        },
        "common_event_count": common_count,
        "control_replay": control,
        "event_time_replay": event_time,
        "predicted_firing_step_mae": predicted_step_mae,
        "timing_fraction": float(timing_fraction),
        "gate": {
            "pass": passed,
            "event_time_loss_below_control": bool(
                event_time["loss"] < control["loss"]
            ),
            "timing_fraction_at_least_0_70": bool(timing_fraction >= 0.70),
        },
    }
    _write_json(reports / "summary.json", summary)
    print(json.dumps({"event": "complete", **summary}), flush=True)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tesr", type=Path, default=Path("data/neper/ex2_full_5um/raster.tesr")
    )
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, required=True)
    parser.add_argument("--q13-poc-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
