"""Probe the pure Event-Time gradient at SS316L Recover q13."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.ss316l_design.roi_vgg_design import configure_vgg_target
from src.pf.tasks.audit_ss316l_recover_q13_to_4r_events_5um import (
    EXPECTED_POINTS,
    LOSS_ATOL,
    LOSS_RTOL,
)
from src.pf.tasks.demo_ss316l_event_time_sensitivity_q13_4r_5um import (
    _continuous_crossing,
    _fixed_path_sensitivity_at_q,
)
from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import (
    build_poc_problem,
    prepare_target,
)
from src.pf.tasks.stochastic_gradient.probe_event_time_terminal_loss_5um import (
    EXPECTED_4R_LOSS,
    EXPECTED_Q13_LOSS,
    _load_json,
    _validate_q13_poc,
)
from src.pf.tasks.validate_ss316l_event_time_e2e_backward_q13_5um import (
    _make_event_time_forward,
    _make_production_forward,
)


Q13 = np.asarray(EXPECTED_POINTS["q13"]["q"], dtype=np.float64)
GRADIENT_EPSILON = 1.0e-12


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _normalize(values, name):
    values = np.asarray(values, dtype=np.float64)
    norm = float(np.linalg.norm(values))
    if not np.isfinite(norm) or norm <= GRADIENT_EPSILON:
        raise RuntimeError(f"{name} cannot be normalized")
    return values / norm, norm


def _evaluate_hard(compiled, log_shift, name):
    loss_device, process_device = compiled(
        jnp.asarray(log_shift, dtype=jnp.float32)
    )
    loss_device.block_until_ready()
    loss, process = jax.device_get((loss_device, process_device))
    loss = float(np.asarray(loss))
    process = np.asarray(process, dtype=np.float64)
    if not np.all(np.isfinite((loss, *process))):
        raise FloatingPointError(f"{name} production hard forward is non-finite")
    print(
        json.dumps(
            {
                "event": "hard_forward",
                "point": name,
                "P_W": float(process[0]),
                "v_mm_per_s": float(process[1]),
                "hard_loss": loss,
            }
        ),
        flush=True,
    )
    return loss, process


def _make_pure_event_time_component_evaluator(problem, target, scales):
    accepted = int(problem["bank"].accepted_count)
    zero_q = jnp.zeros((2,), dtype=jnp.float32)
    zero_timing = jnp.zeros((accepted,), dtype=jnp.float32)
    event_forward, _, _ = _make_event_time_forward(problem, target, scales)

    def timing_objective(log_shift, timing_offsets):
        result = event_forward(
            jax.lax.stop_gradient(log_shift), timing_offsets
        )
        auxiliary = (
            result["first_fire_step"],
            result["guard_before_fire"],
            result["guard_at_fire"],
            result["event_transition_mismatch_count"],
        )
        return result["L_ref"], auxiliary

    compiled = jax.jit(
        jax.value_and_grad(
            timing_objective,
            argnums=1,
            has_aux=True,
        )
    ).lower(zero_q, zero_timing).compile()

    def evaluate(log_shift):
        shift = np.asarray(log_shift, dtype=np.float64)
        if shift.shape != (2,) or not np.all(np.isfinite(shift)):
            raise ValueError("log_shift must be a finite vector with shape (2,)")
        (
            (loss_device, auxiliary_device),
            timing_gradient_device,
        ) = compiled(
            jnp.asarray(shift, dtype=jnp.float32),
            zero_timing,
        )
        loss_device, auxiliary_device, timing_gradient_device = jax.device_get(
            (loss_device, auxiliary_device, timing_gradient_device)
        )
        loss = float(np.asarray(loss_device))
        first_fire_step, guard_before_fire, guard_at_fire, mismatch_count = (
            np.asarray(value) for value in auxiliary_device
        )
        timing_gradient = np.asarray(
            timing_gradient_device, dtype=np.float64
        )
        if int(mismatch_count) != 0:
            raise RuntimeError(
                "Event-Time event_hard differs from fired transition"
            )

        fired_ids = np.flatnonzero(first_fire_step >= 0).astype(np.int32)
        if fired_ids.size == 0:
            raise RuntimeError("current hard state has no fired events")
        fired_guards = np.stack(
            (
                guard_before_fire[fired_ids],
                guard_at_fire[fired_ids],
            ),
            axis=1,
        )
        continuous_firing_steps = _continuous_crossing(
            first_fire_step[fired_ids],
            fired_guards[:, 0],
            fired_guards[:, 1],
        )
        dtstar_dq, maximum_endpoint_error = _fixed_path_sensitivity_at_q(
            problem,
            fired_ids,
            first_fire_step[fired_ids],
            fired_guards,
            Q13 + shift,
        )
        fired_timing_gradient = timing_gradient[fired_ids]
        contributions = fired_timing_gradient[:, None] * dtstar_dq
        g_et = fired_timing_gradient @ dtstar_dq
        finite_values = np.concatenate(
            (
                np.asarray((loss, maximum_endpoint_error), dtype=np.float64),
                timing_gradient,
                continuous_firing_steps,
                dtstar_dq.ravel(),
                contributions.ravel(),
                g_et,
            )
        )
        if not np.all(np.isfinite(finite_values)):
            raise FloatingPointError(
                "hard loss or pure Event-Time gradient is non-finite"
            )
        return {
            "loss": loss,
            "fired_ids": fired_ids,
            "firing_steps": first_fire_step[fired_ids].astype(np.int32),
            "continuous_firing_steps": np.asarray(
                continuous_firing_steps, dtype=np.float64
            ),
            "timing_cotangent": fired_timing_gradient,
            "dtstar_dq": np.asarray(dtstar_dq, dtype=np.float64),
            "contributions": contributions,
            "g_et": np.asarray(g_et, dtype=np.float64),
            "maximum_endpoint_error_K": float(maximum_endpoint_error),
        }

    return evaluate


def _make_pure_event_time_gradient_evaluator(problem, target, scales):
    evaluate_components = _make_pure_event_time_component_evaluator(
        problem, target, scales
    )

    def evaluate(log_shift):
        components = evaluate_components(log_shift)
        g_et = components["g_et"]
        if np.linalg.norm(g_et) <= GRADIENT_EPSILON:
            raise FloatingPointError("pure Event-Time gradient is zero")
        return components["loss"], g_et

    return evaluate


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    q13_poc = _load_json(arguments.q13_poc_summary)
    delta_q_4r = _validate_q13_poc(q13_poc)
    q4r_loss = float(q13_poc["candidate_losses"]["local"])
    rho_4 = float(np.linalg.norm(delta_q_4r))
    if not np.isclose(
        rho_4,
        float(q13_poc["radius_4r"]),
        rtol=0.0,
        atol=1.0e-15,
    ):
        raise RuntimeError("q13 POC 4r displacement and radius disagree")
    if not np.isclose(
        q4r_loss,
        EXPECTED_4R_LOSS,
        rtol=LOSS_RTOL,
        atol=LOSS_ATOL,
    ):
        raise RuntimeError("q13 POC 4r hard loss changed")

    normalization = _load_json(arguments.normalization)
    problem = build_poc_problem(arguments.tesr)
    target = prepare_target(arguments.target)
    scales = {
        "vgg": float(normalization["vgg"]),
        "mask": float(normalization["mask"]),
    }
    configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")

    q13_log_shift = jax.lax.stop_gradient(
        jnp.zeros((2,), dtype=jnp.float32)
    )
    evaluate_event_time = _make_pure_event_time_gradient_evaluator(
        problem, target, scales
    )
    q13_loss, g_et = evaluate_event_time(np.zeros((2,), dtype=np.float64))

    if not np.isclose(
        q13_loss, EXPECTED_Q13_LOSS, rtol=LOSS_RTOL, atol=LOSS_ATOL
    ):
        raise RuntimeError(
            f"Event-Time q13 loss changed: {q13_loss} vs {EXPECTED_Q13_LOSS}"
        )
    descent_direction, g_et_norm = _normalize(-g_et, "pure Event-Time gradient")
    q4r_direction, checked_rho_4 = _normalize(delta_q_4r, "q4r displacement")
    if checked_rho_4 != rho_4:
        raise RuntimeError("q4r radius changed during normalization")

    delta_q_down = rho_4 * descent_direction
    delta_q_up = -delta_q_down
    q_down = Q13 + delta_q_down
    q_up = Q13 + delta_q_up
    cosine = float(np.dot(descent_direction, q4r_direction))
    if not np.isfinite(cosine):
        raise FloatingPointError("descent-direction cosine is non-finite")

    production_forward = _make_production_forward(problem, target, scales)

    def hard_objective(log_shift):
        result = production_forward(log_shift)
        return result["L_ref"], result["process"]

    hard_compiled = jax.jit(hard_objective).lower(q13_log_shift).compile()
    loss_down, process_down = _evaluate_hard(
        hard_compiled, delta_q_down, "q_down"
    )
    loss_up, process_up = _evaluate_hard(hard_compiled, delta_q_up, "q_up")

    passed = bool(loss_down < q13_loss and loss_down < loss_up)
    summary = {
        "q13_hard_loss": q13_loss,
        "g_et": {
            "dL_dlogP": float(g_et[0]),
            "dL_dlogv": float(g_et[1]),
            "norm": g_et_norm,
        },
        "q_down": {
            "q": q_down.tolist(),
            "P_W": float(process_down[0]),
            "v_mm_per_s": float(process_down[1]),
            "production_hard_loss": loss_down,
        },
        "q_up": {
            "q": q_up.tolist(),
            "P_W": float(process_up[0]),
            "v_mm_per_s": float(process_up[1]),
            "production_hard_loss": loss_up,
        },
        "q4r": {
            "hard_loss": q4r_loss,
            "rho_4": rho_4,
        },
        "cosine_negative_g_et_vs_q4r_displacement": cosine,
        "pass": passed,
    }
    _write_json(reports / "event_time_gradient_probe.json", summary)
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
