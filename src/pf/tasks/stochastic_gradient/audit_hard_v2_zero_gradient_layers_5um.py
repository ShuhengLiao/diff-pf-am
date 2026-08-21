"""Trace the five fixed V2-4H states through the hard-V2 gradient chain."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.threshold import (
    truncated_gaussian_undercooling,
)
from src.pf.gaussian_nucleation.hard_v2.backward_solver import (
    make_hard_v2_backward_forward,
)
from src.pf.gaussian_nucleation.hard_v2.event import exact_crossing_fraction
from src.pf.gaussian_nucleation.hard_v2.solver import make_hard_v2_forward
from src.pf.ss316l_design.roi_vgg_design import (
    configure_vgg_target,
    roi_bounding_box,
    roi_soft_boundary,
)
from src.pf.tasks.stochastic_gradient.hard_v2_real_target_vgg_induction_long import (
    _track_xz,
    make_center_xz_thermal_monitor,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_backward_comparison_5um import (
    MEAN_UNDERCOOLING_K,
    POC_N_STEPS,
    Q_OCC_MAX,
    STD_UNDERCOOLING_K,
    _backward_result_valid,
    _eta_xz,
    _hard_result_valid,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_event_time_poc_5um import (
    REMAT_CHUNK_STEPS,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_real_target_vgg_induction_20step_5um import (
    EXPECTED_BANK_SHA256,
    common_fixed_roi,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
    BOUNDARY_BETA,
    CAPACITY,
    INITIAL_PROCESS,
    TARGET_PROCESS,
    _boundary_image,
    _boundary_mse,
    process_from_q,
)
from src.pf.vgg_design import vgg_bridge


DIAGNOSTIC_UPDATES = (0, 1, 2, 20, 53)
NONZERO_TOLERANCE = 1.0e-12
CLOSURE_RTOL = 1.0e-5
CLOSURE_ATOL = 1.0e-6
TAU_PARITY_RTOL = 2.0e-5
TAU_PARITY_ATOL = 2.0e-5
CSV_NAME = "zero_gradient_layer_audit_5um.csv"

BASE_FIELDS = (
    "update",
    "qP",
    "qv",
    "P",
    "v",
    "L_image",
    "production_grad_qP",
    "production_grad_qv",
    "production_grad_norm",
    "loss_eta_grad_norm",
    "loss_eta_grad_max",
    "loss_eta_grad_finite",
    "resolved_event_count",
    "loss_tau_grad_norm",
    "loss_tau_grad_max",
    "loss_tau_nonzero_count",
    "tau_qP_jvp_norm",
    "tau_qP_jvp_max",
    "tau_qP_nonzero_count",
    "tau_qv_jvp_norm",
    "tau_qv_jvp_max",
    "tau_qv_nonzero_count",
    "reconstructed_grad_qP",
    "reconstructed_grad_qv",
    "reconstructed_grad_norm",
    "direct_grad_qP",
    "direct_grad_qv",
    "direct_grad_norm",
    "total_reconstructed_grad_qP",
    "total_reconstructed_grad_qv",
    "total_reconstructed_grad_norm",
    "closure_residual_norm",
    "classification",
)

CANCELLATION_FIELDS = (
    "qP_positive_sum",
    "qP_negative_sum",
    "qv_positive_sum",
    "qv_negative_sum",
)


def _prepare_output(output_dir):
    output = Path(output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    return output, reports


def _load_states(path):
    source = Path(path).resolve()
    with source.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 101:
        raise RuntimeError(f"expected 101 trajectory rows, found {len(rows)}")
    if [int(row["update"]) for row in rows] != list(range(101)):
        raise RuntimeError("trajectory updates must be exactly 0..100")
    selected = []
    for update in DIAGNOSTIC_UPDATES:
        row = rows[update]
        q = np.asarray((row["qP"], row["qv"]), dtype=np.float64)
        process = np.asarray(process_from_q(q), dtype=np.float64)
        recorded_process = np.asarray(
            (row["power_W"], row["velocity_mm_per_s"]), dtype=np.float64
        )
        if not np.allclose(process, recorded_process, rtol=1.0e-6, atol=1.0e-5):
            raise RuntimeError(f"update {update} q and process disagree")
        gradient = np.asarray(
            (row["gradient_qP"], row["gradient_qv"]), dtype=np.float64
        )
        selected.append(
            {
                "update": update,
                "q": q,
                "process": recorded_process,
                "image_loss": float(row["image_loss"]),
                "gradient": gradient,
            }
        )
    return selected


def _run_compiled(compiled, *arguments):
    started = time.perf_counter()
    result = compiled(*arguments)
    leaves = jax.tree_util.tree_leaves(result)
    if leaves:
        leaves[0].block_until_ready()
    return result, time.perf_counter() - started


def _make_fixed_tau_function(problem, parameters, n_steps):
    accepted = int(problem["bank"].accepted_count)
    dtype = jnp.asarray(problem["initial_eta"]).dtype
    site_cells = jnp.asarray(
        problem["bank"].site_linear_indices[:accepted], dtype=jnp.int32
    )
    uniforms = jnp.asarray(
        problem["bank"].threshold_uniform[:accepted], dtype=dtype
    )
    critical = truncated_gaussian_undercooling(
        uniforms,
        parameters.mean_undercooling_K,
        parameters.std_undercooling_K,
    )
    melting = jnp.asarray(
        problem["config"].material.melting_temperature, dtype=dtype
    )
    temperature = problem["temperature_for_process"]

    def fixed_tau(q, resolution_steps):
        process = process_from_q(q)
        initial_temperature = jnp.asarray(
            jnp.reshape(temperature(0, process), (-1,)), dtype=dtype
        )
        initial_tau = jnp.zeros((accepted,), dtype=dtype)

        def one_step(carry, step_id):
            previous_temperature, event_tau = carry
            following_temperature = jnp.asarray(
                jnp.reshape(temperature(step_id + 1, process), (-1,)),
                dtype=dtype,
            )
            g0 = melting - previous_temperature[site_cells] - critical
            g1 = melting - following_temperature[site_cells] - critical
            selected = resolution_steps == step_id
            safe_g1 = jnp.where(selected, g1, g0 + 1.0)
            fraction = exact_crossing_fraction(g0, safe_g1)
            event_tau = jnp.where(selected, fraction, event_tau)
            return (following_temperature, event_tau), None

        (_, event_tau), _ = jax.lax.scan(
            one_step,
            (initial_temperature, initial_tau),
            jnp.arange(int(n_steps), dtype=jnp.int32),
        )
        return event_tau

    return fixed_tau


def _vector_statistics(values):
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(array)):
        raise FloatingPointError("diagnostic vector is non-finite")
    absolute = np.abs(array)
    return {
        "norm": float(np.linalg.norm(array)),
        "max": float(np.max(absolute)) if absolute.size else 0.0,
        "nonzero_count": int(np.count_nonzero(absolute > NONZERO_TOLERANCE)),
    }


def _topology(result):
    return (
        np.asarray(result["state"].resolved, dtype=bool),
        np.asarray(result["state"].fired, dtype=bool),
        np.asarray(result["blocked"], dtype=bool),
    )


def _validate_result(result, *, hard):
    valid = _hard_result_valid(result) if hard else _backward_result_valid(result)
    if not valid:
        raise RuntimeError("hard-V2 solver result failed software gates")


def _same_primal(reference, candidates):
    reference_topology = _topology(reference)
    reference_eta = np.asarray(reference["eta"])
    for name, candidate in candidates:
        if not all(
            np.array_equal(left, right)
            for left, right in zip(reference_topology, _topology(candidate))
        ):
            raise RuntimeError(f"{name} topology differs from pure hard")
        if not np.allclose(
            reference_eta,
            np.asarray(candidate["eta"]),
            rtol=1.0e-6,
            atol=1.0e-7,
        ):
            raise RuntimeError(f"{name} eta differs from pure hard")


def _classification(row, closure_passed):
    if not closure_passed:
        return "Case 5 - reconstruction mismatch"
    eta_alive = row["loss_eta_grad_norm"] > NONZERO_TOLERANCE
    tau_alive = row["loss_tau_grad_norm"] > NONZERO_TOLERANCE
    tau_q_alive = (
        row["tau_qP_jvp_norm"] > NONZERO_TOLERANCE
        or row["tau_qv_jvp_norm"] > NONZERO_TOLERANCE
    )
    event_alive = row["reconstructed_grad_norm"] > NONZERO_TOLERANCE
    direct_alive = row["direct_grad_norm"] > NONZERO_TOLERANCE
    production_alive = row["production_grad_norm"] > NONZERO_TOLERANCE
    if not eta_alive:
        return "Case 1 - terminal morphology gradient zero"
    if not tau_alive and not direct_alive:
        return "Case 2 - PF sensitivity to event time zero"
    if tau_alive and not tau_q_alive and not direct_alive:
        return "Case 3 - event-time sensitivity to q zero"
    if tau_alive and tau_q_alive and not event_alive and not direct_alive:
        return "Case 4 - event contribution cancellation"
    if not production_alive and event_alive and direct_alive:
        return "Case 6 - direct/event cancellation"
    if production_alive:
        return "gradient alive"
    return "zero gradient - no earlier dead layer"


def _cancellation_sums(cotangent, tau_qP, tau_qv):
    output = {}
    for name, values in (
        ("qP", cotangent * tau_qP),
        ("qv", cotangent * tau_qv),
    ):
        output[f"{name}_positive_sum"] = float(np.sum(values[values > 0.0]))
        output[f"{name}_negative_sum"] = float(np.sum(values[values < 0.0]))
    return output


def _write_csv(path, rows):
    fields = list(BASE_FIELDS)
    if any(row["classification"].startswith("Case 4") for row in rows):
        fields.extend(CANCELLATION_FIELDS)
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run(output_dir, tesr_path, trajectory, n_steps=POC_N_STEPS):
    from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import build_poc_problem

    _, reports = _prepare_output(output_dir)
    states = _load_states(trajectory)
    problem = build_poc_problem(tesr_path)
    shape = tuple(int(value) for value in problem["shape_zyx"])
    spacing_um = tuple(1000.0 * float(value) for value in problem["config"].spacing)
    if spacing_um != (5.0, 5.0, 5.0):
        raise RuntimeError(f"zero-gradient audit requires 5 um, got {spacing_um}")
    if problem["bank_sha256"] != EXPECTED_BANK_SHA256:
        raise RuntimeError("candidate bank changed")
    parameters = problem["parameters"]._replace(
        mean_undercooling_K=MEAN_UNDERCOOLING_K,
        std_undercooling_K=STD_UNDERCOOLING_K,
    )
    accepted = int(problem["bank"].accepted_count)
    zero_offsets = jnp.zeros((accepted,), dtype=jnp.float32)

    hard_forward = make_hard_v2_forward(
        problem, n_steps=n_steps, capacity=CAPACITY, q_occ_max=Q_OCC_MAX
    )
    production_forward = make_hard_v2_backward_forward(
        problem,
        n_steps=n_steps,
        capacity=CAPACITY,
        backward_kind="time_only",
        q_occ_max=Q_OCC_MAX,
        remat_chunk_steps=REMAT_CHUNK_STEPS,
        remat_mode="two_level",
        pf_integrator="custom_vjp",
        fixed_pf_parameters=parameters,
    )
    diagnostic_forward = make_hard_v2_backward_forward(
        problem,
        n_steps=n_steps,
        capacity=CAPACITY,
        backward_kind="time_only",
        q_occ_max=Q_OCC_MAX,
        remat_chunk_steps=REMAT_CHUNK_STEPS,
        remat_mode="two_level",
        pf_integrator="custom_vjp",
        fixed_pf_parameters=parameters,
        timing_diagnostic=True,
    )
    event_forward = make_hard_v2_backward_forward(
        problem,
        n_steps=n_steps,
        capacity=CAPACITY,
        backward_kind="time_only",
        q_occ_max=Q_OCC_MAX,
        remat_chunk_steps=REMAT_CHUNK_STEPS,
        remat_mode="two_level",
        pf_integrator="custom_vjp",
        fixed_pf_parameters=parameters,
        stop_pf_temperature_gradient=True,
    )
    hard_compiled = jax.jit(lambda process: hard_forward(process, parameters)).lower(
        jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)
    ).compile()
    initial_device, _ = _run_compiled(
        hard_compiled, jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)
    )
    target_device, _ = _run_compiled(
        hard_compiled, jnp.asarray(TARGET_PROCESS, dtype=jnp.float32)
    )
    initial, target = jax.device_get((initial_device, target_device))
    _validate_result(initial, hard=True)
    _validate_result(target, hard=True)

    liquidus = float(problem["config"].nucleation.liquidus_temperature)
    initial_melted, initial_solid = _track_xz(initial, shape, liquidus)
    target_melted, target_solid = _track_xz(target, shape, liquidus)
    fixed_roi = common_fixed_roi(
        initial_melted, initial_solid, target_melted, target_solid
    )
    bounding_box = roi_bounding_box(fixed_roi, padding=1)
    initial_boundary = _boundary_image(
        initial["eta"], shape, fixed_roi, bounding_box
    )
    target_boundary = _boundary_image(
        target["eta"], shape, fixed_roi, bounding_box
    )
    configure_vgg_target(target_boundary, device="cpu")
    initial_components = vgg_bridge.components_np(initial_boundary[None, ...])
    boundary0 = _boundary_mse(initial_boundary, target_boundary)
    normalizers = np.asarray(
        (initial_components["style"], initial_components["content"], boundary0),
        dtype=np.float64,
    )
    if not np.all(np.isfinite(normalizers)) or np.any(normalizers <= 0.0):
        raise RuntimeError("image normalizers are invalid")

    fixed_roi_device = jax.lax.stop_gradient(jnp.asarray(fixed_roi, jnp.float32))
    target_boundary_device = jax.lax.stop_gradient(
        jnp.asarray(target_boundary, jnp.float32)
    )
    weights_device = jax.lax.stop_gradient(
        jnp.asarray((0.5 / normalizers[0], 0.5 / normalizers[1]), jnp.float32)
    )
    boundary_scale_device = jax.lax.stop_gradient(
        jnp.asarray(normalizers[2], jnp.float32)
    )

    def terminal_image_loss(eta):
        rendered = roi_soft_boundary(
            _eta_xz(eta, shape),
            fixed_roi_device,
            bounding_box,
            beta=BOUNDARY_BETA,
        )
        weighted_vgg, _ = vgg_bridge.weighted_vgg_loss_with_aux(
            rendered[None, ...], weights_device
        )
        boundary_mse = jnp.mean((rendered - target_boundary_device) ** 2)
        return weighted_vgg + boundary_mse / boundary_scale_device

    thermal_monitor = make_center_xz_thermal_monitor(problem, n_steps)

    def _objective_result(q, forward, offsets=None, include_guard=True):
        process = process_from_q(q)
        result = (
            forward(process, parameters)
            if offsets is None
            else forward(process, parameters, offsets)
        )
        image_loss = terminal_image_loss(result["eta"])
        guard = (
            thermal_monitor(process)[1]
            if include_guard
            else jnp.asarray(0.0, dtype=image_loss.dtype)
        )
        auxiliary = {
            "eta": result["eta"],
            "state": result["state"],
            "blocked": result["blocked"],
            "exact_opportunity_count": result["exact_opportunity_count"],
            "guard_only_opportunity_count": result[
                "guard_only_opportunity_count"
            ],
            "overflow_count": result["overflow_count"],
            "invalid_time_count": result["invalid_time_count"],
            "ordering_error_count": result["ordering_error_count"],
            "maximum_opportunities": result["maximum_opportunities"],
            "finite": result["finite"],
            "image_loss": image_loss,
            "melt_guard": guard,
        }
        return image_loss + guard, auxiliary

    def production_objective(q):
        return _objective_result(q, production_forward)

    def direct_objective(q):
        return _objective_result(q, diagnostic_forward, zero_offsets)

    def event_objective(q):
        return _objective_result(q, event_forward, include_guard=False)

    def timing_objective(q, offsets):
        fixed_q = jax.lax.stop_gradient(q)
        return _objective_result(
            fixed_q, diagnostic_forward, offsets, include_guard=False
        )

    q0 = jnp.zeros((2,), dtype=jnp.float32)
    terminal_compiled = jax.jit(jax.value_and_grad(terminal_image_loss)).lower(
        jnp.asarray(initial["eta"], dtype=jnp.float32)
    ).compile()
    production_compiled = jax.jit(
        jax.value_and_grad(production_objective, has_aux=True)
    ).lower(q0).compile()
    direct_compiled = jax.jit(
        jax.value_and_grad(direct_objective, has_aux=True)
    ).lower(q0).compile()
    event_compiled = jax.jit(
        jax.value_and_grad(event_objective, has_aux=True)
    ).lower(q0).compile()
    timing_compiled = jax.jit(
        jax.value_and_grad(timing_objective, argnums=1, has_aux=True)
    ).lower(q0, zero_offsets).compile()
    fixed_tau = _make_fixed_tau_function(problem, parameters, n_steps)

    def fixed_tau_jvp(q, resolution_steps, tangent):
        return jax.jvp(
            lambda current: fixed_tau(current, resolution_steps),
            (q,),
            (tangent,),
        )

    tau_jvp_compiled = jax.jit(fixed_tau_jvp).lower(
        q0,
        jnp.full((accepted,), -1, dtype=jnp.int32),
        jnp.asarray((1.0, 0.0), dtype=jnp.float32),
    ).compile()
    rows = []
    for state in states:
        update = int(state["update"])
        q_device = jnp.asarray(state["q"], dtype=jnp.float32)
        process_device = jnp.asarray(state["process"], dtype=jnp.float32)
        hard_device, _ = _run_compiled(hard_compiled, process_device)
        hard = jax.device_get(hard_device)
        _validate_result(hard, hard=True)

        terminal_device, _ = _run_compiled(
            terminal_compiled, jnp.asarray(hard["eta"], dtype=jnp.float32)
        )
        terminal_loss_device, eta_gradient_device = terminal_device
        terminal_loss, eta_gradient = jax.device_get(
            (terminal_loss_device, eta_gradient_device)
        )
        eta_stats = _vector_statistics(eta_gradient)

        production_device, _ = _run_compiled(production_compiled, q_device)
        direct_device, _ = _run_compiled(direct_compiled, q_device)
        event_device, _ = _run_compiled(event_compiled, q_device)
        timing_device, _ = _run_compiled(
            timing_compiled, q_device, zero_offsets
        )
        (production_value, production_gradient_device) = production_device
        (direct_value, direct_gradient_device) = direct_device
        (event_value, event_gradient_device) = event_device
        (timing_value, timing_gradient_device) = timing_device
        production_loss_device, production_aux_device = production_value
        direct_loss_device, direct_aux_device = direct_value
        event_loss_device, event_aux_device = event_value
        timing_loss_device, timing_aux_device = timing_value
        (
            production_loss,
            production_aux,
            production_gradient,
            direct_loss,
            direct_aux,
            direct_gradient,
            event_loss,
            event_aux,
            event_gradient,
            timing_loss,
            timing_aux,
            timing_gradient,
        ) = jax.device_get(
            (
                production_loss_device,
                production_aux_device,
                production_gradient_device,
                direct_loss_device,
                direct_aux_device,
                direct_gradient_device,
                event_loss_device,
                event_aux_device,
                event_gradient_device,
                timing_loss_device,
                timing_aux_device,
                timing_gradient_device,
            )
        )
        _validate_result(production_aux, hard=False)
        _validate_result(direct_aux, hard=False)
        _validate_result(event_aux, hard=False)
        _validate_result(timing_aux, hard=False)
        _same_primal(
            hard,
            (
                ("production", production_aux),
                ("direct", direct_aux),
                ("event", event_aux),
                ("timing", timing_aux),
            ),
        )

        if not np.isclose(
            float(terminal_loss), state["image_loss"], rtol=1.0e-5, atol=1.0e-6
        ):
            raise RuntimeError(f"update {update} terminal image loss changed")
        for name, value in (
            ("production", production_aux["image_loss"]),
            ("direct", direct_aux["image_loss"]),
            ("event", event_aux["image_loss"]),
            ("timing", timing_aux["image_loss"]),
        ):
            if not np.isclose(
                float(value), float(terminal_loss), rtol=1.0e-5, atol=1.0e-6
            ):
                raise RuntimeError(f"update {update} {name} primal loss differs")

        production_gradient = np.asarray(production_gradient, dtype=np.float64)
        direct_gradient = np.asarray(direct_gradient, dtype=np.float64)
        event_gradient = np.asarray(event_gradient, dtype=np.float64)
        timing_gradient = np.asarray(timing_gradient, dtype=np.float64)
        if not np.allclose(
            production_gradient,
            state["gradient"],
            rtol=CLOSURE_RTOL,
            atol=CLOSURE_ATOL,
        ):
            raise RuntimeError(f"update {update} production gradient changed")

        resolved = np.asarray(hard["state"].resolved, dtype=bool)
        resolved_ids = np.flatnonzero(resolved).astype(np.int32)
        resolution_steps = np.asarray(
            hard["resolution_step"], dtype=np.int32
        )
        steps = resolution_steps[resolved_ids]
        hard_tau = np.asarray(
            hard["resolution_fraction"], dtype=np.float64
        )[resolved_ids]
        if (
            resolved_ids.size == 0
            or np.any(steps < 0)
            or not np.all(np.isfinite(hard_tau))
        ):
            raise RuntimeError(f"update {update} resolved event trace is invalid")
        tau_qP_result, _ = _run_compiled(
            tau_jvp_compiled,
            q_device,
            jnp.asarray(resolution_steps, dtype=jnp.int32),
            jnp.asarray((1.0, 0.0), dtype=jnp.float32),
        )
        tau_qv_result, _ = _run_compiled(
            tau_jvp_compiled,
            q_device,
            jnp.asarray(resolution_steps, dtype=jnp.int32),
            jnp.asarray((0.0, 1.0), dtype=jnp.float32),
        )
        tau_primal_all_device, tau_qP_all_device = tau_qP_result
        _, tau_qv_all_device = tau_qv_result
        explicit_event_gradient_device = jnp.stack(
            (
                jnp.vdot(timing_gradient_device, tau_qP_all_device),
                jnp.vdot(timing_gradient_device, tau_qv_all_device),
            )
        )
        explicit_event_gradient_device.block_until_ready()
        (
            tau_primal_all,
            tau_qP_all,
            tau_qv_all,
            explicit_event_gradient,
        ) = jax.device_get(
            (
                tau_primal_all_device,
                tau_qP_all_device,
                tau_qv_all_device,
                explicit_event_gradient_device,
            )
        )
        tau_primal, tau_qP, tau_qv = (
            np.asarray(values, dtype=np.float64)[resolved_ids]
            for values in (tau_primal_all, tau_qP_all, tau_qv_all)
        )
        if not np.allclose(
            tau_primal,
            hard_tau,
            rtol=TAU_PARITY_RTOL,
            atol=TAU_PARITY_ATOL,
        ):
            maximum_error = float(np.max(np.abs(tau_primal - hard_tau)))
            raise RuntimeError(
                f"update {update} fixed-path tau differs by {maximum_error}"
            )

        tau_cotangent = timing_gradient[resolved_ids]
        eta_stats = _vector_statistics(eta_gradient)
        tau_stats = _vector_statistics(tau_cotangent)
        tau_qP_stats = _vector_statistics(tau_qP)
        tau_qv_stats = _vector_statistics(tau_qv)
        explicit_event_gradient = np.asarray(
            explicit_event_gradient, dtype=np.float64
        )
        event_contraction_residual = explicit_event_gradient - event_gradient
        print(
            json.dumps(
                {
                    "event": "event_contraction_check",
                    "update": update,
                    "explicit": explicit_event_gradient.tolist(),
                    "reverse": event_gradient.tolist(),
                    "residual_norm": float(
                        np.linalg.norm(event_contraction_residual)
                    ),
                }
            ),
            flush=True,
        )
        total_reconstructed = direct_gradient + event_gradient
        closure_residual = total_reconstructed - production_gradient
        closure_passed = bool(
            np.allclose(
                total_reconstructed,
                production_gradient,
                rtol=CLOSURE_RTOL,
                atol=CLOSURE_ATOL,
            )
        )

        row = {
            "update": update,
            "qP": float(state["q"][0]),
            "qv": float(state["q"][1]),
            "P": float(state["process"][0]),
            "v": float(state["process"][1]),
            "L_image": float(terminal_loss),
            "production_grad_qP": float(production_gradient[0]),
            "production_grad_qv": float(production_gradient[1]),
            "production_grad_norm": float(np.linalg.norm(production_gradient)),
            "loss_eta_grad_norm": eta_stats["norm"],
            "loss_eta_grad_max": eta_stats["max"],
            "loss_eta_grad_finite": True,
            "resolved_event_count": int(resolved_ids.size),
            "loss_tau_grad_norm": tau_stats["norm"],
            "loss_tau_grad_max": tau_stats["max"],
            "loss_tau_nonzero_count": tau_stats["nonzero_count"],
            "tau_qP_jvp_norm": tau_qP_stats["norm"],
            "tau_qP_jvp_max": tau_qP_stats["max"],
            "tau_qP_nonzero_count": tau_qP_stats["nonzero_count"],
            "tau_qv_jvp_norm": tau_qv_stats["norm"],
            "tau_qv_jvp_max": tau_qv_stats["max"],
            "tau_qv_nonzero_count": tau_qv_stats["nonzero_count"],
            "reconstructed_grad_qP": float(event_gradient[0]),
            "reconstructed_grad_qv": float(event_gradient[1]),
            "reconstructed_grad_norm": float(np.linalg.norm(event_gradient)),
            "direct_grad_qP": float(direct_gradient[0]),
            "direct_grad_qv": float(direct_gradient[1]),
            "direct_grad_norm": float(np.linalg.norm(direct_gradient)),
            "total_reconstructed_grad_qP": float(total_reconstructed[0]),
            "total_reconstructed_grad_qv": float(total_reconstructed[1]),
            "total_reconstructed_grad_norm": float(
                np.linalg.norm(total_reconstructed)
            ),
            "closure_residual_norm": float(np.linalg.norm(closure_residual)),
        }
        row["classification"] = _classification(row, closure_passed)
        if row["classification"].startswith("Case 4"):
            row.update(_cancellation_sums(tau_cotangent, tau_qP, tau_qv))
        print(json.dumps({"event": "audit_state", **row}), flush=True)
        rows.append(row)

        if update == 0:
            if not closure_passed:
                raise RuntimeError("update 0 gradient closure failed")
            expected = np.asarray((-12.973691940307617, 41.81319046020508))
            if not np.allclose(
                production_gradient,
                expected,
                rtol=CLOSURE_RTOL,
                atol=CLOSURE_ATOL,
            ):
                raise RuntimeError("update 0 baseline gradient changed")

    if len(rows) != len(DIAGNOSTIC_UPDATES):
        raise RuntimeError("audit did not complete all five fixed states")
    csv_path = reports / CSV_NAME
    _write_csv(csv_path, rows)
    print(
        json.dumps(
            {
                "event": "complete",
                "row_count": len(rows),
                "csv": str(csv_path),
            }
        ),
        flush=True,
    )
    return rows


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tesr", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-steps", type=int, default=POC_N_STEPS)
    return parser.parse_args()


def main():
    arguments = _parse_args()
    run(
        arguments.output_dir,
        arguments.tesr,
        arguments.trajectory,
        n_steps=arguments.n_steps,
    )


if __name__ == "__main__":
    main()
