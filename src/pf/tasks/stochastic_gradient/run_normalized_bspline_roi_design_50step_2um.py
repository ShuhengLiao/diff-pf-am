"""Run a 50-update normalized 12-DoF B-spline ROI design at 2 um."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from src.pf.tasks.stochastic_gradient import (
    run_bspline_roi_design_10step_2um as base,
)
from src.pf.tasks.stochastic_gradient.diagnose_bspline_time_control_2um import (
    NUM_COEFFICIENTS,
    NUM_TIME_BINS,
)


N_UPDATES = 50
POWER_SCALE_W = 700.0
INITIAL_POWER_W = 190.0
INITIAL_Q = INITIAL_POWER_W / POWER_SCALE_W
Q_MIN = 0.0
Q_MAX = 1.0
LEARNING_RATE = 0.01
BETA1 = 0.9
BETA2 = 0.999
ADAM_EPSILON = 1.0e-8
MORPHOLOGY_SCHEMA_VERSION = 2
POSITIVE_CONTRAST_TOLERANCE_W = 1.0e-3


def power_from_q(q, basis):
    q_values = np.asarray(q, dtype=np.float64)
    basis_values = np.asarray(basis, dtype=np.float64)
    if q_values.shape != (NUM_COEFFICIENTS,):
        raise ValueError("q must have shape (12,)")
    if basis_values.shape != (NUM_TIME_BINS, NUM_COEFFICIENTS):
        raise ValueError("basis must have shape (134,12)")
    return POWER_SCALE_W * (basis_values @ q_values)


def projection_diagnostics(current, raw_next):
    current_values = np.asarray(current, dtype=np.float64)
    raw_values = np.asarray(raw_next, dtype=np.float64)
    if current_values.shape != (NUM_COEFFICIENTS,) or raw_values.shape != (
        NUM_COEFFICIENTS,
    ):
        raise ValueError("projection diagnostics require 12 q values")
    projected = np.clip(raw_values, Q_MIN, Q_MAX)
    return {
        "pre": current_values,
        "raw_post": raw_values,
        "post": projected,
        "adam_delta_raw": raw_values - current_values,
        "projection_correction": projected - raw_values,
        "delta_actual": projected - current_values,
        "clipped_low": raw_values < Q_MIN,
        "clipped_high": raw_values > Q_MAX,
        "post_at_low": projected == Q_MIN,
        "post_at_high": projected == Q_MAX,
    }


def state_fieldnames():
    fields = [
        "update",
        "roi_mode",
        "total_loss",
        "style_raw",
        "content_raw",
        "weighted_style",
        "weighted_content",
        "fired",
        "blocked",
        "maximum_opportunities",
        "finite",
        "overflow_count",
        "invalid_time_count",
        "ordering_error_count",
        "software_valid",
        "P_min",
        "P_mean",
        "P_max",
        "P_front_mean",
        "P_back_mean",
        "P_front_minus_back",
        "state_runtime_seconds",
        "best_update_so_far",
        "best_loss_so_far",
    ]
    fields.extend(f"q_{index:02d}" for index in range(1, NUM_COEFFICIENTS + 1))
    fields.extend(
        f"c_equivalent_{index:02d}_W"
        for index in range(1, NUM_COEFFICIENTS + 1)
    )
    fields.extend(f"P_bin_{index:03d}_W" for index in range(1, NUM_TIME_BINS + 1))
    return tuple(fields)


def update_fieldnames():
    fields = ["from_update", "to_update", "q_gradient_l2", "q_gradient_max_abs"]
    for prefix in (
        "q_pre",
        "gradient_q",
        "gradient_abs_q",
        "adam_delta_raw_q",
        "q_raw_post",
        "projection_correction_q",
        "delta_actual_q",
        "q_post",
        "c_equivalent_pre_W",
        "delta_c_equivalent_W",
        "c_equivalent_post_W",
        "clipped_low_q",
        "clipped_high_q",
        "post_at_low_q",
        "post_at_high_q",
    ):
        fields.extend(
            f"{prefix}_{index:02d}" for index in range(1, NUM_COEFFICIENTS + 1)
        )
    return tuple(fields)


def _state_record(update, roi_mode, q, power, value, auxiliary, runtime):
    q_values = np.asarray(q, dtype=np.float64)
    power_values = np.asarray(power, dtype=np.float64)
    if q_values.shape != (NUM_COEFFICIENTS,):
        raise RuntimeError("q state must have shape (12,)")
    if power_values.shape != (NUM_TIME_BINS,):
        raise RuntimeError("power state must have shape (134,)")
    controls_W = POWER_SCALE_W * q_values
    style_raw = float(auxiliary["style_raw"])
    content_raw = float(auxiliary["content_raw"])
    total = float(value)
    weighted_style = (
        base.reachability.STYLE_WEIGHT
        * style_raw
        / base.reachability.EXPECTED_S0
    )
    weighted_content = (
        base.reachability.CONTENT_WEIGHT
        * content_raw
        / base.reachability.EXPECTED_C0
    )
    software_valid = bool(
        np.all(np.isfinite(q_values))
        and np.all(np.isfinite(controls_W))
        and np.all(np.isfinite(power_values))
        and np.all(
            np.isfinite(
                (total, style_raw, content_raw, weighted_style, weighted_content)
            )
        )
        and bool(auxiliary["finite"])
        and int(auxiliary["overflow_count"]) == 0
        and int(auxiliary["invalid_time_count"]) == 0
        and int(auxiliary["ordering_error_count"]) == 0
        and np.isclose(
            total,
            weighted_style + weighted_content,
            rtol=2.0e-5,
            atol=2.0e-6,
        )
        and float(np.min(q_values)) >= Q_MIN
        and float(np.max(q_values)) <= Q_MAX
        and float(np.min(power_values)) >= -1.0e-3
        and float(np.max(power_values)) <= POWER_SCALE_W + 1.0e-3
    )
    row = {
        "update": int(update),
        "roi_mode": roi_mode,
        "total_loss": total,
        "style_raw": style_raw,
        "content_raw": content_raw,
        "weighted_style": weighted_style,
        "weighted_content": weighted_content,
        "fired": int(np.count_nonzero(auxiliary["fired"])),
        "blocked": int(np.count_nonzero(auxiliary["blocked"])),
        "maximum_opportunities": int(auxiliary["maximum_opportunities"]),
        "finite": bool(auxiliary["finite"]),
        "overflow_count": int(auxiliary["overflow_count"]),
        "invalid_time_count": int(auxiliary["invalid_time_count"]),
        "ordering_error_count": int(auxiliary["ordering_error_count"]),
        "software_valid": software_valid,
        "P_min": float(np.min(power_values)),
        "P_mean": float(np.mean(power_values)),
        "P_max": float(np.max(power_values)),
        "P_front_mean": float(np.mean(power_values[:67])),
        "P_back_mean": float(np.mean(power_values[67:])),
        "P_front_minus_back": float(
            np.mean(power_values[:67]) - np.mean(power_values[67:])
        ),
        "state_runtime_seconds": float(runtime),
        "best_update_so_far": "",
        "best_loss_so_far": "",
    }
    row.update(
        {
            f"q_{index:02d}": float(item)
            for index, item in enumerate(q_values, start=1)
        }
    )
    row.update(
        {
            f"c_equivalent_{index:02d}_W": float(item)
            for index, item in enumerate(controls_W, start=1)
        }
    )
    row.update(
        {
            f"P_bin_{index:03d}_W": float(item)
            for index, item in enumerate(power_values, start=1)
        }
    )
    return row


def _update_record(update, gradient, projection):
    gradient_values = np.asarray(gradient, dtype=np.float64)
    if gradient_values.shape != (NUM_COEFFICIENTS,) or not np.all(
        np.isfinite(gradient_values)
    ):
        raise RuntimeError("q gradient is invalid")
    row = {
        "from_update": int(update),
        "to_update": int(update + 1),
        "q_gradient_l2": float(np.linalg.norm(gradient_values)),
        "q_gradient_max_abs": float(np.max(np.abs(gradient_values))),
    }
    arrays = {
        "q_pre": projection["pre"],
        "gradient_q": gradient_values,
        "gradient_abs_q": np.abs(gradient_values),
        "adam_delta_raw_q": projection["adam_delta_raw"],
        "q_raw_post": projection["raw_post"],
        "projection_correction_q": projection["projection_correction"],
        "delta_actual_q": projection["delta_actual"],
        "q_post": projection["post"],
        "c_equivalent_pre_W": POWER_SCALE_W * projection["pre"],
        "delta_c_equivalent_W": POWER_SCALE_W * projection["delta_actual"],
        "c_equivalent_post_W": POWER_SCALE_W * projection["post"],
        "clipped_low_q": projection["clipped_low"],
        "clipped_high_q": projection["clipped_high"],
        "post_at_low_q": projection["post_at_low"],
        "post_at_high_q": projection["post_at_high"],
    }
    for prefix, values in arrays.items():
        bool_values = np.asarray(values).dtype == bool
        row.update(
            {
                f"{prefix}_{index:02d}": (
                    bool(item) if bool_values else float(item)
                )
                for index, item in enumerate(values, start=1)
            }
        )
    return row


def _invalid_state_reasons(state, q, gradient=None):
    reasons = []
    q_values = np.asarray(q)
    if not np.isfinite(state["total_loss"]):
        reasons.append("nonfinite_loss")
    if np.any(~np.isfinite(q_values)):
        reasons.append("nonfinite_q")
    if np.any(q_values < Q_MIN) or np.any(q_values > Q_MAX):
        reasons.append("q_out_of_bounds")
    if not state["finite"]:
        reasons.append("forward_finite_false")
    for field in ("overflow_count", "invalid_time_count", "ordering_error_count"):
        if state[field] != 0:
            reasons.append(f"{field}={state[field]}")
    if not all(
        np.isfinite(state[field]) for field in ("P_min", "P_mean", "P_max")
    ):
        reasons.append("nonfinite_power")
    if gradient is not None:
        nonfinite = np.flatnonzero(~np.isfinite(np.asarray(gradient)))
        if nonfinite.size:
            indices = ",".join(str(int(index + 1)) for index in nonfinite)
            reasons.append(f"nonfinite_q_gradient_indices={indices}")
    if not state["software_valid"] and not reasons:
        reasons.append("software_valid_false")
    return reasons


def _record_fail_closed(path, update, state, reasons):
    payload = {
        "fail_closed": True,
        "attempted_update": int(update),
        "reasons": tuple(reasons),
        "state_health": {
            field: state[field]
            for field in (
                "total_loss",
                "finite",
                "overflow_count",
                "invalid_time_count",
                "ordering_error_count",
                "software_valid",
                "P_min",
                "P_mean",
                "P_max",
                "P_front_mean",
                "P_back_mean",
                "P_front_minus_back",
            )
        },
    }
    base._atomic_json(path, payload)
    print(json.dumps({"event": "fail_closed", **base._jsonable(payload)}), flush=True)


def _save_checkpoint(path, q, optimizer_state, update, loss):
    first_state = optimizer_state[0]
    base._atomic_savez(
        path,
        schema_version=np.asarray(2, dtype=np.int32),
        update=np.asarray(update, dtype=np.int32),
        loss=np.asarray(np.nan if loss is None else loss, dtype=np.float64),
        power_scale_W=np.asarray(POWER_SCALE_W, dtype=np.float32),
        q=np.asarray(q, dtype=np.float32),
        c_equivalent_W=np.asarray(q, dtype=np.float32) * POWER_SCALE_W,
        adam_count=np.asarray(first_state.count),
        adam_mu=np.asarray(first_state.mu),
        adam_nu=np.asarray(first_state.nu),
    )


def _print_state_and_update(state, update_row=None):
    q_values = np.asarray([state[f"q_{index:02d}"] for index in range(1, 13)])
    controls_W = np.asarray(
        [state[f"c_equivalent_{index:02d}_W"] for index in range(1, 13)]
    )
    print(f"u{state['update']}", flush=True)
    print(
        f"Loss={state['total_loss']:.10g} Best={state['best_loss_so_far']:.10g} "
        f"at u{state['best_update_so_far']} Style={state['style_raw']:.10g} "
        f"Content={state['content_raw']:.10g} "
        f"weighted=({state['weighted_style']:.10g}, "
        f"{state['weighted_content']:.10g})",
        flush=True,
    )
    print("q=" + np.array2string(q_values, precision=8, max_line_width=240), flush=True)
    print(
        "control_W="
        + np.array2string(controls_W, precision=8, max_line_width=240),
        flush=True,
    )
    if update_row is not None:
        gradients = np.asarray(
            [update_row[f"gradient_q_{index:02d}"] for index in range(1, 13)]
        )
        delta_q = np.asarray(
            [update_row[f"delta_actual_q_{index:02d}"] for index in range(1, 13)]
        )
        delta_W = np.asarray(
            [
                update_row[f"delta_c_equivalent_W_{index:02d}"]
                for index in range(1, 13)
            ]
        )
        q_post = np.asarray(
            [update_row[f"q_post_{index:02d}"] for index in range(1, 13)]
        )
        print(
            "q_grad="
            + np.array2string(gradients, precision=8, max_line_width=240),
            flush=True,
        )
        print(
            "delta_q=" + np.array2string(delta_q, precision=8, max_line_width=240),
            flush=True,
        )
        print(
            "delta_W=" + np.array2string(delta_W, precision=8, max_line_width=240),
            flush=True,
        )
        print(
            "q_post=" + np.array2string(q_post, precision=8, max_line_width=240),
            flush=True,
        )
        hits = []
        for index in range(1, 13):
            low = update_row[f"post_at_low_q_{index:02d}"]
            high = update_row[f"post_at_high_q_{index:02d}"]
            if low or high:
                hits.append(
                    {
                        "q": index,
                        "bound": 0 if low else 1,
                        "raw": update_row[f"q_raw_post_{index:02d}"],
                        "post": update_row[f"q_post_{index:02d}"],
                    }
                )
        print(
            f"q_grad_L2={update_row['q_gradient_l2']:.10g} "
            f"q_grad_max={update_row['q_gradient_max_abs']:.10g} "
            f"boundary_hits={hits}",
            flush=True,
        )
    print(
        "P min/mean/max="
        f"{state['P_min']:.8f}/{state['P_mean']:.8f}/{state['P_max']:.8f} W",
        flush=True,
    )
    print(
        "P front/back="
        f"{state['P_front_mean']:.8f}/{state['P_back_mean']:.8f} W "
        f"front-back={state['P_front_minus_back']:.8f} W",
        flush=True,
    )


def _configuration(arguments, experiment):
    return {
        "source_commit": arguments.source_commit,
        "roi_mode": arguments.roi_mode,
        "candidate": {
            "path": experiment["candidate_path"],
            "sha256": experiment["candidate_sha256"],
            "seed": 2,
        },
        "target": {
            "path": experiment["target"]["path"],
            "sha256": experiment["target"]["sha256"],
            "source_commit": experiment["target"]["source_commit"],
            "seed": 1,
            "schedule": "bins 1-67: 600 W; bins 68-134: 100 W",
            "switch_tau": 0.5,
        },
        "baseline": {
            "path": experiment["baseline"]["path"],
            "sha256": experiment["baseline"]["sha256"],
        },
        "normalizers": {
            "path": experiment["normalizers"]["path"],
            "sha256": experiment["normalizers"]["sha256"],
            "S0": experiment["normalizers"]["S0"],
            "C0": experiment["normalizers"]["C0"],
            "source_target": "retained seed-1 500-to-100 W target",
        },
        "loss": {
            "formula": "0.5*Style/S0 + 1.5*Content/C0",
            "preprocessing": "native",
            "vertical_flip": True,
            "vgg_device": "cpu",
            "boundary_beta": base.reachability.BOUNDARY_BETA,
            "fixed_bbox": base.reachability.FIXED_OBSERVATION_BBOX,
        },
        "target_melt_mask": {
            "definition": "Target center-XZ maximum_temperature >= 1723 K",
            "cell_shape": experiment["target_cells"].shape,
            "melted_cell_count": int(np.count_nonzero(experiment["target_cells"])),
            "bbox_cell_count": int(experiment["target_cells"].size),
            "coverage_fraction": float(np.mean(experiment["target_cells"])),
            "edge_shape": experiment["edge_support"].shape,
            "fixed": True,
        },
        "controller": {
            "kind": "normalized 12-DoF cubic B-spline",
            "q_shape": [NUM_COEFFICIENTS],
            "q_bounds": [Q_MIN, Q_MAX],
            "initial_q": [INITIAL_Q] * NUM_COEFFICIENTS,
            "power_scale_W": POWER_SCALE_W,
            "initial_control_values_W": [INITIAL_POWER_W] * NUM_COEFFICIENTS,
            "active_bins": NUM_TIME_BINS,
            "basis_tau": "linspace(0,1,134)",
            "knots": experiment["knots_host"],
            "greville": experiment["greville_host"],
            "mapping": "P=700*(B@q); no nonlinear map or gain",
        },
        "optimizer": {
            "name": "optax.adam",
            "learning_rate_q": LEARNING_RATE,
            "beta1": BETA1,
            "beta2": BETA2,
            "epsilon": ADAM_EPSILON,
            "projection": "clip post-Adam q to [0,1] without resetting moments",
            "updates": N_UPDATES,
        },
        "physics": {
            "n_steps": base.reachability.N_STEPS,
            "fixed_velocity_mm_per_s": base.reachability.FIXED_VELOCITY_MM_PER_S,
            "capacity": base.reachability.CAPACITY,
            "q_occ_max": base.reachability.Q_OCC_MAX,
            "backward_kind": "time_only",
            "exact_event_time_ad": True,
            "local_fire_st": False,
            "precision": "global_fp32",
            "remat_mode": base.REMAT_MODE,
            "remat_chunk_steps": base.REMAT_CHUNK_STEPS,
            "remat_inner_steps": base.REMAT_INNER_STEPS,
            "remat_chunks_per_block": base.REMAT_CHUNKS_PER_BLOCK,
        },
        "startup_only": bool(arguments.startup_only),
        "source_metadata": experiment["source_metadata"],
    }


def _build_experiment(arguments, compile_gradient, *, visual_loss=None, retain_eta=False):
    initial_q = np.full(NUM_COEFFICIENTS, INITIAL_Q, dtype=np.float32)
    experiment = base._build_experiment(
        arguments,
        compile_gradient,
        initial_controller=initial_q,
        power_scale=POWER_SCALE_W,
        visual_loss=visual_loss,
        retain_eta=retain_eta,
    )
    power = power_from_q(initial_q, experiment["basis_host"])
    if not np.allclose(power, INITIAL_POWER_W, rtol=1.0e-6, atol=1.0e-4):
        raise RuntimeError("normalized q0 does not reconstruct constant 190 W")
    return experiment


def _startup_gate(value, auxiliary, experiment, roi_mode):
    gate = base._u0_check(value, auxiliary, experiment, roi_mode)
    q = np.asarray(experiment["initial_coefficients"], dtype=np.float64)
    controls_W = POWER_SCALE_W * q
    power = power_from_q(q, experiment["basis_host"])
    normalized_checks = {
        "q0_exact": bool(
            np.allclose(q, INITIAL_Q, rtol=0.0, atol=2.0e-8)
        ),
        "control_values_190_W": bool(
            np.allclose(controls_W, INITIAL_POWER_W, rtol=1.0e-6, atol=1.0e-4)
        ),
        "power_190_W": bool(
            np.allclose(power, INITIAL_POWER_W, rtol=1.0e-6, atol=1.0e-4)
        ),
        "power_shape": power.shape == (NUM_TIME_BINS,),
    }
    gate["normalized_q_checks"] = normalized_checks
    gate["passed"] = bool(gate["passed"] and all(normalized_checks.values()))
    gate["q"] = q
    gate["control_values_W"] = controls_W
    gate["power_min_mean_max_W"] = (
        float(np.min(power)),
        float(np.mean(power)),
        float(np.max(power)),
    )
    return gate


def _run_startup(paths, arguments, experiment, configuration):
    import jax

    result_device, runtime = base._run_compiled(
        experiment["forward_compiled"], experiment["initial_coefficients"]
    )
    value, auxiliary = jax.device_get(result_device)
    gate = _startup_gate(value, auxiliary, experiment, arguments.roi_mode)
    report = {
        "complete": True,
        "passed": gate["passed"],
        "roi_mode": arguments.roi_mode,
        "u0": gate,
        "style_raw": float(auxiliary["style_raw"]),
        "content_raw": float(auxiliary["content_raw"]),
        "runtime_seconds": runtime,
        "configuration": configuration,
        "timing": experiment["timing"],
    }
    base._atomic_json(paths["reports"] / "startup.json", report)
    print(json.dumps({"event": "startup", **base._jsonable(report)}), flush=True)
    if not gate["passed"]:
        raise RuntimeError(f"{arguments.roi_mode} normalized-q u0 gate failed")
    return report


def save_morphology_archive(path, experiment, panels, q_states, *, final_update=N_UPDATES,
                            candidate_powers=None, temperature_sources=None):
    labels = tuple(panel[0] for panel in panels)
    roles = tuple(panel[1] for panel in panels)
    if roles != ("initial", "best", "final", "target"):
        raise ValueError("morphology archive requires Initial/Best/Final/Target")
    q_values = np.asarray(q_states, dtype=np.float32)
    if q_values.shape != (3, NUM_COEFFICIENTS):
        raise ValueError("morphology archive requires three candidate q states")
    if candidate_powers is None:
        candidate_powers = np.asarray([power_from_q(q, experiment["basis_host"]) for q in q_values], dtype=np.float32)
    candidate_powers = np.asarray(candidate_powers)
    if candidate_powers.shape != (3, NUM_TIME_BINS) or candidate_powers.dtype != np.float32:
        raise ValueError("candidate powers must retain three FP32 134-bin schedules")
    provenance = {} if temperature_sources is None else {
        "temperature_sources": np.asarray(temperature_sources),
        "eta_source": np.asarray("actual optimization forward auxiliary output"),
    }
    target_power = np.asarray(experiment["target"]["P_active"], dtype=np.float32)
    base._atomic_savez(
        path,
        **provenance,
        schema_version=np.asarray(MORPHOLOGY_SCHEMA_VERSION, dtype=np.int32),
        labels=np.asarray(labels),
        state_roles=np.asarray(roles),
        eta=np.stack([np.asarray(panel[2]["eta"]) for panel in panels]),
        maximum_temperature=np.stack(
            [np.asarray(panel[2]["maximum_temperature"]) for panel in panels]
        ),
        shape_zyx=np.asarray(experiment["shape"], dtype=np.int32),
        spacing_mm=np.asarray(experiment["problem"]["config"].spacing, dtype=np.float64),
        xz_index=np.asarray(experiment["problem"]["xz_index"], dtype=np.int32),
        liquidus_temperature=np.asarray(
            experiment["problem"]["config"].nucleation.liquidus_temperature,
            dtype=np.float64,
        ),
        colors=np.asarray(experiment["target"]["colors"]),
        state_seeds=np.asarray((2, 2, 2, 1), dtype=np.int32),
        candidate_updates=np.asarray(
            (0, experiment["best_update"], int(final_update)), dtype=np.int32
        ),
        candidate_q=q_values,
        candidate_control_values_W=q_values * POWER_SCALE_W,
        power_schedules_W=np.stack((*candidate_powers, target_power)).astype(
            np.float32
        ),
        power_scale_W=np.asarray(POWER_SCALE_W, dtype=np.float32),
        basis_tau=np.asarray(experiment["basis_tau_host"], dtype=np.float64),
        basis=np.asarray(experiment["basis_host"], dtype=np.float64),
        knots=np.asarray(experiment["knots_host"], dtype=np.float64),
        greville=np.asarray(experiment["greville_host"], dtype=np.float64),
        fixed_velocity_mm_per_s=np.asarray(
            base.reachability.FIXED_VELOCITY_MM_PER_S, dtype=np.float32
        ),
        input_roles=np.asarray(("candidate", "target", "baseline", "normalizers")),
        input_sha256=np.asarray(
            (
                experiment["candidate_sha256"],
                experiment["target"]["sha256"],
                experiment["baseline"]["sha256"],
                experiment["normalizers"]["sha256"],
            )
        ),
    )
    load_morphology_archive(path)


def load_morphology_archive(path):
    required = (
        "schema_version",
        "labels",
        "state_roles",
        "eta",
        "maximum_temperature",
        "shape_zyx",
        "spacing_mm",
        "xz_index",
        "liquidus_temperature",
        "colors",
        "state_seeds",
        "candidate_updates",
        "candidate_q",
        "candidate_control_values_W",
        "power_schedules_W",
        "power_scale_W",
        "basis_tau",
        "basis",
        "knots",
        "greville",
        "fixed_velocity_mm_per_s",
        "input_roles",
        "input_sha256",
    )
    with np.load(Path(path), allow_pickle=False) as archive:
        missing = [name for name in required if name not in archive.files]
        if missing:
            raise RuntimeError(f"morphology archive missing {missing}")
        values = {name: np.asarray(archive[name]) for name in required}
    shape = tuple(int(value) for value in values["shape_zyx"])
    checks = {
        "schema": int(values["schema_version"]) == MORPHOLOGY_SCHEMA_VERSION,
        "roles": tuple(str(value) for value in values["state_roles"])
        == ("initial", "best", "final", "target"),
        "eta": values["eta"].shape[:2] == (4, int(np.prod(shape))),
        "maximum_temperature": values["maximum_temperature"].shape
        == (4, int(np.prod(shape))),
        "q": values["candidate_q"].shape == (3, NUM_COEFFICIENTS),
        "controls": values["candidate_control_values_W"].shape
        == (3, NUM_COEFFICIENTS),
        "power": values["power_schedules_W"].shape == (4, NUM_TIME_BINS),
        "basis": values["basis"].shape == (NUM_TIME_BINS, NUM_COEFFICIENTS),
        "basis_tau": values["basis_tau"].shape == (NUM_TIME_BINS,),
        "knots": values["knots"].shape == (16,),
        "greville": values["greville"].shape == (NUM_COEFFICIENTS,),
        "power_scale": float(values["power_scale_W"]) == POWER_SCALE_W,
    }
    if not all(checks.values()):
        raise RuntimeError(f"invalid normalized-q morphology archive: {checks}")
    np.testing.assert_allclose(
        values["candidate_control_values_W"],
        POWER_SCALE_W * values["candidate_q"],
        rtol=1.0e-6,
        atol=1.0e-4,
    )
    values["shape_zyx"] = shape
    values["spacing_mm"] = tuple(float(value) for value in values["spacing_mm"])
    values["xz_index"] = int(values["xz_index"])
    values["liquidus_temperature"] = float(values["liquidus_temperature"])
    return values


def _hard_forward_roles(experiment, q_history, best_update):
    requested_updates = (0, int(best_update), N_UPDATES)
    unique_updates = tuple(dict.fromkeys(requested_updates))
    unique_q = tuple(q_history[update] for update in unique_updates)
    unique_states, unique_runtimes = base._hard_forward_states(experiment, unique_q)
    by_update = dict(zip(unique_updates, unique_states, strict=True))
    runtime_by_update = dict(zip(unique_updates, unique_runtimes, strict=True))
    return (
        tuple(by_update[update] for update in requested_updates),
        runtime_by_update,
    )


def _summary_diagnostics(states, updates):
    losses = np.asarray([float(row["total_loss"]) for row in states])
    contrasts = np.asarray([float(row["P_front_minus_back"]) for row in states])
    gradients = np.asarray(
        [
            [row[f"gradient_q_{index:02d}"] for index in range(1, 13)]
            for row in updates
        ],
        dtype=np.float64,
    )
    delta_W = np.asarray(
        [
            [row[f"delta_c_equivalent_W_{index:02d}"] for index in range(1, 13)]
            for row in updates
        ],
        dtype=np.float64,
    )
    positive = np.flatnonzero(contrasts > POSITIVE_CONTRAST_TOLERANCE_W)
    sign_changes = np.flatnonzero(
        ((contrasts[1:] > 0.0) & (contrasts[:-1] <= 0.0))
        | ((contrasts[1:] < 0.0) & (contrasts[:-1] >= 0.0))
    ) + 1
    sign_flips = np.sum(gradients[1:] * gradients[:-1] < 0.0, axis=0).astype(int)
    differences = np.diff(losses)
    boundary_hits = []
    for row in updates:
        for index in range(1, 13):
            low = bool(row[f"post_at_low_q_{index:02d}"])
            high = bool(row[f"post_at_high_q_{index:02d}"])
            if not (low or high):
                continue
            boundary_hits.append(
                {
                    "from_update": int(row["from_update"]),
                    "to_update": int(row["to_update"]),
                    "coefficient": index,
                    "bound": 0 if low else 1,
                    "gradient_q": row[f"gradient_q_{index:02d}"],
                    "q_pre": row[f"q_pre_{index:02d}"],
                    "q_raw_post": row[f"q_raw_post_{index:02d}"],
                    "q_post": row[f"q_post_{index:02d}"],
                    "control_pre_W": row[f"c_equivalent_pre_W_{index:02d}"],
                    "control_post_W": row[f"c_equivalent_post_W_{index:02d}"],
                }
            )
    return {
        "net_best_decrease": float(losses[0] - np.min(losses)),
        "relative_best_decrease": float((losses[0] - np.min(losses)) / losses[0]),
        "nonincreasing_step_fraction": float(np.mean(differences <= 0.0)),
        "maximum_single_step_increase": float(max(0.0, np.max(differences))),
        "late_degradation": float(losses[-1] - np.min(losses)),
        "earliest_positive_contrast_update": (
            None if not len(positive) else int(positive[0])
        ),
        "contrast_sign_change_updates": sign_changes.astype(int).tolist(),
        "positive_contrast_tolerance_W": POSITIVE_CONTRAST_TOLERANCE_W,
        "gradient_sign_flip_count_by_q": sign_flips.tolist(),
        "physical_step_l2_W": np.linalg.norm(delta_W, axis=1).tolist(),
        "physical_step_max_abs_W": np.max(np.abs(delta_W), axis=1).tolist(),
        "physical_step_mean_abs_W": np.mean(np.abs(delta_W), axis=1).tolist(),
        "maximum_physical_step_abs_W": float(np.max(np.abs(delta_W))),
        "boundary_hits": boundary_hits,
        "any_boundary_hit": bool(boundary_hits),
    }


def _run_optimization(paths, arguments, experiment, configuration):
    import jax
    import jax.numpy as jnp
    import optax

    optimizer = optax.adam(
        LEARNING_RATE, b1=BETA1, b2=BETA2, eps=ADAM_EPSILON
    )
    q = experiment["initial_coefficients"]
    optimizer_state = optimizer.init(q)
    state_rows = []
    update_rows = []
    q_history = []
    best_loss = np.inf
    best_update = None
    best_q = None
    states_path = paths["reports"] / "states.csv"
    updates_path = paths["reports"] / "updates.csv"
    summary_path = paths["reports"] / "summary.json"
    failure_path = paths["reports"] / "failure.json"
    latest_path = paths["checkpoints"] / "latest.npz"
    best_path = paths["checkpoints"] / "best.npz"
    run_started = time.perf_counter()

    for update in range(N_UPDATES):
        result_device, runtime = base._run_compiled(
            experiment["gradient_compiled"], q
        )
        value_aux, gradient_device = result_device
        value_device, auxiliary_device = value_aux
        value = float(jax.device_get(value_device))
        auxiliary = jax.device_get(auxiliary_device)
        gradient_host = np.asarray(jax.device_get(gradient_device), dtype=np.float64)
        q_host = np.asarray(jax.device_get(q), dtype=np.float64)
        power_host = power_from_q(q_host, experiment["basis_host"])
        state_row = _state_record(
            update,
            arguments.roi_mode,
            q_host,
            power_host,
            value,
            auxiliary,
            runtime,
        )
        if update == 0:
            gate = _startup_gate(value, auxiliary, experiment, arguments.roi_mode)
            if not gate["passed"]:
                raise RuntimeError(
                    f"{arguments.roi_mode} normalized-q full-run u0 gate failed"
                )
        invalid_reasons = _invalid_state_reasons(state_row, q_host, gradient_host)
        if invalid_reasons:
            _record_fail_closed(failure_path, update, state_row, invalid_reasons)
            raise RuntimeError(
                f"invalid optimization state u{update}: "
                + "; ".join(invalid_reasons)
            )
        if value < best_loss:
            best_loss = value
            best_update = update
            best_q = q_host.copy()
            _save_checkpoint(best_path, q, optimizer_state, update, value)
        state_row["best_update_so_far"] = best_update
        state_row["best_loss_so_far"] = best_loss
        q_history.append(q_host.copy())

        adam_updates, optimizer_state = optimizer.update(
            gradient_device, optimizer_state, q
        )
        raw_next = optax.apply_updates(q, adam_updates)
        raw_next_host = np.asarray(jax.device_get(raw_next), dtype=np.float64)
        projection = projection_diagnostics(q_host, raw_next_host)
        q = jnp.clip(raw_next, Q_MIN, Q_MAX)
        update_row = _update_record(update, gradient_host, projection)
        state_rows.append(state_row)
        update_rows.append(update_row)
        base._atomic_csv(states_path, state_rows, state_fieldnames())
        base._atomic_csv(updates_path, update_rows, update_fieldnames())
        _save_checkpoint(latest_path, q, optimizer_state, update + 1, None)
        base._atomic_json(
            summary_path,
            {
                "complete": False,
                "roi_mode": arguments.roi_mode,
                "evaluated_states": len(state_rows),
                "completed_updates": len(update_rows),
                "best_update": best_update,
                "best_loss": best_loss,
                "last_state": state_row,
                "configuration": configuration,
            },
        )
        _print_state_and_update(state_row, update_row)

    final_device, final_runtime = base._run_compiled(
        experiment["forward_compiled"], q
    )
    final_value_device, final_auxiliary_device = final_device
    final_value = float(jax.device_get(final_value_device))
    final_auxiliary = jax.device_get(final_auxiliary_device)
    final_q = np.asarray(jax.device_get(q), dtype=np.float64)
    final_power = power_from_q(final_q, experiment["basis_host"])
    final_row = _state_record(
        N_UPDATES,
        arguments.roi_mode,
        final_q,
        final_power,
        final_value,
        final_auxiliary,
        final_runtime,
    )
    invalid_reasons = _invalid_state_reasons(final_row, final_q)
    if invalid_reasons:
        _record_fail_closed(failure_path, N_UPDATES, final_row, invalid_reasons)
        raise RuntimeError(
            f"invalid terminal state u{N_UPDATES}: " + "; ".join(invalid_reasons)
        )
    if final_value < best_loss:
        best_loss = final_value
        best_update = N_UPDATES
        best_q = final_q.copy()
        _save_checkpoint(
            best_path, q, optimizer_state, N_UPDATES, final_value
        )
    final_row["best_update_so_far"] = best_update
    final_row["best_loss_so_far"] = best_loss
    state_rows.append(final_row)
    q_history.append(final_q.copy())
    base._atomic_csv(states_path, state_rows, state_fieldnames())
    base._atomic_csv(updates_path, update_rows, update_fieldnames())
    _save_checkpoint(latest_path, q, optimizer_state, N_UPDATES, final_value)
    _print_state_and_update(final_row)
    if len(state_rows) != N_UPDATES + 1 or len(update_rows) != N_UPDATES:
        raise RuntimeError("formal run must contain 51 states and 50 transitions")
    if best_q is None or best_update is None:
        raise RuntimeError("no valid best state")

    experiment["best_update"] = int(best_update)
    hard_states, hard_runtimes = _hard_forward_roles(
        experiment, q_history, best_update
    )
    target_state = {
        "eta": experiment["target"]["eta"],
        "maximum_temperature": experiment["target"]["maximum_temperature"],
    }
    morphology_path = paths["numpy"] / "morphology_forward_states.npz"
    panels = (
        ("Initial u0", "initial", hard_states[0]),
        (f"Best u{best_update}", "best", hard_states[1]),
        (f"Final u{N_UPDATES}", "final", hard_states[2]),
        ("Target", "target", target_state),
    )
    save_morphology_archive(
        morphology_path,
        experiment,
        panels,
        (q_history[0], q_history[best_update], q_history[-1]),
    )
    endpoint_audit = base._cross_roi_endpoint_audit(
        experiment,
        {
            "initial": hard_states[0],
            "best": hard_states[1],
            "final": hard_states[2],
        },
    )
    diagnostics = _summary_diagnostics(state_rows, update_rows)
    summary = {
        "complete": True,
        "software_valid": bool(all(row["software_valid"] for row in state_rows)),
        "roi_mode": arguments.roi_mode,
        "configuration": configuration,
        "u0": state_rows[0],
        "best": state_rows[best_update],
        f"u{N_UPDATES}": state_rows[-1],
        "best_update": int(best_update),
        "best_loss": float(best_loss),
        "history_state_count": len(state_rows),
        "history_transition_count": len(update_rows),
        "diagnostics": diagnostics,
        "cross_roi_endpoint_audit": endpoint_audit,
        "timing": {
            **experiment["timing"],
            "hard_forward_seconds_by_update": hard_runtimes,
            "total_seconds": time.perf_counter() - run_started,
        },
        "outputs": {
            "states": states_path,
            "updates": updates_path,
            "latest_checkpoint": latest_path,
            "best_checkpoint": best_path,
            "morphology_forward_states": morphology_path,
        },
    }
    base._atomic_json(summary_path, summary)
    print(json.dumps({"event": "complete", **base._jsonable(summary)}), flush=True)
    return summary


def run(arguments):
    from src.pf.tasks.stochastic_gradient.run_hard_v2_mlp_time_control_50step_2um import (
        configure_global_fp32,
    )

    configure_global_fp32()
    import jax

    _, paths = base._prepare_output(arguments.output_dir)
    experiment = _build_experiment(
        arguments, compile_gradient=not arguments.startup_only
    )
    configuration = _configuration(arguments, experiment)
    configuration["device"] = str(jax.devices()[0])
    configuration["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    configuration["allocator_environment"] = {
        name: os.environ.get(name)
        for name in (
            "XLA_PYTHON_CLIENT_PREALLOCATE",
            "XLA_PYTHON_CLIENT_MEM_FRACTION",
            "TF_GPU_ALLOCATOR",
        )
    }
    base._atomic_json(paths["reports"] / "run_config.json", configuration)
    print(
        json.dumps(
            {
                "event": "configuration",
                "roi_mode": arguments.roi_mode,
                "device": configuration["device"],
                "CUDA_VISIBLE_DEVICES": configuration["CUDA_VISIBLE_DEVICES"],
                "mapping": "P=700*(B@q)",
                "learning_rate_q": LEARNING_RATE,
                "remat": {
                    "mode": base.REMAT_MODE,
                    "inner_steps": base.REMAT_INNER_STEPS,
                    "chunks_per_block": base.REMAT_CHUNKS_PER_BLOCK,
                },
            }
        ),
        flush=True,
    )
    if arguments.startup_only:
        return _run_startup(paths, arguments, experiment, configuration)
    return _run_optimization(paths, arguments, experiment, configuration)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roi-mode", choices=base.ROI_MODES, required=True)
    parser.add_argument("--initial-tesr", required=True, type=Path)
    parser.add_argument("--target-archive", required=True, type=Path)
    parser.add_argument("--baseline-archive", required=True, type=Path)
    parser.add_argument("--normalizer-archive", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--startup-only", action="store_true")
    return parser.parse_args()


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
