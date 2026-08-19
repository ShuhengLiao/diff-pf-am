"""Gate the existing PF custom VJP inside hard-V2 time-only AD."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.hard_v2.backward_solver import (
    make_hard_v2_backward_forward,
)
from src.pf.gaussian_nucleation.hard_v2.solver import make_hard_v2_forward
from src.pf.tasks.stochastic_gradient.benchmark_continuous_time_backward_breakdown_5um import (
    _time_call,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_backward_comparison_5um import (
    CENTER_PROCESS,
    FULL_FD_EPS_Q,
    GRADIENT_NORM_EPS,
    HARD_CAPACITY,
    MEAN_UNDERCOOLING_K,
    OPPORTUNITY_CAPACITY,
    POC_N_STEPS,
    Q_OCC_MAX,
    SOLID_PHI_MIN,
    STD_UNDERCOOLING_K,
    TARGET_PROCESS,
    _backward_result_valid,
    _eta_xz,
    _hard_result_valid,
    _json_safe,
    _masked_eta_loss,
    _process_from_q,
    _run_compiled,
    _write_json,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_event_time_poc_5um import (
    REMAT_CHUNK_STEPS,
    _check_time_primal,
    _hard_counts,
)


EXPECTED_BANK_SHA256 = (
    "2b172e4578c5ba86a219a4beea36828f78a2f2b1cfa90b29582da5bb0fc3afb0"
)
EXPECTED_LOSS = 0.027611033990979195
EXPECTED_GRADIENT = np.asarray(
    (0.009747296571731567, -0.014585265889763832), dtype=np.float64
)
EXPECTED_FIRED = 1212
EXPECTED_BLOCKED = 47
EXPECTED_BASELINE_SECONDS = 272.17213231511414
MAXIMUM_STEADY_SECONDS = 0.8 * EXPECTED_BASELINE_SECONDS
MINIMUM_COSINE = 0.999
MAXIMUM_RELATIVE_GRADIENT_ERROR = 1.0e-3


def _prepare_output(output_dir):
    output = Path(output_dir).resolve()
    live_log = output / "logs" / "run.log"
    if output.exists():
        existing = [
            path
            for path in output.rglob("*")
            if path.is_file() and path != live_log
        ]
        if existing:
            raise FileExistsError(f"refusing to overwrite nonempty {output}")
    reports = output / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    return output, reports


def _load_reference(path):
    source = Path(path).resolve()
    report = json.loads(source.read_text(encoding="utf-8"))
    if not report.get("complete") or not report.get("software_valid"):
        raise RuntimeError("decomposition reference is incomplete or invalid")
    configuration = report["configuration"]
    expected_configuration = {
        "center_process": list(CENTER_PROCESS),
        "target_process": list(TARGET_PROCESS),
        "n_steps": POC_N_STEPS,
        "mean_undercooling_K": MEAN_UNDERCOOLING_K,
        "std_undercooling_K": STD_UNDERCOOLING_K,
        "q_occ_max": Q_OCC_MAX,
        "full_fd_epsilon_q": FULL_FD_EPS_Q,
    }
    for key, expected in expected_configuration.items():
        if configuration.get(key) != expected:
            raise RuntimeError(
                f"decomposition reference {key} mismatch: "
                f"{configuration.get(key)!r} != {expected!r}"
            )
    old = report["gradients"]["time_only"]
    old_gradient = np.asarray(old["gradient"], dtype=np.float64)
    checks = {
        "loss": np.isclose(old["loss"], EXPECTED_LOSS, rtol=1.0e-8, atol=1.0e-10),
        "gradient": np.allclose(
            old_gradient, EXPECTED_GRADIENT, rtol=1.0e-8, atol=1.0e-10
        ),
        "fired": int(old["fired_count"]) == EXPECTED_FIRED,
        "blocked": int(old["blocked_count"]) == EXPECTED_BLOCKED,
        "runtime": np.isclose(
            old["run_seconds"], EXPECTED_BASELINE_SECONDS, rtol=1.0e-8
        ),
    }
    if not all(checks.values()):
        raise RuntimeError(f"decomposition baseline changed: {checks}")
    return source, report


def _gradient_comparison(reference, candidate):
    old = np.asarray(reference, dtype=np.float64)
    new = np.asarray(candidate, dtype=np.float64)
    old_norm = float(np.linalg.norm(old))
    new_norm = float(np.linalg.norm(new))
    difference_norm = float(np.linalg.norm(new - old))
    denominator = old_norm * new_norm
    cosine = None if denominator <= 0.0 else float(np.dot(old, new) / denominator)
    relative_error = difference_norm / max(old_norm, 1.0e-30)
    finite = bool(np.all(np.isfinite(new)) and np.isfinite(new_norm))
    passed = bool(
        finite
        and new_norm > GRADIENT_NORM_EPS
        and cosine is not None
        and cosine >= MINIMUM_COSINE
        and relative_error <= MAXIMUM_RELATIVE_GRADIENT_ERROR
    )
    return {
        "old": old,
        "new": new,
        "old_norm": old_norm,
        "new_norm": new_norm,
        "absolute_l2_error": difference_norm,
        "relative_l2_error": relative_error,
        "cosine": cosine,
        "finite_nonzero": bool(finite and new_norm > GRADIENT_NORM_EPS),
        "passed": passed,
    }


def _timed_gradient_record(value, elapsed, peak_mib):
    ((loss, auxiliary), gradient) = jax.device_get(value)
    return {
        "loss": float(np.asarray(loss)),
        "gradient": np.asarray(gradient, dtype=np.float64),
        "fired_count": int(np.count_nonzero(auxiliary["fired"])),
        "blocked_count": int(np.count_nonzero(auxiliary["blocked"])),
        "resolved_count": int(np.count_nonzero(auxiliary["resolved"])),
        "elapsed_seconds": float(elapsed),
        "peak_gpu_memory_mib": float(peak_mib),
        "software_valid": _backward_result_valid(auxiliary),
        "auxiliary": auxiliary,
    }


def run(
    output_dir,
    tesr_path,
    decomposition_report,
    *,
    n_steps=POC_N_STEPS,
    physical_gpu=1,
):
    from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import build_poc_problem

    output, reports = _prepare_output(output_dir)
    source_path, reference = _load_reference(decomposition_report)
    started = time.perf_counter()
    problem = build_poc_problem(tesr_path)
    if problem["bank_sha256"] != EXPECTED_BANK_SHA256:
        raise RuntimeError("candidate bank does not match the frozen V2 reference")
    shape = tuple(int(value) for value in problem["shape_zyx"])
    spacing_um = tuple(1000.0 * float(value) for value in problem["config"].spacing)
    if spacing_um != (5.0, 5.0, 5.0):
        raise RuntimeError(f"custom-VJP gate requires 5 um, got {spacing_um}")
    if int(n_steps) != POC_N_STEPS:
        raise RuntimeError(f"custom-VJP gate requires {POC_N_STEPS} steps")
    parameters = problem["parameters"]._replace(
        mean_undercooling_K=MEAN_UNDERCOOLING_K,
        std_undercooling_K=STD_UNDERCOOLING_K,
    )

    hard_forward = make_hard_v2_forward(
        problem,
        n_steps=n_steps,
        capacity=HARD_CAPACITY,
        q_occ_max=Q_OCC_MAX,
    )

    def fixed_hard_forward(process):
        return hard_forward(process, parameters)

    compile_started = time.perf_counter()
    hard_compiled = jax.jit(fixed_hard_forward).lower(
        jnp.asarray(CENTER_PROCESS, dtype=jnp.float32)
    ).compile()
    hard_compile_seconds = time.perf_counter() - compile_started
    target_device, target_seconds = _run_compiled(
        hard_compiled, jnp.asarray(TARGET_PROCESS, dtype=jnp.float32)
    )
    center_device, center_seconds = _run_compiled(
        hard_compiled, jnp.asarray(CENTER_PROCESS, dtype=jnp.float32)
    )
    target = jax.device_get(target_device)
    center = jax.device_get(center_device)
    if not _hard_result_valid(target) or not _hard_result_valid(center):
        raise RuntimeError("target or center hard forward failed software gates")

    target_eta_xz = np.asarray(_eta_xz(target["eta"], shape), dtype=np.float32)
    target_maximum_xz = np.asarray(
        target["maximum_temperature"].reshape(shape)[:, shape[1] // 2, :]
    )
    target_phi_xz = np.sum(target_eta_xz, axis=-1)
    target_mask_xz = (
        target_maximum_xz
        >= float(problem["config"].nucleation.liquidus_temperature)
    ) & (target_phi_xz >= SOLID_PHI_MIN)
    if not np.any(target_mask_xz):
        raise RuntimeError("frozen target track-solid ROI is empty")
    target_eta_device = jax.lax.stop_gradient(jnp.asarray(target_eta_xz))
    target_mask_device = jax.lax.stop_gradient(jnp.asarray(target_mask_xz))

    def loss_for(result):
        return float(
            np.asarray(
                _masked_eta_loss(
                    result["eta"], target_eta_device, target_mask_device, shape
                )
            )
        )

    center_loss = loss_for(center)
    time_forward = make_hard_v2_backward_forward(
        problem,
        n_steps=n_steps,
        capacity=OPPORTUNITY_CAPACITY,
        backward_kind="time_only",
        q_occ_max=Q_OCC_MAX,
        remat_chunk_steps=REMAT_CHUNK_STEPS,
        pf_integrator="custom_vjp",
        fixed_pf_parameters=parameters,
    )

    def objective(q):
        result = time_forward(_process_from_q(q), parameters)
        loss = _masked_eta_loss(
            result["eta"], target_eta_device, target_mask_device, shape
        )
        auxiliary = {
            "eta": result["eta"],
            "resolved": result["state"].resolved,
            "fired": result["state"].fired,
            "blocked": result["blocked"],
            "finite": result["finite"],
            "overflow_count": result["overflow_count"],
            "invalid_time_count": result["invalid_time_count"],
            "ordering_error_count": result["ordering_error_count"],
        }
        return loss, auxiliary

    center_q = jnp.zeros((2,), dtype=jnp.float32)
    compile_started = time.perf_counter()
    gradient_compiled = jax.jit(
        jax.value_and_grad(objective, has_aux=True)
    ).lower(center_q).compile()
    gradient_compile_seconds = time.perf_counter() - compile_started
    first_value, first_seconds, first_peak = _time_call(
        gradient_compiled, center_q, physical_gpu=physical_gpu
    )
    steady_value, steady_seconds, steady_peak = _time_call(
        gradient_compiled, center_q, physical_gpu=physical_gpu
    )
    first = _timed_gradient_record(first_value, first_seconds, first_peak)
    steady = _timed_gradient_record(steady_value, steady_seconds, steady_peak)
    for name, record in (("first", first), ("steady", steady)):
        if not record["software_valid"]:
            raise RuntimeError(f"custom-VJP {name} call failed software gates")
        _check_time_primal(
            record["loss"], record["auxiliary"], center_loss, center
        )

    old_gradient = np.asarray(
        reference["gradients"]["time_only"]["gradient"], dtype=np.float64
    )
    gradient_comparison = _gradient_comparison(
        old_gradient, steady["gradient"]
    )
    loss_matches = bool(
        np.isclose(steady["loss"], EXPECTED_LOSS, rtol=1.0e-6, atol=1.0e-8)
        and np.isclose(first["loss"], EXPECTED_LOSS, rtol=1.0e-6, atol=1.0e-8)
        and np.isclose(center_loss, EXPECTED_LOSS, rtol=1.0e-6, atol=1.0e-8)
    )
    identity_matches = bool(
        first["fired_count"] == steady["fired_count"] == EXPECTED_FIRED
        and first["blocked_count"] == steady["blocked_count"] == EXPECTED_BLOCKED
    )
    runtime_pass = bool(steady_seconds <= MAXIMUM_STEADY_SECONDS)

    gradient = np.asarray(steady["gradient"], dtype=np.float64)
    direction = -gradient / np.linalg.norm(gradient)
    candidate_q = FULL_FD_EPS_Q * direction
    candidate_process = np.asarray(
        _process_from_q(jnp.asarray(candidate_q, dtype=jnp.float32)),
        dtype=np.float64,
    )
    candidate_device, candidate_seconds = _run_compiled(
        hard_compiled, jnp.asarray(candidate_process, dtype=jnp.float32)
    )
    candidate = jax.device_get(candidate_device)
    if not _hard_result_valid(candidate):
        raise RuntimeError("+1.0 eps hard candidate failed software gates")
    candidate_loss = loss_for(candidate)
    candidate_delta = candidate_loss - center_loss
    candidate_pass = bool(candidate_delta < 0.0)

    gates = {
        "loss_matches": loss_matches,
        "fired_blocked_match": identity_matches,
        "gradient_matches": gradient_comparison["passed"],
        "steady_at_least_20pct_faster": runtime_pass,
        "plus_1_eps_hard_candidate_descends": candidate_pass,
    }
    gates["passed"] = bool(all(gates.values()))
    report = {
        "task": "Stage V2-3A-Fast PF custom-VJP center gate",
        "complete": True,
        "software_valid": True,
        "configuration": {
            "grid_shape_zyx": shape,
            "spacing_xyz_um": spacing_um,
            "n_steps": int(n_steps),
            "center_process": CENTER_PROCESS,
            "target_process": TARGET_PROCESS,
            "mean_undercooling_K": MEAN_UNDERCOOLING_K,
            "std_undercooling_K": STD_UNDERCOOLING_K,
            "q_occ_max": Q_OCC_MAX,
            "bank_sha256": problem["bank_sha256"],
            "pf_integrator": "custom_vjp",
            "remat_chunk_steps": REMAT_CHUNK_STEPS,
            "physical_gpu": int(physical_gpu),
        },
        "reference_report": source_path,
        "reference": {
            "loss": EXPECTED_LOSS,
            "gradient": old_gradient,
            "fired_count": EXPECTED_FIRED,
            "blocked_count": EXPECTED_BLOCKED,
            "ordinary_reverse_seconds": EXPECTED_BASELINE_SECONDS,
        },
        "custom": {
            "first": {key: value for key, value in first.items() if key != "auxiliary"},
            "steady": {
                key: value for key, value in steady.items() if key != "auxiliary"
            },
            "gradient_comparison": gradient_comparison,
            "speedup_ratio": EXPECTED_BASELINE_SECONDS / steady_seconds,
            "runtime_reduction_fraction": 1.0
            - steady_seconds / EXPECTED_BASELINE_SECONDS,
            "maximum_allowed_steady_seconds": MAXIMUM_STEADY_SECONDS,
            "peak_gpu_memory_mib": max(first_peak, steady_peak),
        },
        "plus_1_eps_candidate": {
            "q": candidate_q,
            "process": candidate_process,
            "loss": candidate_loss,
            "delta_loss": candidate_delta,
            **_hard_counts(candidate),
            "run_seconds": candidate_seconds,
        },
        "gates": gates,
        "decision": "PASS" if gates["passed"] else "FAIL",
        "timing": {
            "hard_compile_seconds": hard_compile_seconds,
            "gradient_compile_seconds": gradient_compile_seconds,
            "target_forward_seconds": target_seconds,
            "center_forward_seconds": center_seconds,
            "total_seconds": time.perf_counter() - started,
        },
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
        "output_dir": output,
    }
    _write_json(reports / "pf_custom_vjp_gate.json", report)
    print(json.dumps({"final_report": _json_safe(report)}, indent=2), flush=True)
    return report


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Gate PF custom-VJP inside hard-V2 time-only AD."
    )
    parser.add_argument(
        "--tesr",
        type=Path,
        default=Path("data/neper/ex2_full_5um/raster.tesr"),
    )
    parser.add_argument("--decomposition-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-steps", type=int, default=POC_N_STEPS)
    parser.add_argument("--physical-gpu", type=int, default=1)
    return parser.parse_args()


def main():
    arguments = _parse_args()
    report = run(
        arguments.output_dir,
        arguments.tesr,
        arguments.decomposition_report,
        n_steps=arguments.n_steps,
        physical_gpu=arguments.physical_gpu,
    )
    if not report["gates"]["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
