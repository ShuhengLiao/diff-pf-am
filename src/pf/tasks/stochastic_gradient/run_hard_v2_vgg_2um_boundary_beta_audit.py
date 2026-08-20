"""Audit and rescue the native 2 um VGG soft-boundary gradient."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_2um_zero_gradient_audit import (
    terminal_vgg_loss,
)


BETAS = (100.0, 50.0, 25.0, 10.0)
PROBE_FACTORS = (0.5, 1.0, 2.0)
PROBE_EPS_Q = 0.00625
FLOAT32_TINY = float(np.finfo(np.float32).tiny)
INITIAL_PROCESS = (310.0, 700.0)
TARGET_PROCESS = (190.0, 300.0)
POC_N_STEPS = 14167
PHYSICAL_GPU = 0

BETA_FIELDS = (
    "beta",
    "target_vs_target_vgg_loss",
    "initial_vs_target_vgg_loss",
    "terminal_gradient_l2_norm",
    "terminal_gradient_max_abs",
    "terminal_gradient_finite",
    "terminal_gradient_normal_float32",
    "vgg_loss_gate",
    "numeric_candidate",
    "compile_seconds",
    "run_seconds",
)


def terminal_gradient_is_normal(gradient_norm, finite=True):
    return bool(finite and np.isfinite(gradient_norm) and gradient_norm > FLOAT32_TINY)


def beta_numeric_candidate(row):
    return bool(
        row["terminal_gradient_finite"]
        and row["terminal_gradient_normal_float32"]
        and row["vgg_loss_gate"]
    )


def largest_numeric_beta(rows):
    candidates = [float(row["beta"]) for row in rows if beta_numeric_candidate(row)]
    return None if not candidates else max(candidates)


def descent_direction(gradient):
    values = np.asarray(gradient, dtype=np.float64)
    if values.shape != (2,) or not np.all(np.isfinite(values)):
        raise ValueError("gradient must be one finite 2-vector")
    norm = float(np.linalg.norm(values))
    if not terminal_gradient_is_normal(norm):
        raise ValueError("gradient is not in the normal float32 range")
    return -values / norm


def hard_probe_points(gradient):
    direction = descent_direction(gradient)
    return [
        {
            "factor": factor,
            "q": factor * PROBE_EPS_Q * direction,
        }
        for factor in PROBE_FACTORS
    ]


def probe_verdict(rows):
    return (
        "2um-vgg-gradient-rescued"
        if any(row["software_valid"] and row["delta_vgg_loss"] < 0.0 for row in rows)
        else "q-gradient-restored-no-hard-descent"
    )


def _configuration(problem, n_steps):
    return {
        "resolution": "2um",
        "shape_zyx": [int(value) for value in problem["shape_zyx"]],
        "spacing_um": [
            1000.0 * float(value) for value in problem["config"].spacing
        ],
        "n_steps": int(n_steps),
        "initial_process": list(INITIAL_PROCESS),
        "target_process": list(TARGET_PROCESS),
        "capacity": 16,
        "bank_sha256": problem["bank_sha256"],
        "betas": list(BETAS),
    }


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_json_safe(value), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _write_beta_csv(path, rows):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=BETA_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in BETA_FIELDS})
    os.replace(temporary, path)


def _prepare_terminal_output(output_dir):
    output = Path(output_dir).resolve()
    reports = output / "reports"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    (output / "figures").mkdir(parents=True, exist_ok=True)
    (output / "logs").mkdir(parents=True, exist_ok=True)
    (output / ".cache").mkdir(parents=True, exist_ok=True)
    return output


def _paths(output_dir):
    output = Path(output_dir).resolve()
    return {
        "output": output,
        "csv": output / "reports" / "vgg_2um_beta_gradient_audit.csv",
        "json": output / "reports" / "vgg_2um_beta_gradient_audit.json",
        "figure": output / "figures" / "vgg_2um_soft_boundary_beta_comparison.png",
        "cache": output / ".cache" / "vgg_2um_beta_endpoints.npz",
    }


def _save_cache(path, *, configuration, initial_eta, target_eta, fixed_roi, bounding_box):
    path = Path(path)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        configuration_json=np.asarray(json.dumps(configuration, sort_keys=True)),
        initial_eta=np.asarray(initial_eta, dtype=np.float32),
        target_eta=np.asarray(target_eta, dtype=np.float32),
        fixed_roi=np.asarray(fixed_roi, dtype=np.uint8),
        bounding_box=np.asarray(bounding_box, dtype=np.int64),
    )
    os.replace(temporary, path)


def _load_cache(path, expected_configuration):
    with np.load(path, allow_pickle=False) as stored:
        configuration = json.loads(str(stored["configuration_json"]))
        if configuration != expected_configuration:
            raise RuntimeError("endpoint cache configuration mismatch")
        return {
            "initial_eta": np.asarray(stored["initial_eta"], dtype=np.float32),
            "target_eta": np.asarray(stored["target_eta"], dtype=np.float32),
            "fixed_roi": np.asarray(stored["fixed_roi"], dtype=bool),
            "bounding_box": tuple(int(value) for value in stored["bounding_box"]),
        }


def _save_comparison(path, hard_boundary, soft_boundaries, bounding_box, spacing_um):
    from src.pf.tasks.stochastic_gradient.run_hard_v2_pv_cet_map_5um import (
        _configure_style,
    )

    _configure_style()
    arrays = [hard_boundary] + [soft_boundaries[beta] for beta in BETAS]
    titles = ["Hard"] + [rf"$\beta={beta:g}$" for beta in BETAS]
    z0, z1, x0, x1 = bounding_box
    extent = (
        x0 * spacing_um,
        x1 * spacing_um,
        z0 * spacing_um,
        z1 * spacing_um,
    )
    figure, axes = plt.subplots(
        1,
        5,
        figsize=(180.0 / 25.4, 47.0 / 25.4),
        sharex=True,
        sharey=True,
        gridspec_kw={"wspace": 0.08},
    )
    for index, (axis, array, title) in enumerate(zip(axes, arrays, titles)):
        axis.imshow(
            array,
            origin="lower",
            cmap="gray_r",
            vmin=0.0,
            vmax=1.0,
            interpolation="nearest",
            extent=extent,
            aspect="equal",
        )
        axis.set_title(title)
        axis.set_xlabel(r"$x$ ($\mu$m)")
        if index == 0:
            axis.set_ylabel(r"$z$ ($\mu$m)")
        axis.tick_params(top=False, right=False)
    figure.savefig(path, dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def run_terminal(output_dir, n_steps=POC_N_STEPS):
    from src.pf.gaussian_nucleation.hard_v2.solver import make_hard_v2_forward
    from src.pf.ss316l_design.roi_vgg_design import (
        configure_vgg_target,
        roi_bounding_box,
        roi_hard_boundary,
        roi_soft_boundary,
    )
    from src.pf.tasks.stochastic_gradient import (
        hard_v2_real_target_vgg_induction_long as long_run,
    )
    from src.pf.tasks.stochastic_gradient.run_hard_v2_backward_comparison_5um import (
        MEAN_UNDERCOOLING_K,
        Q_OCC_MAX,
        STD_UNDERCOOLING_K,
        _eta_xz,
        _hard_result_valid,
        _run_compiled,
    )
    from src.pf.tasks.stochastic_gradient.run_hard_v2_pv_cet_map_2um import (
        build_2um_problem,
    )
    from src.pf.vgg_design import vgg_bridge

    output = _prepare_terminal_output(output_dir)
    paths = _paths(output)
    started = time.perf_counter()
    problem = build_2um_problem()
    configuration = _configuration(problem, n_steps)
    shape = tuple(configuration["shape_zyx"])
    parameters = problem["parameters"]._replace(
        mean_undercooling_K=MEAN_UNDERCOOLING_K,
        std_undercooling_K=STD_UNDERCOOLING_K,
    )
    hard_forward = make_hard_v2_forward(
        problem, n_steps=n_steps, capacity=16, q_occ_max=Q_OCC_MAX
    )

    def fixed_hard_forward(process):
        return hard_forward(process, parameters)

    compile_started = time.perf_counter()
    hard_compiled = jax.jit(fixed_hard_forward).lower(
        jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)
    ).compile()
    hard_compile_seconds = time.perf_counter() - compile_started
    initial_device, initial_seconds = _run_compiled(
        hard_compiled, jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)
    )
    target_device, target_seconds = _run_compiled(
        hard_compiled, jnp.asarray(TARGET_PROCESS, dtype=jnp.float32)
    )
    initial, target = jax.device_get((initial_device, target_device))
    if not _hard_result_valid(initial) or not _hard_result_valid(target):
        raise RuntimeError("Initial or Target hard forward failed software gates")

    liquidus = float(problem["config"].nucleation.liquidus_temperature)
    initial_melted, initial_solid = long_run._track_xz(initial, shape, liquidus)
    target_melted, target_solid = long_run._track_xz(target, shape, liquidus)
    fixed_roi = long_run.common_fixed_roi(
        initial_melted, initial_solid, target_melted, target_solid
    )
    bounding_box = roi_bounding_box(fixed_roi, padding=1)
    initial_eta = np.asarray(initial["eta"], dtype=np.float32)
    target_eta = np.asarray(target["eta"], dtype=np.float32)
    initial_eta_xz = np.asarray(_eta_xz(initial_eta, shape), dtype=np.float32)
    target_eta_xz = np.asarray(_eta_xz(target_eta, shape), dtype=np.float32)
    hard_boundary = np.asarray(
        roi_hard_boundary(
            np.argmax(initial_eta_xz, axis=-1), fixed_roi, bounding_box
        ),
        dtype=np.float32,
    )

    rows = []
    soft_boundaries = {}
    for beta in BETAS:
        target_boundary = np.asarray(
            roi_soft_boundary(
                jnp.asarray(target_eta_xz),
                jnp.asarray(fixed_roi, dtype=jnp.float32),
                bounding_box,
                beta=beta,
            ),
            dtype=np.float32,
        )
        initial_boundary = np.asarray(
            roi_soft_boundary(
                jnp.asarray(initial_eta_xz),
                jnp.asarray(fixed_roi, dtype=jnp.float32),
                bounding_box,
                beta=beta,
            ),
            dtype=np.float32,
        )
        soft_boundaries[beta] = initial_boundary
        configure_vgg_target(target_boundary, device="cpu")
        target_self = vgg_bridge.components_np(target_boundary[None, ...])
        initial_target = vgg_bridge.components_np(initial_boundary[None, ...])

        def objective(eta):
            return terminal_vgg_loss(
                eta, shape, fixed_roi, bounding_box, beta=beta
            )

        compile_started = time.perf_counter()
        compiled = jax.jit(jax.value_and_grad(objective)).lower(
            jnp.asarray(initial_eta)
        ).compile()
        compile_seconds = time.perf_counter() - compile_started
        value_device, run_seconds = _run_compiled(
            compiled, jnp.asarray(initial_eta)
        )
        loss_device, gradient_device = value_device
        loss, gradient = jax.device_get((loss_device, gradient_device))
        gradient = np.asarray(gradient, dtype=np.float64)
        gradient_finite = bool(np.all(np.isfinite(gradient)))
        gradient_norm = float(np.linalg.norm(gradient.ravel()))
        gradient_max = float(np.max(np.abs(gradient)))
        self_loss = float(target_self["total"])
        initial_loss = float(initial_target["total"])
        if not np.isclose(float(loss), initial_loss, rtol=1.0e-5, atol=1.0e-8):
            raise RuntimeError(f"beta={beta:g} terminal VGG primal mismatch")
        row = {
            "beta": beta,
            "target_vs_target_vgg_loss": self_loss,
            "initial_vs_target_vgg_loss": initial_loss,
            "terminal_gradient_l2_norm": gradient_norm,
            "terminal_gradient_max_abs": gradient_max,
            "terminal_gradient_finite": gradient_finite,
            "terminal_gradient_normal_float32": terminal_gradient_is_normal(
                gradient_norm, gradient_finite
            ),
            "vgg_loss_gate": bool(
                self_loss <= long_run.TARGET_SELF_TOLERANCE
                and initial_loss
                > max(
                    long_run.INITIAL_TARGET_ABSOLUTE_MINIMUM,
                    long_run.INITIAL_TARGET_SELF_FACTOR * self_loss,
                )
            ),
            "compile_seconds": compile_seconds,
            "run_seconds": run_seconds,
        }
        row["numeric_candidate"] = beta_numeric_candidate(row)
        rows.append(row)
        print(json.dumps({"event": "beta", **row}), flush=True)

    _write_beta_csv(paths["csv"], rows)
    _save_comparison(
        paths["figure"],
        hard_boundary,
        soft_boundaries,
        bounding_box,
        configuration["spacing_um"][0],
    )
    _save_cache(
        paths["cache"],
        configuration=configuration,
        initial_eta=initial_eta,
        target_eta=target_eta,
        fixed_roi=fixed_roi,
        bounding_box=bounding_box,
    )
    report = {
        "task": "Stage V2-4C2 2um soft-boundary gradient rescue",
        "phase": "terminal",
        "complete": False,
        "configuration": configuration,
        "float32_tiny": FLOAT32_TINY,
        "beta_rows": rows,
        "largest_numeric_beta": largest_numeric_beta(rows),
        "recommended_beta": None,
        "control_gradient": None,
        "hard_probes": [],
        "verdict": (
            "terminal-beta-audit-complete"
            if largest_numeric_beta(rows) is not None
            else "beta-saturation-not-rescued"
        ),
        "timings": {
            "hard_compile_seconds": hard_compile_seconds,
            "initial_hard_forward_seconds": initial_seconds,
            "target_hard_forward_seconds": target_seconds,
            "total_seconds": time.perf_counter() - started,
        },
        "outputs": {
            "csv": paths["csv"],
            "json": paths["json"],
            "figure": paths["figure"],
        },
    }
    _write_json(paths["json"], report)
    print(json.dumps({"event": "terminal_complete", "verdict": report["verdict"]}), flush=True)
    return report


def run_control(output_dir, selected_beta, n_steps=POC_N_STEPS):
    from src.pf.gaussian_nucleation.hard_v2.backward_solver import (
        make_hard_v2_backward_forward,
    )
    from src.pf.gaussian_nucleation.hard_v2.solver import make_hard_v2_forward
    from src.pf.ss316l_design.roi_vgg_design import (
        configure_vgg_target,
        roi_soft_boundary,
    )
    from src.pf.tasks.stochastic_gradient import (
        hard_v2_real_target_vgg_induction_long as long_run,
    )
    from src.pf.tasks.stochastic_gradient.benchmark_continuous_time_backward_breakdown_5um import (
        _time_call,
    )
    from src.pf.tasks.stochastic_gradient.run_hard_v2_backward_comparison_5um import (
        MEAN_UNDERCOOLING_K,
        Q_OCC_MAX,
        STD_UNDERCOOLING_K,
        _eta_xz,
        _hard_result_valid,
        _run_compiled,
    )
    from src.pf.tasks.stochastic_gradient.run_hard_v2_event_time_poc_5um import (
        REMAT_CHUNK_STEPS,
    )
    from src.pf.tasks.stochastic_gradient.run_hard_v2_pv_cet_map_2um import (
        build_2um_problem,
    )
    from src.pf.vgg_design import vgg_bridge

    beta = float(selected_beta)
    if beta not in BETAS:
        raise ValueError(f"selected beta must be one of {BETAS}")
    paths = _paths(output_dir)
    if not paths["json"].is_file() or not paths["cache"].is_file():
        raise FileNotFoundError("terminal report and endpoint cache are required")
    report = json.loads(paths["json"].read_text(encoding="utf-8"))
    if report.get("phase") != "terminal" or report.get("complete"):
        raise RuntimeError("control phase requires one incomplete terminal report")
    selected_row = next(
        (row for row in report["beta_rows"] if float(row["beta"]) == beta), None
    )
    if selected_row is None or not beta_numeric_candidate(selected_row):
        raise RuntimeError("selected beta did not pass the numerical terminal gates")

    problem = build_2um_problem()
    configuration = _configuration(problem, n_steps)
    cache = _load_cache(paths["cache"], configuration)
    shape = tuple(configuration["shape_zyx"])
    fixed_roi = cache["fixed_roi"]
    bounding_box = cache["bounding_box"]
    initial_eta = cache["initial_eta"]
    target_eta = cache["target_eta"]
    target_boundary = np.asarray(
        roi_soft_boundary(
            jnp.asarray(_eta_xz(target_eta, shape)),
            jnp.asarray(fixed_roi, dtype=jnp.float32),
            bounding_box,
            beta=beta,
        ),
        dtype=np.float32,
    )
    configure_vgg_target(target_boundary, device="cpu")
    parameters = problem["parameters"]._replace(
        mean_undercooling_K=MEAN_UNDERCOOLING_K,
        std_undercooling_K=STD_UNDERCOOLING_K,
    )
    time_forward = make_hard_v2_backward_forward(
        problem,
        n_steps=n_steps,
        capacity=16,
        backward_kind="time_only",
        q_occ_max=Q_OCC_MAX,
        remat_chunk_steps=REMAT_CHUNK_STEPS,
        remat_mode="three_level",
        remat_inner_steps=long_run.THREE_LEVEL_INNER_STEPS,
        remat_chunks_per_block=long_run.THREE_LEVEL_CHUNKS_PER_BLOCK,
        pf_integrator="custom_vjp",
        fixed_pf_parameters=parameters,
    )
    thermal_monitor = long_run.make_center_xz_thermal_monitor(problem, n_steps)
    fixed_roi_device = jax.lax.stop_gradient(
        jnp.asarray(fixed_roi, dtype=jnp.float32)
    )

    def objective(q):
        process = long_run.process_from_q(q)
        result = time_forward(process, parameters)
        maximum_xz, melt_guard = thermal_monitor(process)
        rendered = roi_soft_boundary(
            _eta_xz(result["eta"], shape),
            fixed_roi_device,
            bounding_box,
            beta=beta,
        )
        vgg_loss, _ = vgg_bridge.vgg_loss_with_aux(rendered[None, ...])
        auxiliary = {
            "process": process,
            "vgg_loss": vgg_loss,
            "melt_guard": melt_guard,
            "maximum_temperature_xz": maximum_xz,
            "fired": result["state"].fired,
            "blocked": result["blocked"],
            "maximum_opportunities": result["maximum_opportunities"],
            "finite": result["finite"],
            "overflow_count": result["overflow_count"],
            "invalid_time_count": result["invalid_time_count"],
            "ordering_error_count": result["ordering_error_count"],
        }
        return vgg_loss + melt_guard, auxiliary

    q0 = jnp.zeros((2,), dtype=jnp.float32)
    compile_started = time.perf_counter()
    gradient_compiled = jax.jit(
        jax.value_and_grad(objective, has_aux=True)
    ).lower(q0).compile()
    compile_seconds = time.perf_counter() - compile_started
    gradient_device, runtime, peak_mib = _time_call(
        gradient_compiled, q0, physical_gpu=PHYSICAL_GPU
    )
    ((total, auxiliary), gradient) = jax.device_get(gradient_device)
    gradient = np.asarray(gradient, dtype=np.float64)
    gradient_norm = float(np.linalg.norm(gradient))
    gradient_finite = bool(np.all(np.isfinite(gradient)))
    gradient_normal = terminal_gradient_is_normal(gradient_norm, gradient_finite)
    software_valid = bool(
        long_run._software_valid(auxiliary, gradient)
        and float(auxiliary["melt_guard"]) <= long_run.MELT_GUARD_ZERO_TOLERANCE
    )
    if not np.isclose(
        float(auxiliary["vgg_loss"]),
        float(selected_row["initial_vs_target_vgg_loss"]),
        rtol=1.0e-5,
        atol=1.0e-8,
    ):
        raise RuntimeError("selected-beta q0 primal does not reproduce terminal audit")
    control = {
        "beta": beta,
        "total_loss": float(total),
        "vgg_loss": float(auxiliary["vgg_loss"]),
        "melt_guard": float(auxiliary["melt_guard"]),
        "gradient": gradient,
        "gradient_l2_norm": gradient_norm,
        "gradient_max_abs": float(np.max(np.abs(gradient))),
        "gradient_finite": gradient_finite,
        "gradient_normal_float32": gradient_normal,
        "fired_count": int(np.count_nonzero(auxiliary["fired"])),
        "blocked_count": int(np.count_nonzero(auxiliary["blocked"])),
        "maximum_opportunities": int(auxiliary["maximum_opportunities"]),
        "software_valid": software_valid,
        "compile_seconds": compile_seconds,
        "runtime_seconds": runtime,
        "peak_gpu_memory_mib": peak_mib,
    }
    probes = []
    if software_valid and gradient_normal:
        hard_forward = make_hard_v2_forward(
            problem, n_steps=n_steps, capacity=16, q_occ_max=Q_OCC_MAX
        )

        def fixed_hard_forward(process):
            return hard_forward(process, parameters)

        hard_compiled = jax.jit(fixed_hard_forward).lower(
            jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)
        ).compile()
        q0_loss = float(selected_row["initial_vs_target_vgg_loss"])
        boundary_mask = long_run.center_xz_artificial_boundary_mask(shape)
        liquidus = float(problem["config"].nucleation.liquidus_temperature)
        for point in hard_probe_points(gradient):
            q = np.asarray(point["q"], dtype=np.float64)
            process = np.asarray(long_run.process_from_q(q), dtype=np.float64)
            candidate_device, candidate_seconds = _run_compiled(
                hard_compiled, jnp.asarray(process, dtype=jnp.float32)
            )
            candidate = jax.device_get(candidate_device)
            valid = _hard_result_valid(candidate)
            if not valid:
                raise RuntimeError(f"hard probe factor={point['factor']} failed")
            boundary = np.asarray(
                roi_soft_boundary(
                    jnp.asarray(_eta_xz(candidate["eta"], shape)),
                    jnp.asarray(fixed_roi, dtype=jnp.float32),
                    bounding_box,
                    beta=beta,
                ),
                dtype=np.float32,
            )
            components = vgg_bridge.components_np(boundary[None, ...])
            vgg_loss = float(components["total"])
            maximum_xz = long_run._hard_maximum_xz(candidate, shape)
            guard = float(long_run.melt_guard_from_xz_maximum(maximum_xz, boundary_mask))
            probes.append(
                {
                    "factor": float(point["factor"]),
                    "q": q,
                    "process": process,
                    "vgg_loss": vgg_loss,
                    "delta_vgg_loss": vgg_loss - q0_loss,
                    "fired_count": int(np.count_nonzero(candidate["state"].fired)),
                    "blocked_count": int(np.count_nonzero(candidate["blocked"])),
                    "maximum_opportunities": int(candidate["maximum_crossings"]),
                    "melt_guard": guard,
                    "software_valid": bool(valid and guard <= long_run.MELT_GUARD_ZERO_TOLERANCE),
                    "runtime_seconds": candidate_seconds,
                    "liquidus_K": liquidus,
                }
            )

    if not software_valid or not gradient_normal:
        verdict = "terminal-recovered-q-gradient-zero"
    else:
        verdict = probe_verdict(probes)
    report.update(
        {
            "phase": "control",
            "complete": True,
            "recommended_beta": beta,
            "control_gradient": control,
            "hard_probes": probes,
            "verdict": verdict,
        }
    )
    _write_json(paths["json"], report)
    print(json.dumps({"event": "control_complete", "verdict": verdict}), flush=True)
    return report


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Audit native 2 um VGG soft-boundary beta saturation."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-steps", type=int, default=POC_N_STEPS)
    parser.add_argument("--phase", choices=("terminal", "control"), required=True)
    parser.add_argument("--selected-beta", type=float, choices=BETAS)
    arguments = parser.parse_args()
    if arguments.phase == "terminal" and arguments.selected_beta is not None:
        parser.error("--selected-beta is only valid for --phase control")
    if arguments.phase == "control" and arguments.selected_beta is None:
        parser.error("--selected-beta is required for --phase control")
    return arguments


def main():
    arguments = _parse_args()
    if arguments.phase == "terminal":
        run_terminal(arguments.output_dir, n_steps=arguments.n_steps)
    else:
        run_control(
            arguments.output_dir,
            arguments.selected_beta,
            n_steps=arguments.n_steps,
        )


if __name__ == "__main__":
    main()
