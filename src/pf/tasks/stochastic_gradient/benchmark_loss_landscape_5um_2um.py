"""Compare 5 um and 2 um Thin-to-Thick loss landscapes and VAG runtime."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.ss316l_design.grid_config import TRACK_LENGTH_MM
from src.pf.ss316l_design.parameters import DT_S, NEPER_SEED
from src.pf.ss316l_design.roi_vgg_design import (
    GAUSSIAN_BANK_SEED,
    configure_vgg_target,
    log_parameters_from_process,
    make_process_forward,
    target_from_forward_result,
)
from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import (
    DOMAIN_UM,
    POC_N_STEPS,
    build_poc_problem,
    prepare_target,
)
from src.pf.tasks.screen_ss316l_design_x_domain import build_x_problem
from src.pf.tasks.stochastic_gradient.continuous_time_hard_forward_5um import (
    make_continuous_hard_forward,
    make_crossing_preflight,
)
from src.pf.tasks.stochastic_gradient.run_continuous_time_custom_vjp_adam_smoke_5um import (
    _block_tree,
    _capacity,
    _gpu_info,
    _load_json,
    _write_json,
)


THIN_POWER_W = 250.0
THIN_VELOCITY_MM_PER_S = 300.0
THICK_POWER_W = 460.0
THICK_VELOCITY_MM_PER_S = 1100.0
N_ALPHA = 21
TARGET_ZERO_ATOL = 1.0e-6
ORIENTATION_SEED = 0
CSV_FIELDS = (
    "resolution_um",
    "alpha",
    "P",
    "V",
    "vgg_loss",
    "melt_loss",
    "total_loss",
)


def _write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _path_points():
    alphas = np.linspace(0.0, 1.0, N_ALPHA, dtype=np.float64)
    powers = (1.0 - alphas) * THIN_POWER_W + alphas * THICK_POWER_W
    velocities = (
        (1.0 - alphas) * THIN_VELOCITY_MM_PER_S
        + alphas * THICK_VELOCITY_MM_PER_S
    )
    if powers[0] != THIN_POWER_W or velocities[0] != THIN_VELOCITY_MM_PER_S:
        raise RuntimeError("alpha=0 does not reproduce the Thin endpoint")
    if powers[-1] != THICK_POWER_W or velocities[-1] != THICK_VELOCITY_MM_PER_S:
        raise RuntimeError("alpha=1 does not reproduce the Thick endpoint")
    return [
        {
            "alpha": float(alpha),
            "P": float(power),
            "V": float(velocity),
            "laser_on_time_s": float(TRACK_LENGTH_MM / velocity),
            "q": np.asarray(
                log_parameters_from_process(power, velocity), dtype=np.float32
            ),
        }
        for alpha, power, velocity in zip(alphas, powers, velocities)
    ]


def _namedtuple_dict(value):
    return {
        name: item
        for name, item in value._asdict().items()
        if isinstance(item, (bool, int, float, str)) or item is None
    }


def _case_contract(problem, resolution_um):
    shape = tuple(int(value) for value in problem["shape_zyx"])
    spacing = tuple(1000.0 * float(value) for value in problem["config"].spacing)
    domain = (
        shape[2] * spacing[0],
        shape[1] * spacing[1],
        shape[0] * spacing[2],
    )
    return {
        "resolution_um": float(resolution_um),
        "grid_shape_zyx": list(shape),
        "spacing_xyz_um": list(spacing),
        "domain_xyz_um": list(domain),
        "dt_s": float(problem["config"].dt),
        "n_steps": POC_N_STEPS,
        "total_simulation_time_s": float(POC_N_STEPS * DT_S),
        "track_length_mm": float(TRACK_LENGTH_MM),
        "thermal_kernel": problem["thermal_kernel"],
        "thermal_integral_steps": int(problem["thermal_integral_steps"]),
        "neper_seed": NEPER_SEED,
        "gaussian_bank_seed": GAUSSIAN_BANK_SEED,
        "orientation_seed": ORIENTATION_SEED,
        "material": _namedtuple_dict(problem["config"].material),
        "nucleation": _namedtuple_dict(problem["config"].nucleation),
        "sphere_config": _namedtuple_dict(problem["sphere_config"]),
        "pf_parameters": _namedtuple_dict(problem["parameters"]),
        "accepted_gaussian_sites": int(problem["bank"].accepted_count),
        "bank_sha256": problem["bank_sha256"],
    }


def _validate_shared_physics(problem_5um, problem_2um, contracts):
    contract_5um = contracts["5um"]
    contract_2um = contracts["2um"]
    expected_shapes = {"5um": [20, 40, 104], "2um": [50, 100, 260]}
    for name, expected in expected_shapes.items():
        if contracts[name]["grid_shape_zyx"] != expected:
            raise RuntimeError(
                f"{name} shape is {contracts[name]['grid_shape_zyx']}, expected {expected}"
            )
        if not np.allclose(
            contracts[name]["domain_xyz_um"], DOMAIN_UM, rtol=0.0, atol=1.0e-12
        ):
            raise RuntimeError(f"{name} physical domain changed")
        if contracts[name]["dt_s"] != DT_S:
            raise RuntimeError(f"{name} dt changed")
        if contracts[name]["n_steps"] != POC_N_STEPS:
            raise RuntimeError(f"{name} step count changed")
    equal_values = (
        problem_5um["config"].material == problem_2um["config"].material,
        problem_5um["config"].nucleation == problem_2um["config"].nucleation,
        problem_5um["config"].num_orientations
        == problem_2um["config"].num_orientations,
        problem_5um["config"].anisotropy_epsilon
        == problem_2um["config"].anisotropy_epsilon,
        problem_5um["sphere_config"] == problem_2um["sphere_config"],
        problem_5um["parameters"] == problem_2um["parameters"],
        problem_5um["thermal_kernel"] == problem_2um["thermal_kernel"],
        problem_5um["thermal_integral_steps"]
        == problem_2um["thermal_integral_steps"],
        problem_5um["bank"].accepted_count
        == problem_2um["bank"].accepted_count,
    )
    if not all(equal_values):
        raise RuntimeError("5 um and 2 um physical-model contracts differ")
    thresholds_equal = np.array_equal(
        np.asarray(problem_5um["bank"].threshold_uniform),
        np.asarray(problem_2um["bank"].threshold_uniform),
    )
    priorities_equal = np.array_equal(
        np.asarray(problem_5um["bank"].priority),
        np.asarray(problem_2um["bank"].priority),
    )
    if not thresholds_equal or not priorities_equal:
        raise RuntimeError("5 um and 2 um do not share the Gaussian CRN stream")
    if contract_5um["total_simulation_time_s"] != contract_2um[
        "total_simulation_time_s"
    ]:
        raise RuntimeError("5 um and 2 um simulation horizons differ")
    return {
        "only_grid_differs": True,
        "gaussian_thresholds_equal": thresholds_equal,
        "gaussian_priorities_equal": priorities_equal,
    }


def _validate_5um_target_report(report):
    expected = (
        int(report["n_steps"]) == POC_N_STEPS,
        float(report["target_power_W"]) == THIN_POWER_W,
        float(report["target_velocity_mm_per_s"])
        == THIN_VELOCITY_MM_PER_S,
        float(report["scale_audit"]["dt_s"]) == DT_S,
        bool(report["same_grid_recover_target"]),
        bool(report["self_check"]["passed"]),
    )
    if not all(expected):
        raise RuntimeError("the frozen 5 um target contract is not the Thin endpoint")


def _wrap_target(frozen):
    return {
        "frozen": frozen,
        "roi_mask_xz": np.asarray(frozen["roi_mask_xz"], dtype=bool),
        "roi_bounding_box": tuple(
            int(value) for value in frozen["roi_bounding_box"]
        ),
    }


def _generate_2um_target(problem, q_target):
    forward = make_process_forward(
        problem,
        use_remat=False,
        n_steps=POC_N_STEPS,
    )
    compiled = jax.jit(forward).lower(q_target).compile()
    result = compiled(q_target)
    _block_tree(result)
    frozen = target_from_forward_result(problem, result)
    target = _wrap_target(frozen)
    return target, {
        "target_power_W": THIN_POWER_W,
        "target_velocity_mm_per_s": THIN_VELOCITY_MM_PER_S,
        "n_steps": POC_N_STEPS,
        "dt_s": DT_S,
        "grid_shape_zyx": list(problem["shape_zyx"]),
        "roi_bounding_box": list(target["roi_bounding_box"]),
        "boundary_shape": list(frozen["boundary_soft_roi"].shape),
        "melt_shape": list(frozen["melt_mask_soft_xz"].shape),
    }


def _parse_forward(resolution_um, point, value, scales):
    loss_device, aux_device = value
    loss, aux = jax.device_get((loss_device, aux_device))
    (
        process,
        fired,
        written,
        capacity_overflow,
        max_crossings,
        invalid_times,
        ordering_errors,
        components,
    ) = aux
    process = np.asarray(process, dtype=np.float64)
    fired = np.asarray(fired, dtype=bool)
    written = np.asarray(written, dtype=bool)
    components = jax.tree.map(lambda leaf: float(np.asarray(leaf)), components)
    row = {
        "resolution_um": float(resolution_um),
        "alpha": point["alpha"],
        "P": float(process[0]),
        "V": float(process[1]),
        "vgg_loss": components["vgg_loss"] * scales["vgg"],
        "melt_loss": components["melt_loss"] * scales["mask"],
        "total_loss": float(np.asarray(loss)),
    }
    valid = bool(
        np.all(np.isfinite(tuple(row.values())))
        and np.allclose(
            process,
            (point["P"], point["V"]),
            rtol=1.0e-6,
            atol=1.0e-6,
        )
        and int(np.asarray(capacity_overflow)) == 0
        and int(np.asarray(invalid_times)) == 0
        and int(np.asarray(ordering_errors)) == 0
        and np.array_equal(fired, written)
    )
    if not valid:
        raise RuntimeError(
            f"invalid {resolution_um:g} um forward at alpha={point['alpha']:.2f}"
        )
    diagnostics = {
        "fired": int(np.count_nonzero(fired)),
        "written": int(np.count_nonzero(written)),
        "max_crossings": int(np.asarray(max_crossings)),
        "overflow_loss": components["overflow_loss"],
    }
    return row, diagnostics


def _preflight_capacity(problem, points):
    sample = jnp.asarray(points[0]["q"], dtype=jnp.float32)
    compiled = jax.jit(make_crossing_preflight(problem)).lower(sample).compile()
    observed = []
    for point in points:
        value = compiled(jnp.asarray(point["q"], dtype=jnp.float32))
        value.block_until_ready()
        observed.append(int(np.asarray(value)))
    return _capacity(max(observed)), observed


def _endpoint_gate(resolution_um, row):
    passed = bool(
        np.isclose(row["vgg_loss"], 0.0, rtol=0.0, atol=TARGET_ZERO_ATOL)
        and np.isclose(
            row["melt_loss"], 0.0, rtol=0.0, atol=TARGET_ZERO_ATOL
        )
    )
    if not passed:
        raise RuntimeError(
            f"{resolution_um:g} um Thin endpoint is not self-consistent: "
            f"VGG={row['vgg_loss']}, melt={row['melt_loss']}"
        )
    return {
        "passed": True,
        "atol": TARGET_ZERO_ATOL,
        "vgg_loss": row["vgg_loss"],
        "melt_loss": row["melt_loss"],
    }


def _time_value_and_grad(forward, point):
    q = jnp.asarray(point["q"], dtype=jnp.float32)
    value_and_grad = jax.jit(jax.value_and_grad(forward, has_aux=True))
    first_started = time.perf_counter()
    first = value_and_grad(q)
    _block_tree(first)
    first_seconds = time.perf_counter() - first_started
    second_started = time.perf_counter()
    second = value_and_grad(q)
    _block_tree(second)
    steady_seconds = time.perf_counter() - second_started
    ((loss, aux), gradient) = jax.device_get(second)
    gradient = np.asarray(gradient, dtype=np.float64)
    process = np.asarray(aux[0], dtype=np.float64)
    if not np.isfinite(float(np.asarray(loss))) or not np.all(
        np.isfinite(gradient)
    ):
        raise RuntimeError("midpoint value_and_grad is non-finite")
    if not np.allclose(
        process, (point["P"], point["V"]), rtol=1.0e-6, atol=1.0e-6
    ):
        raise RuntimeError("midpoint value_and_grad used the wrong P/V")
    return {
        "alpha": point["alpha"],
        "P": float(process[0]),
        "V": float(process[1]),
        "first_value_and_grad_s": first_seconds,
        "steady_value_and_grad_s": steady_seconds,
        "steady_loss": float(np.asarray(loss)),
        "gradient": gradient.tolist(),
        "gradient_norm": float(np.linalg.norm(gradient)),
        "gradient_finite": True,
    }


def _plot(rows, output, loss_name, ylabel):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6.4, 4.2))
    for resolution, color in ((5.0, "#3366A3"), (2.0, "#D9792B")):
        selected = [
            row for row in rows if float(row["resolution_um"]) == resolution
        ]
        axis.plot(
            [row["alpha"] for row in selected],
            [row[loss_name] for row in selected],
            marker="o",
            markersize=3.5,
            linewidth=1.5,
            color=color,
            label=f"{resolution:g} µm",
        )
    axis.set_xlabel("Alpha")
    axis.set_ylabel(ylabel)
    axis.set_xlim(0.0, 1.0)
    axis.grid(False)
    axis.tick_params(direction="in", top=False, right=False)
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("#222222")
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output, dpi=180, facecolor="white")
    plt.close(figure)


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    figures = output / "figures"
    logs = output / "logs"
    for directory in (reports, figures):
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"output directory is not empty: {directory}")
        directory.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    csv_path = reports / "loss_landscape_5um_2um.csv"
    summary_path = reports / "benchmark_summary.json"
    vgg_figure = figures / "vgg_loss_landscape.png"
    melt_figure = figures / "melt_loss_landscape.png"

    points = _path_points()
    midpoint = points[N_ALPHA // 2]
    if midpoint["alpha"] != 0.5 or midpoint["P"] != 355.0 or midpoint["V"] != 700.0:
        raise RuntimeError("the midpoint benchmark is not 355 W / 700 mm/s")
    normalization = _load_json(arguments.normalization)
    scales = {
        "vgg": float(normalization["vgg"]),
        "mask": float(normalization["mask"]),
    }
    target_report_5um = _load_json(arguments.target_report_5um)
    _validate_5um_target_report(target_report_5um)

    problem_5um = build_poc_problem(arguments.tesr_5um)
    problem_2um = build_x_problem(520)
    contracts = {
        "5um": _case_contract(problem_5um, 5.0),
        "2um": _case_contract(problem_2um, 2.0),
    }
    shared_physics = _validate_shared_physics(
        problem_5um, problem_2um, contracts
    )
    print(json.dumps({"event": "grid_contracts", **contracts}), flush=True)
    gpu = _gpu_info(arguments.physical_gpu)
    summary = {
        "scope": "thin_thick_loss_landscape_5um_2um",
        "status": "running",
        "stage": "build_targets",
        "run_exit_code": None,
        "path": [
            {
                "alpha": point["alpha"],
                "P": point["P"],
                "V": point["V"],
                "laser_on_time_s": point["laser_on_time_s"],
            }
            for point in points
        ],
        "contracts": contracts,
        "shared_physics": shared_physics,
        "normalization": scales,
        "gpu": gpu,
        "target_5um": {
            "path": str(Path(arguments.target_5um).resolve()),
            "report": str(Path(arguments.target_report_5um).resolve()),
            "n_steps": int(target_report_5um["n_steps"]),
            "target_power_W": float(target_report_5um["target_power_W"]),
            "target_velocity_mm_per_s": float(
                target_report_5um["target_velocity_mm_per_s"]
            ),
        },
    }
    _write_json(summary_path, summary)

    target_5um = prepare_target(arguments.target_5um)
    print(json.dumps({"event": "stage", "stage": "generate_2um_target"}), flush=True)
    summary["stage"] = "generate_2um_target"
    _write_json(summary_path, summary)
    target_2um, target_2um_metadata = _generate_2um_target(
        problem_2um,
        jnp.asarray(points[0]["q"], dtype=jnp.float32),
    )
    summary["target_2um"] = target_2um_metadata
    _write_json(summary_path, summary)

    rows = []
    diagnostics = {"5um": [], "2um": []}
    timing = {}
    endpoint_gates = {}
    for name, resolution, problem, target in (
        ("5um", 5.0, problem_5um, target_5um),
        ("2um", 2.0, problem_2um, target_2um),
    ):
        summary["stage"] = f"{name}_crossing_preflight"
        _write_json(summary_path, summary)
        print(json.dumps({"event": "stage", "stage": summary["stage"]}), flush=True)
        configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")
        capacity, observed = _preflight_capacity(problem, points)
        summary.setdefault("preflight", {})[name] = {
            "capacity": capacity,
            "observed_max_crossings_by_alpha": observed,
        }
        forward = make_continuous_hard_forward(
            problem,
            target,
            scales,
            capacity,
            return_loss_components=True,
        )
        q0 = jnp.asarray(points[0]["q"], dtype=jnp.float32)
        summary["stage"] = f"{name}_compile_forward"
        _write_json(summary_path, summary)
        print(json.dumps({"event": "stage", "stage": summary["stage"]}), flush=True)
        compiled_forward = jax.jit(forward).lower(q0).compile()

        summary["stage"] = f"{name}_endpoint_gate"
        _write_json(summary_path, summary)
        print(json.dumps({"event": "stage", "stage": summary["stage"]}), flush=True)
        endpoint_value = compiled_forward(q0)
        _block_tree(endpoint_value)
        endpoint_row, endpoint_diagnostics = _parse_forward(
            resolution, points[0], endpoint_value, scales
        )
        rows.append(endpoint_row)
        diagnostics[name].append(endpoint_diagnostics)
        _write_csv(csv_path, rows)
        endpoint_gates[name] = {
            "passed": False,
            "atol": TARGET_ZERO_ATOL,
            "vgg_loss": endpoint_row["vgg_loss"],
            "melt_loss": endpoint_row["melt_loss"],
        }
        summary["endpoint_gates"] = endpoint_gates
        _write_json(summary_path, summary)
        endpoint_gates[name] = _endpoint_gate(resolution, endpoint_row)
        summary["endpoint_gates"] = endpoint_gates
        _write_json(summary_path, summary)

        for index, point in enumerate(points[1:], start=1):
            summary["stage"] = f"{name}_landscape_alpha_{point['alpha']:.2f}"
            _write_json(summary_path, summary)
            print(
                json.dumps(
                    {
                        "event": "forward",
                        "resolution_um": resolution,
                        "index": index,
                        "alpha": point["alpha"],
                        "P": point["P"],
                        "V": point["V"],
                    }
                ),
                flush=True,
            )
            value = compiled_forward(
                jnp.asarray(point["q"], dtype=jnp.float32)
            )
            _block_tree(value)
            row, diagnostic = _parse_forward(resolution, point, value, scales)
            rows.append(row)
            diagnostics[name].append(diagnostic)
            _write_csv(csv_path, rows)

        summary["stage"] = f"{name}_value_and_grad"
        _write_json(summary_path, summary)
        print(json.dumps({"event": "stage", "stage": summary["stage"]}), flush=True)
        timing[name] = _time_value_and_grad(forward, midpoint)
        summary["timing"] = timing
        _write_json(summary_path, summary)

    rows.sort(key=lambda row: (-float(row["resolution_um"]), row["alpha"]))
    _write_csv(csv_path, rows)
    if len(rows) != 2 * N_ALPHA:
        raise RuntimeError(f"expected 42 landscape rows, got {len(rows)}")
    for alpha_index in range(N_ALPHA):
        pair = [rows[alpha_index], rows[N_ALPHA + alpha_index]]
        for field in ("alpha", "P", "V"):
            if pair[0][field] != pair[1][field]:
                raise RuntimeError(f"5 um and 2 um differ in {field}")
    loss_values = np.asarray(
        [
            (row["vgg_loss"], row["melt_loss"], row["total_loss"])
            for row in rows
        ],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(loss_values)):
        raise RuntimeError("landscape contains non-finite losses")

    summary["stage"] = "plot"
    _write_json(summary_path, summary)
    _plot(rows, vgg_figure, "vgg_loss", "Raw VGG loss")
    _plot(rows, melt_figure, "melt_loss", "Raw melt loss")
    ratio = timing["2um"]["steady_value_and_grad_s"] / timing["5um"][
        "steady_value_and_grad_s"
    ]
    summary.update(
        {
            "status": "complete",
            "stage": "complete",
            "run_exit_code": 0,
            "row_count": len(rows),
            "endpoint_gates": endpoint_gates,
            "timing": timing,
            "steady_runtime_ratio_2um_over_5um": ratio,
            "diagnostics": diagnostics,
            "outputs": {
                "csv": str(csv_path),
                "vgg_figure": str(vgg_figure),
                "melt_figure": str(melt_figure),
            },
        }
    )
    _write_json(summary_path, summary)
    print(json.dumps({"event": "complete", "summary": summary}), flush=True)


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tesr-5um", type=Path, required=True)
    parser.add_argument("--target-5um", type=Path, required=True)
    parser.add_argument("--target-report-5um", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--physical-gpu", type=int, default=1)
    return parser


def main():
    run(_parser().parse_args())


if __name__ == "__main__":
    main()
