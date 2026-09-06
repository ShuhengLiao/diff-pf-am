"""Exactly eight frozen power-schedule primals, with no PF gradients or retries."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import threading
import time

import numpy as np

from src.pf.tasks.stochastic_gradient import dists_structure_texture as shared


def run_sequence(evaluate):
    """Failure propagates immediately; completed points are never evaluated twice."""
    return [evaluate(index, front, back) for index, (front, back) in enumerate(shared.POINTS, 1)]


def gpu_memory_mib(uuid):
    value = subprocess.check_output(["nvidia-smi", f"--id={uuid}", "--query-gpu=memory.used",
                                     "--format=csv,noheader,nounits"], text=True, timeout=10)
    return float(value.strip())


def build_forward(args, cfg, target):
    import jax
    import jax.numpy as jnp
    from src.pf.gaussian_nucleation.hard_v2.backward_solver import make_hard_v2_backward_forward
    from src.pf.ss316l_design.roi_vgg_design import make_differentiable_temperature, roi_soft_boundary
    from src.pf.tasks.stochastic_gradient.run_hard_v2_fixed_bbox_different_init_50step_2um import build_different_init_problems
    from src.pf.tasks.stochastic_gradient import evaluate_bspline_hard_target_reachability_2um as reach
    from src.pf.tasks.stochastic_gradient.run_bspline_dists_region_vgg_10step_2um import streaming_temperature_maximum

    if jax.config.jax_enable_x64 or len(jax.devices()) != 1 or jax.devices()[0].platform != "gpu":
        raise RuntimeError("global FP32 and exactly one GPU are required")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.physical_gpu_uuid:
        raise RuntimeError("physical GPU UUID binding changed")
    expected_physics = {"n_steps": 14167, "capacity": 16, "q_occ_max": .1,
                        "remat_mode": "three_level", "remat_chunk_steps": 320,
                        "remat_inner_steps": 32, "remat_chunks_per_block": 64,
                        "fixed_velocity_mm_per_s": 700., "backward_kind": "time_only",
                        "precision": "global_fp32"}
    for key, value in expected_physics.items():
        if cfg["physics"][key] != value:
            raise RuntimeError(f"frozen physics changed: {key}")
    initial_sha = reach._validate_sha256(args.initial_tesr, cfg["candidate"]["sha256"], "frozen seed-2 TESR")
    problem, _, source = build_different_init_problems(args.initial_tesr)
    shape, index = tuple(problem["shape_zyx"]), int(problem["xz_index"])
    if shape != (50, 100, 260) or index != 50 or int(problem["config"].num_orientations) != 20:
        raise RuntimeError("frozen grid/orientations/index changed")
    if not np.allclose(problem["config"].spacing, (.002,) * 3, rtol=0, atol=1e-12):
        raise RuntimeError("frozen spacing changed")
    if float(problem["config"].dt) != 2e-7 or int(problem["bank"].accepted_count) != 4155:
        raise RuntimeError("frozen dt/bank size changed")
    if source["crn"] != cfg["source_metadata"]["crn"]:
        raise RuntimeError("frozen common random sources changed")
    if any(source["initial"][k] != cfg["source_metadata"]["initial"][k]
           for k in ("neper_seed", "orientation_seed")):
        raise RuntimeError("frozen initial orientation source changed")
    problem["temperature_for_process"] = make_differentiable_temperature(
        problem["centroids"], 134, kernel=problem.get("thermal_kernel", "dense"),
        shape_zyx=shape, fixed_velocity_mm_per_s=700.)
    parameters = problem["parameters"]._replace(mean_undercooling_K=8., std_undercooling_K=4.)
    forward = make_hard_v2_backward_forward(
        problem, n_steps=14167, capacity=16, backward_kind="time_only", q_occ_max=.1,
        remat_chunk_steps=320, remat_mode="three_level", remat_inner_steps=32,
        remat_chunks_per_block=64, pf_integrator="custom_vjp", fixed_pf_parameters=parameters)
    power = jnp.asarray(shared.power_schedule(*shared.POINTS[0]))
    started = time.perf_counter()
    # lower/compile traces the primal but does not execute a physical point.
    compiled = jax.jit(lambda p: forward(p, parameters)).lower(power).compile()
    compile_pf = time.perf_counter() - started
    started = time.perf_counter()
    thermal = jax.jit(lambda p: streaming_temperature_maximum(
        problem["temperature_for_process"], p, 14167).reshape(-1)).lower(power).compile()
    compile_thermal = time.perf_counter() - started
    roi = np.zeros((50, 260), np.float32)
    roi[:, 4:253] = 1
    started = time.perf_counter()
    boundary = jax.jit(lambda eta: roi_soft_boundary(
        eta.reshape((*shape, 20))[:, index], jnp.asarray(roi), (0, 50, 4, 253), beta=10.))
    boundary = boundary.lower(jnp.asarray(problem["initial_eta"])).compile()
    compile_boundary = time.perf_counter() - started
    source.update(initial_tesr_sha256=initial_sha, bank_sha256=problem["bank_sha256"],
                  target_archive=str(args.target_archive), target_sha256=target["sha256"],
                  physics=expected_physics, pf_integrator="custom_vjp", mean_undercooling_K=8., std_undercooling_K=4.)
    return compiled, thermal, boundary, source, {
        "compile_pf_seconds": compile_pf, "compile_thermal_seconds": compile_thermal,
        "compile_boundary_seconds": compile_boundary}


def run(args, output, summary):
    import jax
    import jax.numpy as jnp

    cfg, target, references, paths = shared.load_references(args.comparison_root, args.target_boundary, args.target_archive)
    visual = shared.load_visual(target["boundary"], output)
    shared.require_score(visual.metadata == cfg["visual_loss"], "loaded model differs from frozen training model")
    gate, _ = shared.score_boundary(visual, references["u0"]["boundary"], state_name="u0",
                                     recorded=shared.EXPECTED_LOSSES["u0"])
    self_score, _ = shared.score_boundary(visual, target["boundary"], state_name="target_self", recorded=0.)
    shared.require_score(abs(self_score["total_B"]) <= shared.TOLERANCE, "B self score is nonzero")
    shared.io.write_csv(output / "reports/weights.csv", shared.weight_rows(visual))
    summary.update(status="compiling", startup_score=gate, self_score=self_score, reference_sources=paths,
                   visual_loss=visual.metadata, fixed_structure_multipliers={"A": 1, "B": 2},
                   reference_for_unqualified_metrics="original Target", fit_metric_suffix="_to_fit")
    shared.io.write_json(output / "reports/summary.json", summary)
    shared.check_shared_failure(output)
    forward, thermal, boundary, source, compile_times = build_forward(args, cfg, target)
    summary.update(compile_times, input_contract=source)
    rows = []
    started_all = time.perf_counter()

    def evaluate_point(index, front, back):
        shared.check_shared_failure(output)
        shared.memory_record(64)
        point = f"{index:02d}_p{front:03d}_{back:03d}"
        root = output / "points" / point
        if root.exists():
            raise FileExistsError(root)
        (root / "numpy").mkdir(parents=True)
        power = shared.power_schedule(front, back)
        summary.update(status="forward", active_point=point)
        summary["pf_attempts"] += 1
        shared.io.write_json(output / "reports/summary.json", summary)
        began = time.perf_counter()
        gpu_before = gpu_memory_mib(args.physical_gpu_uuid)
        result = forward(jnp.asarray(power))
        jax.block_until_ready(result)
        pf_seconds = time.perf_counter() - began
        summary["pf_completed"] += 1
        health = {key: bool(result[key]) if key == "finite" else int(result[key]) for key in shared.HEALTH}
        if not health["finite"] or any(health[k] for k in shared.HEALTH[1:]):
            shared.io.write_json(root / "reports/failure.json", {"health": health, "point": point})
            raise RuntimeError(f"point {point} failed physical health: {health}")
        summary.update(status="thermal", last_pf_seconds=pf_seconds)
        shared.io.write_json(output / "reports/summary.json", summary)
        began = time.perf_counter()
        maximum = np.asarray(thermal(jnp.asarray(power)))
        thermal_seconds = time.perf_counter() - began
        summary["thermal_completed"] += 1
        began = time.perf_counter()
        image = np.asarray(boundary(result["eta"]))
        boundary_seconds = time.perf_counter() - began
        state = {"schema_name": np.asarray(shared.SCHEMA_NAME), "schema_version": np.asarray(1, np.int32),
                 "state_role": np.asarray("fixed_power_candidate"), "label": np.asarray(f"{front}/{back} W"),
                 "eta": np.asarray(result["eta"]), "maximum_temperature": maximum, "boundary": image,
                 "power_W": power, "shape_zyx": np.asarray(target["shape_zyx"], np.int32),
                 "spacing_mm": np.asarray(target["spacing_mm"], np.float64), "xz_index": np.asarray(50, np.int32),
                 "liquidus_temperature": np.asarray(target["liquidus_temperature"], np.float64),
                 "colors": np.asarray(target["colors"]), "source_commit": np.asarray(args.source_commit),
                 "input_sources_json": np.asarray(json.dumps(source, sort_keys=True)),
                 "target_archive": np.asarray(str(args.target_archive)),
                 "fired": np.asarray(result["state"].fired), "blocked": np.asarray(result["blocked"]),
                 "maximum_opportunities": np.asarray(result["maximum_opportunities"]),
                 **{k: np.asarray(result[k]) for k in shared.HEALTH}}
        state_path = root / "numpy/forward_state.npz"
        began = time.perf_counter()
        saved = shared.save_point_state(state_path, state)
        save_seconds = time.perf_counter() - began
        shared.check_shared_failure(output)
        score, _ = shared.score_boundary(visual, saved["boundary"], state_name=point)
        small = {"boundary": saved["boundary"], "power_W": saved["power_W"],
                 "maximum_temperature_xz": saved["maximum_temperature"].reshape((50, 100, 260))[:, 50]}
        metric_started = time.perf_counter()
        metrics = shared.common_metrics(small, target, references["fit"])
        memory_stats = jax.devices()[0].memory_stats() or {}
        row = {"point": point, "front_W": front, "back_W": back, "mean_W": float(power.mean()),
               "front_minus_back_W": front - back, **score, **metrics, **health,
               "fired": int(np.count_nonzero(saved["fired"])), "blocked": int(np.count_nonzero(saved["blocked"])),
               "maximum_opportunities": int(saved["maximum_opportunities"]),
               "compile_pf_seconds": compile_times["compile_pf_seconds"] if index == 1 else 0.,
               "compile_thermal_seconds": compile_times["compile_thermal_seconds"] if index == 1 else 0.,
               "compile_boundary_seconds": compile_times["compile_boundary_seconds"] if index == 1 else 0.,
               "pf_seconds": pf_seconds, "thermal_seconds": thermal_seconds, "boundary_seconds": boundary_seconds,
               "save_seconds": save_seconds, "metric_seconds": time.perf_counter() - metric_started,
               "gpu_before_MiB": gpu_before, "gpu_after_MiB": gpu_memory_mib(args.physical_gpu_uuid),
               "gpu_allocator_peak_bytes": memory_stats.get("peak_bytes_in_use"),
               "state_path": str(state_path), "schedule_path": str(state_path) + "::power_W",
               "pf_calls": 1, "gradient_calls": 0, "complete": True, "status": "complete", "exit_info": "success",
               **shared.memory_record(64)}
        rows.append(row)
        shared.io.write_json(root / "reports/metrics.json", row)
        shared.io.write_csv(output / "reports/point_metrics.csv", rows)
        summary.update(status="point_complete", points_completed=len(rows), elapsed_points_seconds=time.perf_counter() - started_all,
                       **shared.memory_record(64))
        shared.io.write_json(output / "reports/summary.json", summary)
        print(f"{point} complete: A={score['total_A']:.8f} B={score['total_B']:.8f} "
              f"Target IoU={metrics['melt_iou']:.6f}; PF={pf_seconds:.1f}s", flush=True)
        return row

    run_sequence(evaluate_point)
    if summary["pf_attempts"] != 8 or summary["pf_completed"] != 8 or len(rows) != 8:
        raise RuntimeError("physical forward count differs from exactly eight")
    intervals = shared.interval_comparisons(rows)
    ranks, correlations = shared.rank_summary(rows)
    shared.io.write_csv(output / "reports/adjacent_intervals.csv", intervals)
    shared.io.write_csv(output / "reports/rankings.csv", ranks)
    summary.update(complete=True, status="complete", points_completed=8, spearman_negative_dists_target_iou=correlations,
                   score_down_iou_down_count={g: sum(r[f"score_down_iou_down_{g}"] for r in intervals) for g in ("A", "B")},
                   opposite_interval_counts={g: {m: sum(r[f"opposite_{m}_{g}"] for r in intervals)
                                                for m in ("iou", "boundary_mse", "geometry_dice_loss")} for g in ("A", "B")},
                   state_paths=[r["state_path"] for r in rows],
                   scientific_decision="pending figure review; numerical completion alone does not establish support for B")
    shared.io.write_json(output / "reports/summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("comparison-root", "target-boundary", "target-archive", "initial-tesr", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--physical-gpu-uuid", required=True)
    parser.add_argument("--source-commit", required=True)
    args = parser.parse_args()
    if os.environ.get("JAX_ENABLE_X64") != "0":
        raise RuntimeError("set JAX_ENABLE_X64=0 before importing the program")
    output = shared.prepare_output(args.output_dir)
    summary = {"complete": False, "status": "building", "source_commit": args.source_commit,
               "physical_gpu_uuid": args.physical_gpu_uuid, "pf_attempts": 0, "pf_completed": 0,
               "thermal_completed": 0, "gradient_calls": 0, "points_completed": 0}
    shared.io.write_json(output / "reports/summary.json", summary)
    samples, stop = [], threading.Event()

    def sample():
        while not stop.is_set():
            try:
                samples.append({"time_unix": time.time(), "gpu_memory_MiB": gpu_memory_mib(args.physical_gpu_uuid)})
            except (subprocess.SubprocessError, ValueError) as error:
                samples.append({"time_unix": time.time(), "error": str(error)})
            stop.wait(1)

    worker = threading.Thread(target=sample, daemon=True)
    worker.start()
    try:
        run(args, output, summary)
    except Exception as error:
        shared.record_failure(output, summary, error)
        raise
    finally:
        stop.set()
        worker.join(timeout=12)
        shared.io.write_csv(output / "reports/gpu_memory.csv", samples)


if __name__ == "__main__":
    main()
