"""Profile one fixed two-level/320 2 um loss-and-backward call."""

from __future__ import annotations

import argparse
import json
from math import floor
from pathlib import Path
import subprocess
import threading
import time

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    build_compact_sphere_stencil,
)
from src.pf.gaussian_nucleation.hard_v2.state import initialize_hard_state
from src.pf.tasks.stochastic_gradient import (
    run_hard_v2_morphology_observation_lr003_30step_2um as production,
)
from src.pf.tasks.stochastic_gradient import (
    run_hard_v2_vgg_spatial_induction_50step_5um as common,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
    CONTENT_HEAVY_VGG_MORPHOLOGY_WEIGHTS,
)


REMAT_CHUNK_STEPS = 320
GPU_TOTAL_MEMORY_MIB = 97887.0
BASELINE_PEAK_MEMORY_MIB = 67287.0
ONE_LEVEL_REQUESTED_BYTES = 1178082529184
EXPECTED_LOSS = 2.007411241531372
EXPECTED_GRADIENT = np.asarray(
    (-100.87335205078125, 155.92074584960938), dtype=np.float64
)
EXPECTED_FIRED = 215
EXPECTED_BLOCKED = 471


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
    temporary.replace(path)


def _gpu_used_mib(physical_gpu):
    output = subprocess.check_output(
        (
            "nvidia-smi",
            f"--id={int(physical_gpu)}",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ),
        text=True,
    )
    return float(output.strip().splitlines()[0])


def _timed_with_peak(compiled, argument, physical_gpu):
    stop = threading.Event()
    samples = [_gpu_used_mib(physical_gpu)]

    def sample():
        while not stop.wait(1.0):
            samples.append(_gpu_used_mib(physical_gpu))

    worker = threading.Thread(target=sample, daemon=True)
    worker.start()
    started = time.perf_counter()
    try:
        result = compiled(argument)
        leaves = jax.tree_util.tree_leaves(result)
        if leaves:
            leaves[0].block_until_ready()
    finally:
        elapsed = time.perf_counter() - started
        stop.set()
        worker.join()
        samples.append(_gpu_used_mib(physical_gpu))
    return result, elapsed, max(samples), samples[0]


def _is_full_gradient(result):
    if not isinstance(result, tuple) or len(result) != 2:
        return False
    value, gradient = result
    if np.shape(gradient) != (2,) or not isinstance(value, tuple):
        return False
    return len(value) == 2 and isinstance(value[1], dict) and "style_loss" in value[1]


def _gradient_record(result, seconds, peak_mib, start_mib):
    ((loss, auxiliary), gradient) = result
    gradient_host = np.asarray(jax.device_get(gradient), dtype=np.float64)
    fired = np.asarray(jax.device_get(auxiliary["fired"]), dtype=bool)
    blocked = np.asarray(jax.device_get(auxiliary["blocked"]), dtype=bool)
    return {
        "seconds": float(seconds),
        "peak_memory_mib": float(peak_mib),
        "start_memory_mib": float(start_mib),
        "loss": float(np.asarray(jax.device_get(loss))),
        "gradient": gradient_host.tolist(),
        "fired": int(np.count_nonzero(fired)),
        "blocked": int(np.count_nonzero(blocked)),
    }


def _checkpoint_state(problem, q):
    initial_eta = jnp.asarray(problem["initial_eta"])
    accepted = int(problem["bank"].accepted_count)
    stencil = build_compact_sphere_stencil(
        problem["config"], problem["bank"], problem["sphere_config"]
    )
    process = common.process_from_q(jnp.asarray(q, dtype=jnp.float32))
    temperature = problem["temperature_for_process"]
    initial_temperature = jnp.asarray(
        jnp.reshape(temperature(0, process), (-1,)), dtype=initial_eta.dtype
    )
    liquidus = jnp.asarray(
        problem["config"].nucleation.liquidus_temperature,
        dtype=initial_eta.dtype,
    )
    state = initialize_hard_state(
        initial_temperature[stencil.site_linear_indices[:accepted]], liquidus
    )
    carry = (
        initial_eta,
        initial_temperature,
        state,
        jnp.zeros((accepted,), dtype=bool),
        *(jnp.asarray(0, dtype=jnp.int32) for _ in range(6)),
    )
    leaves = []
    total_nbytes = 0
    for path, leaf in jax.tree_util.tree_flatten_with_path(carry)[0]:
        nbytes = int(leaf.size) * int(leaf.dtype.itemsize)
        leaves.append(
            {
                "path": jax.tree_util.keystr(path),
                "shape": list(leaf.shape),
                "dtype": str(leaf.dtype),
                "nbytes": nbytes,
            }
        )
        total_nbytes += nbytes
    return {
        "leaves": leaves,
        "total_nbytes": total_nbytes,
        "total_mib": total_nbytes / 2**20,
    }


def _static_memory_account(problem, q):
    carry = _checkpoint_state(problem, q)
    carry_bytes = int(carry["total_nbytes"])
    n_steps = int(production.N_STEPS)
    full_chunks, remainder = divmod(n_steps, REMAT_CHUNK_STEPS)
    remaining_mib = GPU_TOTAL_MEMORY_MIB - BASELINE_PEAK_MEMORY_MIB
    reserved_mib = 5.0 * 1024.0
    return {
        "carry": carry,
        "scan": {
            "n_steps": n_steps,
            "chunk_steps": REMAT_CHUNK_STEPS,
            "full_chunks": full_chunks,
            "remainder_steps": remainder,
            "expression": f"{full_chunks} x {REMAT_CHUNK_STEPS} + {remainder}",
            "structural_physical_step_evaluations": (
                3 * full_chunks * REMAT_CHUNK_STEPS + 2 * remainder
            ),
            "forward_equivalents": (
                3 * full_chunks * REMAT_CHUNK_STEPS + 2 * remainder
            ) / n_steps,
        },
        "derived": {
            "all_steps_bytes": carry_bytes * n_steps,
            "all_steps_tib": carry_bytes * n_steps / 2**40,
            "one_chunk_bytes": carry_bytes * REMAT_CHUNK_STEPS,
            "one_chunk_gib": carry_bytes * REMAT_CHUNK_STEPS / 2**30,
            "two_chunk_stacks_bytes": 2 * carry_bytes * REMAT_CHUNK_STEPS,
            "two_chunk_stacks_gib": 2 * carry_bytes * REMAT_CHUNK_STEPS / 2**30,
            "baseline_peak_memory_mib": BASELINE_PEAK_MEMORY_MIB,
            "remaining_memory_mib": remaining_mib,
            "full_carries_in_remaining_memory": floor(
                remaining_mib / carry["total_mib"]
            ),
            "full_carries_with_5gib_reserve": floor(
                (remaining_mib - reserved_mib) / carry["total_mib"]
            ),
            "one_level_requested_bytes": ONE_LEVEL_REQUESTED_BYTES,
            "one_level_requested_tib": ONE_LEVEL_REQUESTED_BYTES / 2**40,
        },
    }


def _profile_options():
    options = jax.profiler.ProfileOptions()
    options.python_tracer_level = 0
    options.host_tracer_level = 2
    options.enable_hlo_proto = True
    return options


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    profiles = output / "profiles" / "steady_value_and_grad"
    reports.mkdir(parents=True, exist_ok=True)
    profiles.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(arguments.checkpoint).resolve()
    with np.load(checkpoint, allow_pickle=False) as archive:
        q = np.asarray(archive["q"], dtype=np.float32)
        stored_configuration = json.loads(
            str(archive["configuration_json"].item())
        )
    if q.shape != (2,):
        raise RuntimeError("fixed checkpoint q must have shape (2,)")

    common.REMAT_CHUNK_STEPS = REMAT_CHUNK_STEPS
    problem = production._build_problem()
    static_account = _static_memory_account(problem, q)
    _write_json(reports / "static_memory_account.json", static_account)

    original_load_checkpoint = common.load_adam_checkpoint

    def load_fixed_q_checkpoint(path, unused_configuration):
        restored = original_load_checkpoint(path, stored_configuration)
        if not np.array_equal(np.asarray(restored["q"]), q):
            raise RuntimeError("fixed q changed while loading checkpoint")
        return restored

    calls = []
    live_path = reports / "profile_calls.json"

    def measured_run_compiled(compiled, argument):
        result, elapsed, peak_mib, start_mib = _timed_with_peak(
            compiled, argument, arguments.physical_gpu
        )
        if _is_full_gradient(result) and not calls:
            calls.append(
                {
                    "kind": "warmup",
                    **_gradient_record(
                        result, elapsed, peak_mib, start_mib
                    ),
                }
            )
            _write_json(live_path, {"calls": calls})
            with jax.profiler.trace(
                profiles,
                create_perfetto_trace=True,
                profiler_options=_profile_options(),
            ):
                traced, traced_elapsed, traced_peak, traced_start = (
                    _timed_with_peak(
                        compiled, argument, arguments.physical_gpu
                    )
                )
            calls.append(
                {
                    "kind": "steady_trace",
                    **_gradient_record(
                        traced,
                        traced_elapsed,
                        traced_peak,
                        traced_start,
                    ),
                }
            )
            _write_json(live_path, {"calls": calls})
            return traced, traced_elapsed
        return result, elapsed

    common.load_adam_checkpoint = load_fixed_q_checkpoint
    common._run_compiled = measured_run_compiled
    summary = common.run(
        output / "production_sanity",
        None,
        n_steps=production.N_STEPS,
        n_updates=production.N_UPDATES,
        learning_rate=production.LEARNING_RATE,
        artifact_prefix="profile_two_level_320",
        task_name="Profile 2 um two-level/320 backward cost",
        snapshot_updates=(),
        boundary_beta=production.BOUNDARY_BETA,
        resume_from=checkpoint,
        sanity_only=True,
        morphology_weights=CONTENT_HEAVY_VGG_MORPHOLOGY_WEIGHTS,
        morphology_label="VGG",
        prepared_problem=problem,
        expected_bank_sha256=production.EXPECTED_BANK_SHA256,
        monitor_mask_only=False,
        cross_init_outputs=False,
        pure_vgg_outputs=False,
        resolution="2um",
        expected_shape=production.SHAPE_ZYX,
        expected_spacing_um=production.SPACING_UM,
        remat_mode="two_level",
        remat_inner_steps=32,
        remat_chunks_per_block=64,
        experiment_metadata={
            "profile_only": True,
            "source_commit": arguments.source_commit,
            "remat_mode": "two_level",
            "remat_chunk_steps": REMAT_CHUNK_STEPS,
        },
    )
    if len(calls) != 2:
        raise RuntimeError(f"expected warmup and trace calls, got {len(calls)}")
    last = calls[-1]
    parity = {
        "loss_difference": last["loss"] - EXPECTED_LOSS,
        "gradient_difference": (
            np.asarray(last["gradient"], dtype=np.float64) - EXPECTED_GRADIENT
        ).tolist(),
        "fired_difference": last["fired"] - EXPECTED_FIRED,
        "blocked_difference": last["blocked"] - EXPECTED_BLOCKED,
    }
    if last["fired"] != EXPECTED_FIRED or last["blocked"] != EXPECTED_BLOCKED:
        raise RuntimeError("hard event trajectory changed during profiling")
    if not np.isclose(last["loss"], EXPECTED_LOSS, rtol=1.0e-6, atol=1.0e-7):
        raise RuntimeError("profile loss changed")
    if not np.allclose(last["gradient"], EXPECTED_GRADIENT, rtol=1.0e-5, atol=1.0e-5):
        raise RuntimeError("profile gradient changed")
    traces = sorted(profiles.rglob("perfetto_trace.json.gz"))
    if len(traces) != 1:
        raise RuntimeError(f"expected one Perfetto trace, found {len(traces)}")
    report = {
        "complete": True,
        "source_commit": arguments.source_commit,
        "q": q.tolist(),
        "configuration": {
            "remat_mode": "two_level",
            "remat_chunk_steps": REMAT_CHUNK_STEPS,
            "n_steps": production.N_STEPS,
            "shape_zyx": list(production.SHAPE_ZYX),
            "backward_kind": "time_only",
            "pf_integrator": "custom_vjp",
        },
        "calls": calls,
        "parity": parity,
        "pipeline_gate_passed": bool(summary["pipeline_gate"]["passed"]),
        "trace": str(traces[0]),
    }
    _write_json(reports / "profile_summary.json", report)
    print(json.dumps({"event": "profile_complete", **report}), flush=True)


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--physical-gpu", type=int, choices=(0,), default=0)
    return parser.parse_args()


if __name__ == "__main__":
    run(_parse_args())
