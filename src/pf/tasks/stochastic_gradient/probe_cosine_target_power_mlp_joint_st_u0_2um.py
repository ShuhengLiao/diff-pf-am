"""Probe Time-Only and Joint-ST u0 gradients for one frozen cosine target."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.pf.tasks.stochastic_gradient.run_hard_v2_mlp_time_control_50step_2um import (
    TRIANGULAR_DELTA,
    _atomic_json,
    _build_experiment,
    _prepare_output,
    _run_compiled,
    configure_global_fp32,
)


LEARNING_RATE = 0.05
REMAT_MODE = "two_level"
REMAT_CHUNK_STEPS = 320
REMAT_INNER_STEPS = 32
REMAT_CHUNKS_PER_BLOCK = 64


def _host_gradient(gradient):
    from src.pf.tasks.stochastic_gradient.mlp_time_control_2um import (
        PARAMETER_NAMES,
    )

    return {
        name: np.asarray(gradient["P"][name], dtype=np.float32).copy()
        for name in PARAMETER_NAMES
    }


def _gradient_finite(gradient):
    return bool(all(np.all(np.isfinite(value)) for value in gradient.values()))


def _gradient_norm(gradient):
    squared = sum(
        np.sum(np.asarray(value, dtype=np.float64) ** 2)
        for value in gradient.values()
    )
    return float(np.sqrt(squared))


def _run_u0(initial_tesr, target_archive, backward_kind):
    import jax

    from src.pf.tasks.stochastic_gradient.mlp_time_control_2um import (
        PARAMETER_NAMES,
        parameters_to_host,
    )

    experiment = _build_experiment(
        initial_tesr,
        target_archive=target_archive,
        backward_kind=backward_kind,
        remat_mode=REMAT_MODE,
        remat_chunk_steps=REMAT_CHUNK_STEPS,
        remat_inner_steps=REMAT_INNER_STEPS,
        remat_chunks_per_block=REMAT_CHUNKS_PER_BLOCK,
        compile_gradient=True,
    )
    parameters = experiment["initial_parameters"]
    result_device, gradient_seconds = _run_compiled(
        experiment["gradient_compiled"], parameters
    )
    ((loss_device, auxiliary_device), gradient_device) = result_device
    loss, auxiliary, gradient = jax.device_get(
        (loss_device, auxiliary_device, gradient_device)
    )
    controls = np.asarray(experiment["initial_power"], dtype=np.float32)
    parameter_arrays = parameters_to_host(parameters)["P"]
    record = {
        "loss": float(loss),
        "fired": np.asarray(auxiliary["fired"], dtype=bool),
        "blocked": np.asarray(auxiliary["blocked"], dtype=bool),
        "forward_finite": bool(auxiliary["finite"]),
        "overflow_count": int(auxiliary["overflow_count"]),
        "invalid_time_count": int(auxiliary["invalid_time_count"]),
        "ordering_error_count": int(auxiliary["ordering_error_count"]),
        "gradient": _host_gradient(gradient),
        "gradient_seconds": float(gradient_seconds),
        "P_active": controls,
        "parameters": {
            name: np.asarray(parameter_arrays[name], dtype=np.float32)
            for name in PARAMETER_NAMES
        },
    }
    if backward_kind == "time_only":
        hard_device, hard_seconds = _run_compiled(
            experiment["power_hard_compiled"], parameters
        )
        resolved, q_support = jax.device_get(
            (
                hard_device["state"].resolved,
                hard_device["resolution_q_support"],
            )
        )
        record["hard_resolved"] = np.asarray(resolved, dtype=bool)
        record["hard_q_support"] = np.asarray(q_support, dtype=np.float32)
        record["hard_forward_seconds"] = float(hard_seconds)
    return record


def _same_tree(left, right):
    return set(left) == set(right) and all(
        np.array_equal(left[name], right[name]) for name in left
    )


def run(initial_tesr, target_archive, output_dir):
    configure_global_fp32()
    from src.pf.tasks.stochastic_gradient.mlp_time_control_2um import (
        PARAMETER_NAMES,
    )
    from src.pf.tasks.stochastic_gradient.run_hard_v2_backward_comparison_5um import (
        Q_OCC_MAX,
    )

    output, paths = _prepare_output(output_dir)
    time_only = _run_u0(initial_tesr, target_archive, "time_only")
    joint_st = _run_u0(initial_tesr, target_archive, "triangular_joint")

    fire_gradient = {
        name: np.asarray(
            joint_st["gradient"][name] - time_only["gradient"][name],
            dtype=np.float32,
        )
        for name in PARAMETER_NAMES
    }
    margin = np.asarray(
        np.float32(Q_OCC_MAX) - time_only["hard_q_support"],
        dtype=np.float32,
    )
    active = (
        time_only["hard_resolved"]
        & np.isfinite(margin)
        & (np.abs(margin) < np.float32(TRIANGULAR_DELTA))
    )
    parity = {
        "parameters": _same_tree(
            time_only["parameters"], joint_st["parameters"]
        ),
        "P_active": bool(
            np.array_equal(time_only["P_active"], joint_st["P_active"])
        ),
        "loss": bool(time_only["loss"] == joint_st["loss"]),
        "fired": bool(
            np.array_equal(time_only["fired"], joint_st["fired"])
        ),
        "blocked": bool(
            np.array_equal(time_only["blocked"], joint_st["blocked"])
        ),
    }
    gradients = {
        "time_only": {
            "finite": _gradient_finite(time_only["gradient"]),
            "norm": _gradient_norm(time_only["gradient"]),
            "seconds": time_only["gradient_seconds"],
        },
        "joint_st": {
            "finite": _gradient_finite(joint_st["gradient"]),
            "norm": _gradient_norm(joint_st["gradient"]),
            "seconds": joint_st["gradient_seconds"],
        },
        "fire_st": {
            "finite": _gradient_finite(fire_gradient),
            "norm": _gradient_norm(fire_gradient),
        },
    }
    forward_valid = bool(
        time_only["forward_finite"]
        and joint_st["forward_finite"]
        and time_only["overflow_count"] == 0
        and joint_st["overflow_count"] == 0
        and time_only["invalid_time_count"] == 0
        and joint_st["invalid_time_count"] == 0
        and time_only["ordering_error_count"] == 0
        and joint_st["ordering_error_count"] == 0
    )
    passed = bool(
        all(parity.values())
        and forward_valid
        and all(record["finite"] for record in gradients.values())
    )
    report = {
        "complete": True,
        "passed": passed,
        "configuration": {
            "learning_rate": LEARNING_RATE,
            "backward_kind": "time_only and triangular_joint",
            "triangular_delta": TRIANGULAR_DELTA,
            "remat_mode": REMAT_MODE,
            "remat_chunk_steps": REMAT_CHUNK_STEPS,
            "precision": "global_fp32",
            "target_archive": str(Path(target_archive).resolve()),
            "initial_tesr": str(Path(initial_tesr).resolve()),
        },
        "u0_loss": {
            "time_only": time_only["loss"],
            "joint_st": joint_st["loss"],
        },
        "events": {
            "fired": int(np.count_nonzero(joint_st["fired"])),
            "blocked": int(np.count_nonzero(joint_st["blocked"])),
            "triangular_active": int(np.count_nonzero(active)),
        },
        "primal_parity": parity,
        "forward_valid": forward_valid,
        "gradients": gradients,
        "hard_forward_seconds": time_only["hard_forward_seconds"],
        "outputs": {
            "report": paths["reports"] / "u0_gradient_probe.json",
            "gradients": paths["numpy"] / "u0_gradient_vectors.npz",
        },
        "output_dir": output,
    }
    arrays = {
        "active_event_ids": np.flatnonzero(active).astype(np.int32),
        "active_event_margins": margin[active],
    }
    for name in PARAMETER_NAMES:
        arrays[f"g_time_MLP_P_{name}"] = time_only["gradient"][name]
        arrays[f"g_joint_MLP_P_{name}"] = joint_st["gradient"][name]
        arrays[f"g_fire_MLP_P_{name}"] = fire_gradient[name]
    np.savez_compressed(paths["numpy"] / "u0_gradient_vectors.npz", **arrays)
    _atomic_json(paths["reports"] / "u0_gradient_probe.json", report)
    print(json.dumps(report, default=str, sort_keys=True), flush=True)
    if not passed:
        raise RuntimeError("cosine-target Joint-ST u0 probe failed")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-tesr", required=True, type=Path)
    parser.add_argument("--target-archive", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    arguments = parser.parse_args()
    run(
        arguments.initial_tesr,
        arguments.target_archive,
        arguments.output_dir,
    )


if __name__ == "__main__":
    main()
