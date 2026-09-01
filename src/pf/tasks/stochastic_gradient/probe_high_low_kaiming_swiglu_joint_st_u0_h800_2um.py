"""Run one production High-to-Low SwiGLU Joint-ST u0 gate on H800."""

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


REMAT_MODE = "two_level"
REMAT_CHUNK_STEPS = 320
REMAT_INNER_STEPS = 32
REMAT_CHUNKS_PER_BLOCK = 64


def run(initial_tesr, target_archive, output_dir, source_commit):
    configure_global_fp32()
    import jax
    import jaxlib

    from src.pf.tasks.stochastic_gradient import swiglu_time_control_2um

    output, paths = _prepare_output(output_dir)
    experiment = _build_experiment(
        initial_tesr,
        target_archive=target_archive,
        backward_kind="triangular_joint",
        remat_mode=REMAT_MODE,
        remat_chunk_steps=REMAT_CHUNK_STEPS,
        remat_inner_steps=REMAT_INNER_STEPS,
        remat_chunks_per_block=REMAT_CHUNKS_PER_BLOCK,
        compile_gradient=True,
        controller_module=swiglu_time_control_2um,
    )
    parameters = experiment["initial_parameters"]
    result_device, value_and_grad_seconds = _run_compiled(
        experiment["gradient_compiled"], parameters
    )
    ((loss_device, auxiliary_device), gradient_device) = result_device
    loss, auxiliary, gradient = jax.device_get(
        (loss_device, auxiliary_device, gradient_device)
    )
    gradient_leaves = {
        name: np.asarray(gradient["P"][name])
        for name in swiglu_time_control_2um.PARAMETER_NAMES
    }
    leaf_finite = {
        name: bool(np.all(np.isfinite(value)))
        for name, value in gradient_leaves.items()
    }
    leaf_norms = {
        name: float(np.linalg.norm(value))
        for name, value in gradient_leaves.items()
    }
    gradient_norm = float(
        swiglu_time_control_2um.network_gradient_norm(gradient)
    )
    power = np.asarray(jax.device_get(experiment["initial_power"]))
    power_finite = bool(np.all(np.isfinite(power)))
    power_interior = bool(np.min(power) > 50.0 and np.max(power) < 500.0)
    passed = bool(
        np.isfinite(float(loss))
        and power_finite
        and power_interior
        and all(leaf_finite.values())
        and np.isfinite(gradient_norm)
    )
    report = {
        "complete": True,
        "passed": passed,
        "source_commit": str(source_commit),
        "configuration": {
            "controller": "two_layer_kaiming_swiglu_3_16_16_1",
            "controller_seed": (
                swiglu_time_control_2um.CONTROLLER_INITIALIZATION_SEED
            ),
            "backward_kind": "triangular_joint",
            "triangular_delta": TRIANGULAR_DELTA,
            "control_parameterization": "bounded_tanh_50_500_W",
            "precision": "global_fp32",
            "remat_mode": REMAT_MODE,
            "remat_chunk_steps": REMAT_CHUNK_STEPS,
            "remat_inner_steps": REMAT_INNER_STEPS,
            "remat_chunks_per_block": REMAT_CHUNKS_PER_BLOCK,
            "initial_tesr": str(Path(initial_tesr).resolve()),
            "target_archive": str(Path(target_archive).resolve()),
        },
        "runtime": {
            "device": jax.devices()[0].device_kind,
            "jax": jax.__version__,
            "jaxlib": jaxlib.__version__,
            "value_and_grad_seconds": float(value_and_grad_seconds),
        },
        "forward": {
            "loss": float(loss),
            "fired": int(np.count_nonzero(auxiliary["fired"])),
            "blocked": int(np.count_nonzero(auxiliary["blocked"])),
            "P_min": float(np.min(power)),
            "P_mean": float(np.mean(power)),
            "P_max": float(np.max(power)),
            "power_finite": power_finite,
            "power_strictly_interior": power_interior,
        },
        "gradient": {
            "leaf_finite": leaf_finite,
            "leaf_norms": leaf_norms,
            "global_norm": gradient_norm,
        },
        "output_dir": output,
    }
    report_path = paths["reports"] / "h800_joint_st_u0.json"
    _atomic_json(report_path, report)
    print(json.dumps(report, default=str, sort_keys=True), flush=True)
    if not passed:
        raise RuntimeError("High-to-Low SwiGLU H800 u0 gate failed")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-tesr", required=True, type=Path)
    parser.add_argument("--target-archive", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    arguments = parser.parse_args()
    run(
        arguments.initial_tesr,
        arguments.target_archive,
        arguments.output_dir,
        arguments.source_commit,
    )


if __name__ == "__main__":
    main()
