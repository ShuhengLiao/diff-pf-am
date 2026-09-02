"""Run the fixed 2 um High-to-Low Event-Only 0--1000 W diagnostic."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from src.pf.tasks.stochastic_gradient import (
    run_hard_v2_mlp_time_control_50step_2um as common,
)


N_UPDATES = 10
LEARNING_RATE = 0.1
EXPECTED_S0 = 1.3877042531967163
EXPECTED_C0 = 15.45239543914795


def parse_args(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--initial-tesr", required=True, type=Path)
    parser.add_argument("--target-archive", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def preflight(initial_tesr, target_archive, controller):
    target_path = Path(target_archive).expanduser().resolve()
    with np.load(target_path, allow_pickle=False) as archive:
        target_power = np.asarray(archive["target_P_active"], dtype=np.float32)
        checks = {
            "target_seed_1": int(archive["target_seed"]) == 1,
            "target_front_500_W": np.array_equal(
                target_power[:67], np.full(67, 500.0, dtype=np.float32)
            ),
            "target_back_100_W": np.array_equal(
                target_power[67:], np.full(67, 100.0, dtype=np.float32)
            ),
            "target_velocity_700_mm_per_s": (
                float(archive["fixed_velocity_mm_per_s"]) == 700.0
            ),
            "S0_frozen": np.isclose(
                float(archive["S0"]), EXPECTED_S0, rtol=0.0, atol=1.0e-7
            ),
            "C0_frozen": np.isclose(
                float(archive["C0"]), EXPECTED_C0, rtol=0.0, atol=1.0e-6
            ),
        }
        target_metadata = {
            "target_seed": int(archive["target_seed"]),
            "target_high_power_W": float(archive["high_power_W"]),
            "target_low_power_W": float(archive["low_power_W"]),
            "target_velocity_mm_per_s": float(
                archive["fixed_velocity_mm_per_s"]
            ),
            "S0": float(archive["S0"]),
            "C0": float(archive["C0"]),
        }
    if target_power.shape != (134,) or not all(checks.values()):
        raise RuntimeError(f"fixed High-to-Low target check failed: {checks}")

    parameters = controller.initialize_mlp_parameters()
    tau_active = controller.normalized_time_grid(134, midpoint=True)
    raw = np.asarray(
        controller.apply_mlp(parameters["P"], tau_active), dtype=np.float32
    )
    curves = controller.control_curves(parameters, tau_active, tau_active)
    power = np.asarray(curves["P_active"], dtype=np.float32)
    payload = {
        "event": "expanded_range_preflight",
        "target_archive": str(target_path),
        "target": target_metadata,
        "candidate_tesr": str(Path(initial_tesr).expanduser().resolve()),
        "candidate_seed": 2,
        "controller": "Kaiming SwiGLU 3-16-16-1",
        "controller_bounds_W": [
            controller.POWER_MIN_W,
            controller.POWER_MAX_W,
        ],
        "backward_kind": "time_only",
        "exact_event_time_ad": True,
        "local_fire_st": False,
        "Adam_learning_rate": LEARNING_RATE,
        "updates": N_UPDATES,
        "precision": "global FP32",
        "remat": {
            "mode": "three_level",
            "inner_steps": 32,
            "chunks_per_block": 64,
        },
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "u0": {
            "raw_min": float(np.min(raw)),
            "raw_mean": float(np.mean(raw)),
            "raw_max": float(np.max(raw)),
            "P_min": float(np.min(power)),
            "P_mean": float(np.mean(power)),
            "P_max": float(np.max(power)),
            "P_front_mean": float(np.mean(power[:67])),
            "P_back_mean": float(np.mean(power[67:])),
            "P_front_minus_back": float(
                np.mean(power[:67]) - np.mean(power[67:])
            ),
        },
    }
    print(json.dumps(payload), flush=True)
    return payload


def main():
    arguments = parse_args(__doc__)
    common.configure_global_fp32()
    from src.pf.tasks.stochastic_gradient import (
        swiglu_time_control_0_1000_2um as controller,
    )

    preflight(arguments.initial_tesr, arguments.target_archive, controller)
    common.N_UPDATES = N_UPDATES
    common.run(
        arguments.initial_tesr,
        arguments.output_dir,
        target_archive=arguments.target_archive,
        learning_rate=LEARNING_RATE,
        backward_kind="time_only",
        remat_mode="three_level",
        remat_chunk_steps=320,
        remat_inner_steps=32,
        remat_chunks_per_block=64,
        controller_module=controller,
        target_process_description=(
            "P(tau)=500 W for tau<0.5, 100 W otherwise; v=700 mm/s"
        ),
        normalizer_source_description=(
            "frozen_high_low_target_scalar_190W_700mmps_reference"
        ),
    )


if __name__ == "__main__":
    main()
