"""Run one fixed Mozaffar mapping/Adam-step High-to-Low diagnostic."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from src.pf.tasks.stochastic_gradient import (
    prepare_native_vgg_500_100_normalizers_2um as native_normalizers,
)
from src.pf.tasks.stochastic_gradient import (
    run_hard_v2_mlp_time_control_50step_2um as common,
)


N_UPDATES = 5
ALPHA = 0.25
NN_SEED = 1
VGG_PREPROCESSING = "native"
CASE_CONFIGS = {
    "relu_lr01": {
        "mapping": "direct_relu",
        "learning_rate": 0.1,
        "physical_gpu": "0",
    },
    "tanh_lr001": {
        "mapping": "bounded_tanh",
        "learning_rate": 0.01,
        "physical_gpu": "1",
    },
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=tuple(CASE_CONFIGS))
    parser.add_argument("--initial-tesr", required=True, type=Path)
    parser.add_argument("--target-archive", required=True, type=Path)
    parser.add_argument("--reference-archive", required=True, type=Path)
    parser.add_argument("--native-normalizers", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    return parser.parse_args()


def preflight(arguments, controller, normalizers):
    case = CASE_CONFIGS[arguments.case]
    target_path = Path(arguments.target_archive).expanduser().resolve()
    reference_path = Path(arguments.reference_archive).expanduser().resolve()
    normalizer_path = Path(arguments.native_normalizers).expanduser().resolve()
    with np.load(target_path, allow_pickle=False) as archive:
        target_power = np.asarray(archive["target_P_active"], dtype=np.float32)
        target_checks = {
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
            "target_bbox": tuple(
                int(value) for value in archive["fixed_observation_bbox"]
            )
            == common.FIXED_OBSERVATION_BBOX,
        }
    with np.load(reference_path, allow_pickle=False) as archive:
        reference_checks = {
            "reference_seed_2": int(archive["reference_seed"]) == 2,
            "reference_power_190_W": float(archive["reference_power_W"])
            == 190.0,
            "reference_velocity_700_mm_per_s": float(
                archive["fixed_velocity_mm_per_s"]
            )
            == 700.0,
            "reference_boundary_shape": tuple(archive["reference_boundary"].shape)
            == (101, 499),
        }
    checks = {**target_checks, **reference_checks}
    if target_power.shape != (134,) or not all(checks.values()):
        raise RuntimeError(f"mapping diagnostic preflight failed: {checks}")
    visible_gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible_gpu != case["physical_gpu"]:
        raise RuntimeError(
            f"case {arguments.case} requires physical GPU {case['physical_gpu']}, "
            f"found CUDA_VISIBLE_DEVICES={visible_gpu!r}"
        )

    parameters = controller.initialize_mlp_parameters()
    tau_active = controller.normalized_time_grid(134, midpoint=True)
    curves = controller.control_curves(parameters, tau_active, tau_active)
    raw = np.asarray(curves["raw_active"], dtype=np.float32)
    power = np.asarray(curves["P_active"], dtype=np.float32)
    front = float(np.mean(power[:67]))
    back = float(np.mean(power[67:]))
    if (
        raw.shape != (134,)
        or power.shape != (134,)
        or not np.all(np.isfinite(raw))
        or not np.all(np.isfinite(power))
        or np.min(power) < 0.0
    ):
        raise RuntimeError("initial Mozaffar control is invalid")
    if case["mapping"] == "bounded_tanh" and np.max(power) > 700.0:
        raise RuntimeError("bounded-tanh initial power exceeded 700 W")

    payload = {
        "event": "mozaffar_mapping_lr_preflight",
        "case": arguments.case,
        "alpha": ALPHA,
        "nn_seed": NN_SEED,
        "source_commit": str(arguments.source_commit),
        "CUDA_VISIBLE_DEVICES": visible_gpu,
        "mapping": case["mapping"],
        "Adam_learning_rate": case["learning_rate"],
        "updates": N_UPDATES,
        "terminal_state": "u5 forward-only",
        "target_archive": str(target_path),
        "reference_archive": str(reference_path),
        "native_normalizers": str(normalizer_path),
        "normalizer_values": {
            "S0": float(normalizers[0]),
            "C0": float(normalizers[1]),
        },
        "candidate_tesr": str(Path(arguments.initial_tesr).expanduser().resolve()),
        "candidate_seed": 2,
        "vgg_preprocessing": VGG_PREPROCESSING,
        "backward_kind": "time_only",
        "exact_event_time_ad": True,
        "local_fire_st": False,
        "precision": "global FP32",
        "remat": {
            "mode": "three_level",
            "inner_steps": 32,
            "chunks_per_block": 64,
        },
        "u0_network": {
            "raw_min": float(np.min(raw)),
            "raw_mean": float(np.mean(raw)),
            "raw_max": float(np.max(raw)),
            "P_min": float(np.min(power)),
            "P_mean": float(np.mean(power)),
            "P_max": float(np.max(power)),
            "P_std": float(np.std(power)),
            "P_peak_to_peak": float(np.ptp(power)),
            "P_front_mean": front,
            "P_back_mean": back,
            "P_front_minus_back": front - back,
            "raw_negative_bin_count": int(np.count_nonzero(raw < 0.0)),
            "P_zero_bin_count": int(np.count_nonzero(power == 0.0)),
        },
    }
    print(json.dumps(payload), flush=True)
    return payload


def run(arguments):
    common.configure_global_fp32()
    from src.pf.tasks.stochastic_gradient import (
        mozaffar_time_control_0_700_2um as mozaffar_controller,
    )

    case = CASE_CONFIGS[arguments.case]
    values = native_normalizers.load_native_normalizers(
        arguments.native_normalizers
    )
    controller = mozaffar_controller.make_controller(
        ALPHA, mapping=case["mapping"]
    )
    preflight(arguments, controller, values)
    common.N_UPDATES = N_UPDATES
    return common.run(
        arguments.initial_tesr,
        arguments.output_dir,
        target_archive=arguments.target_archive,
        reference_archive=arguments.reference_archive,
        learning_rate=case["learning_rate"],
        backward_kind="time_only",
        remat_mode="three_level",
        remat_chunk_steps=320,
        remat_inner_steps=32,
        remat_chunks_per_block=64,
        controller_module=controller,
        vgg_preprocessing=VGG_PREPROCESSING,
        vgg_normalizers=values,
        target_process_description=(
            "P(tau)=500 W for tau<0.5, 100 W otherwise; v=700 mm/s"
        ),
        normalizer_source_description=(
            "Native VGG: seed1 500-to-100 W Target and retained seed2 "
            "scalar 190 W / 700 mm/s reference morphology"
        ),
        retain_morphology_states=False,
    )


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
