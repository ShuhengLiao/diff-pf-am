"""Prepare Native-VGG normalizers for the retained 500-to-100 W Target."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


PREPROCESSING = "native"
NATIVE_BOUNDARY_SHAPE = (101, 499)
FIXED_BBOX = (0, 50, 4, 253)
TARGET_HIGH_W = 500.0
TARGET_LOW_W = 100.0


def _require_fields(archive, required, label):
    missing = [name for name in required if name not in archive.files]
    if missing:
        raise RuntimeError(f"{label} is missing fields {missing}")


def load_native_normalizers(path):
    with np.load(Path(path), allow_pickle=False) as archive:
        _require_fields(
            archive,
            (
                "schema_version",
                "preprocessing",
                "boundary_shape",
                "S0",
                "C0",
                "target_seed",
                "target_high_power_W",
                "target_low_power_W",
                "reference_seed",
                "reference_power_W",
                "fixed_velocity_mm_per_s",
                "fixed_observation_bbox",
            ),
            "Native-VGG normalizer archive",
        )
        values = np.asarray((archive["S0"], archive["C0"]), dtype=np.float64)
        checks = {
            "schema_version": int(archive["schema_version"]) == 1,
            "preprocessing": str(archive["preprocessing"]) == PREPROCESSING,
            "boundary_shape": tuple(int(v) for v in archive["boundary_shape"])
            == NATIVE_BOUNDARY_SHAPE,
            "normalizers": bool(
                values.shape == (2,)
                and np.all(np.isfinite(values))
                and np.all(values > 0.0)
            ),
            "target_seed": int(archive["target_seed"]) == 1,
            "target_power": (
                float(archive["target_high_power_W"]) == TARGET_HIGH_W
                and float(archive["target_low_power_W"]) == TARGET_LOW_W
            ),
            "reference_seed": int(archive["reference_seed"]) == 2,
            "reference_power": float(archive["reference_power_W"]) == 190.0,
            "velocity": float(archive["fixed_velocity_mm_per_s"]) == 700.0,
            "bbox": tuple(int(v) for v in archive["fixed_observation_bbox"])
            == FIXED_BBOX,
        }
    if not all(checks.values()):
        raise RuntimeError(f"invalid Native-VGG normalizer archive: {checks}")
    return values


def prepare(target_archive, reference_archive, output, source_commit):
    target_path = Path(target_archive).expanduser().resolve()
    reference_path = Path(reference_archive).expanduser().resolve()
    output_path = Path(output).expanduser().resolve()
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite {output_path}")

    with np.load(target_path, allow_pickle=False) as archive:
        _require_fields(
            archive,
            (
                "target_boundary",
                "target_seed",
                "target_P_active",
                "fixed_velocity_mm_per_s",
                "fixed_observation_bbox",
            ),
            "Target archive",
        )
        target_boundary = np.asarray(archive["target_boundary"], dtype=np.float32)
        target_power = np.asarray(archive["target_P_active"], dtype=np.float32)
        target_seed = int(archive["target_seed"])
        velocity = float(archive["fixed_velocity_mm_per_s"])
        bbox = tuple(int(v) for v in archive["fixed_observation_bbox"])

    with np.load(reference_path, allow_pickle=False) as archive:
        _require_fields(
            archive,
            (
                "reference_boundary",
                "reference_seed",
                "reference_power_W",
                "fixed_velocity_mm_per_s",
                "fixed_observation_bbox",
            ),
            "scalar-reference archive",
        )
        reference_boundary = np.asarray(
            archive["reference_boundary"], dtype=np.float32
        )
        reference_seed = int(archive["reference_seed"])
        reference_power = float(archive["reference_power_W"])
        reference_velocity = float(archive["fixed_velocity_mm_per_s"])
        reference_bbox = tuple(
            int(v) for v in archive["fixed_observation_bbox"]
        )

    checks = {
        "target_boundary_shape": target_boundary.shape == NATIVE_BOUNDARY_SHAPE,
        "reference_boundary_shape": (
            reference_boundary.shape == NATIVE_BOUNDARY_SHAPE
        ),
        "boundaries_finite": bool(
            np.all(np.isfinite(target_boundary))
            and np.all(np.isfinite(reference_boundary))
        ),
        "target_seed": target_seed == 1,
        "reference_seed": reference_seed == 2,
        "target_power": bool(
            target_power.shape == (134,)
            and np.array_equal(
                target_power[:67], np.full(67, TARGET_HIGH_W, np.float32)
            )
            and np.array_equal(
                target_power[67:], np.full(67, TARGET_LOW_W, np.float32)
            )
        ),
        "reference_power": reference_power == 190.0,
        "velocity": velocity == reference_velocity == 700.0,
        "bbox": bbox == reference_bbox == FIXED_BBOX,
    }
    if not all(checks.values()):
        raise RuntimeError(f"Native-VGG normalizer input contract failed: {checks}")

    from src.pf.ss316l_design.roi_vgg_design import configure_vgg_target
    from src.pf.vgg_design import vgg_bridge

    configure_vgg_target(
        target_boundary,
        device="cpu",
        vertical_flip=True,
        preprocessing=PREPROCESSING,
    )
    components = vgg_bridge.components_np(reference_boundary[None, ...])
    S0 = float(components["style"])
    C0 = float(components["content"])
    if not np.all(np.isfinite((S0, C0))) or min(S0, C0) <= 0.0:
        raise RuntimeError("Native-VGG normalizers must be positive and finite")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        schema_version=np.asarray(1, dtype=np.int32),
        preprocessing=np.asarray(PREPROCESSING),
        boundary_shape=np.asarray(NATIVE_BOUNDARY_SHAPE, dtype=np.int32),
        S0=np.asarray(S0, dtype=np.float64),
        C0=np.asarray(C0, dtype=np.float64),
        target_seed=np.asarray(target_seed, dtype=np.int32),
        target_high_power_W=np.asarray(TARGET_HIGH_W, dtype=np.float32),
        target_low_power_W=np.asarray(TARGET_LOW_W, dtype=np.float32),
        reference_seed=np.asarray(reference_seed, dtype=np.int32),
        reference_power_W=np.asarray(reference_power, dtype=np.float32),
        fixed_velocity_mm_per_s=np.asarray(velocity, dtype=np.float32),
        fixed_observation_bbox=np.asarray(bbox, dtype=np.int32),
        source_commit=np.asarray(str(source_commit)),
        target_archive=np.asarray(str(target_path)),
        reference_archive=np.asarray(str(reference_path)),
    )
    payload = {
        "event": "native_vgg_500_100_normalizers",
        "output": str(output_path),
        "preprocessing": PREPROCESSING,
        "boundary_shape": list(NATIVE_BOUNDARY_SHAPE),
        "S0": S0,
        "C0": C0,
        "checks": checks,
    }
    print(json.dumps(payload, sort_keys=True), flush=True)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-archive", required=True, type=Path)
    parser.add_argument("--reference-archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    arguments = parser.parse_args()
    prepare(
        arguments.target_archive,
        arguments.reference_archive,
        arguments.output,
        arguments.source_commit,
    )


if __name__ == "__main__":
    main()
