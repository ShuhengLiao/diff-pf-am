"""Collect source data comparing single-ST AD gradients with hard-forward FD."""

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.calibration import boundary, data_alignment
from src.pf.config import ModelParameters


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_DIR = (
    ROOT / "figures/icces_figs/st_nucleation_gradient_validation/data"
)
PARAMETER_NAMES = ("m_g", "kappa_g", "rate_scale")
PARAMETER_POINTS = {
    "baseline": {
        "values": (2.4e-4, 2.77e-9, 1.0e-3),
        "provenance": "src.pf calibration baseline",
    },
    "vgg_final": {
        "values": (
            1.5796018997207284e-3,
            4.3169870456161163e-10,
            1.6124622197821736e-3,
        ),
        "provenance": (
            "data/local_results/pf/20260717_152146_single_st_solid_relu_i500/"
            "01_cuhk100_gpu1_fixed_lambda400/reports/calibration.json:final"
        ),
    },
    "agi_best_i287": {
        "values": (
            3.637876361608505e-4,
            9.87455117673619e-10,
            1.7323039937764406e-3,
        ),
        "provenance": (
            "data/local_results/pf/20260718_145945_agi_single_section_i500/"
            "01_cuhk100_gpu1_lambda400/reports/calibration.json:best_i287"
        ),
    },
}
DEFAULT_POINTS = tuple(PARAMETER_POINTS)
DEFAULT_SEEDS = (0, 1, 2, 3, 4)
DEFAULT_DELTAS = (0.01, 0.02, 0.05)
BOUNDARY_BETA = 100.0
SOLID_MASK_TAU = 2.5e-4
CSV_FIELDS = (
    "point",
    "seed",
    "delta_log",
    "parameter",
    "parameter_index",
    "m_g",
    "kappa_g",
    "rate_scale",
    "base_loss",
    "minus_loss",
    "plus_loss",
    "ad_gradient",
    "fd_gradient",
    "ad_sign",
    "fd_sign",
    "sign_agree",
    "ad_vector_norm",
    "fd_vector_norm",
    "cosine_similarity",
    "soft_boundary_density",
    "hard_nucleus_fraction",
    "soft_nucleus_fraction",
    "melted_fraction",
    "ad_elapsed_seconds",
    "fd_elapsed_seconds",
)
HASH_PATHS = (
    "src/pf/tasks/collect_st_nucleation_gradient_validation.py",
    "src/pf/solver.py",
    "src/pf/allen_cahn.py",
    "src/pf/nucleation/common.py",
    "src/pf/nucleation/hard.py",
    "src/pf/nucleation/soft.py",
    "src/pf/nucleation/straight_through.py",
    "src/pf/calibration/ambbench_case0.py",
    "src/pf/calibration/boundary.py",
    "src/pf/calibration/data_alignment.py",
    "src/pf/calibration/vgg_bridge.py",
    "data/neper/full1/raster.tesr",
    "data/ambench/grain/gb.npy",
    "data/ambench/melt_pool/exp0.npy",
)


def parameters_from_log_offsets(point_values, offsets):
    """Map dimensionless log-physical offsets to the three model parameters."""
    values = jnp.asarray(point_values) * jnp.exp(jnp.asarray(offsets))
    return ModelParameters(
        m_g=values[0],
        kappa_g=values[1],
        rate_scale=values[2],
    )


def central_offsets(parameter_index, delta, size=3, dtype=np.float32):
    offset = np.zeros((size,), dtype=dtype)
    offset[parameter_index] = delta
    return -offset, offset


def cosine_similarity(left, right, minimum_norm=1e-12):
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm < minimum_norm or right_norm < minimum_norm:
        return None, left_norm, right_norm
    return float(np.dot(left, right) / (left_norm * right_norm)), left_norm, right_norm


def _sign(value):
    return int(np.sign(float(value)))


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_metadata():
    probe = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0:
        return {
            "repository_available": False,
            "commit": os.environ.get("SOURCE_GIT_COMMIT"),
            "dirty": os.environ.get("SOURCE_GIT_DIRTY") == "true",
            "status_short": None,
            "tracked_diff_sha256": os.environ.get("SOURCE_TRACKED_DIFF_SHA256"),
        }
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--short"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    diff = subprocess.run(
        ["git", "diff", "--binary", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    ).stdout
    return {
        "repository_available": True,
        "commit": commit,
        "dirty": bool(status),
        "status_short": status,
        "tracked_diff_sha256": hashlib.sha256(diff).hexdigest(),
    }


def _software_metadata():
    import torch
    import torchvision

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "jax": jax.__version__,
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "jax_devices": [str(device) for device in jax.devices()],
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "torch_cuda_device": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        ),
    }


def _write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _finite_row(row):
    numeric = (
        "m_g",
        "kappa_g",
        "rate_scale",
        "base_loss",
        "minus_loss",
        "plus_loss",
        "ad_gradient",
        "fd_gradient",
        "ad_vector_norm",
        "fd_vector_norm",
    )
    return all(np.isfinite(float(row[name])) for name in numeric)


def run(namespace):
    from src.pf.calibration import vgg_bridge
    from src.pf.calibration.ambbench_case0 import build_case0_problem

    output_dir = namespace.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "source_data.csv"
    metadata_path = output_dir / "metadata.json"
    partial_path = output_dir / "source_data.partial.csv"
    existing = [path for path in (csv_path, metadata_path, partial_path) if path.exists()]
    if existing and not namespace.overwrite:
        names = ", ".join(str(path) for path in existing)
        raise SystemExit(f"output exists: {names}; pass --overwrite to replace it")
    for path in existing:
        path.unlink()

    points = tuple(namespace.points)
    seeds = tuple(int(seed) for seed in namespace.seeds)
    deltas = tuple(float(delta) for delta in namespace.deltas)
    if any(delta <= 0.0 for delta in deltas):
        raise ValueError("all finite-difference deltas must be positive")
    if namespace.n_steps <= 0 or namespace.chunk <= 0:
        raise ValueError("n_steps and chunk must be positive")
    if namespace.n_steps % namespace.chunk != 0:
        raise ValueError("n_steps must be divisible by chunk")

    vgg_bridge.configure(
        device=namespace.vgg_device,
        bbox=tuple(namespace.bbox),
        image_size=namespace.image_size,
        style_layers=("conv2_1", "conv3_1"),
        content_layers=("conv5_2",),
        style_weight=1.0,
        content_weight=0.05,
        use_feature_mask=True,
    )
    target = vgg_bridge.target_metadata()
    problem = build_case0_problem(namespace.n_steps, namespace.chunk)
    simulate = problem["simulate"]
    initial_eta = problem["initial_eta"]
    thermal_parameters = problem["thermal_parameters"]
    config = problem["config"]
    boundary_shape = (*config.grid_shape, config.num_orientations)
    x_slice = config.grid_shape[2] // 2

    def soft_boundary_from_eta(eta):
        soft_map, _ = boundary.solid_only_boundary_maps_from_eta(
            eta,
            beta=BOUNDARY_BETA,
            solid_mask_tau=SOLID_MASK_TAU,
            detach_solid_mask_gradient=False,
            liquid_q_max=config.nucleation.liquid_q_max,
            x_slice=x_slice,
            shape=boundary_shape,
            boundary_renderer=boundary.TWO_SIDED_RENDERER,
        )
        return soft_map

    def state_from_offsets(offsets, point_values, key):
        return simulate(
            initial_eta,
            thermal_parameters,
            parameters_from_log_offsets(point_values, offsets),
            key,
        )

    def objective_with_aux(offsets, point_values, key):
        final_state = state_from_offsets(offsets, point_values, key)
        soft_map = soft_boundary_from_eta(final_state.eta)
        hard_nucleus_fraction = final_state.hard.nucleus_any.mean()
        melted_fraction = final_state.hard.melted_any.mean()
        return vgg_bridge.vgg_feature_loss(soft_map), {
            "soft_boundary_density": soft_map.mean(),
            "hard_nucleus_fraction": hard_nucleus_fraction,
            "soft_nucleus_fraction": final_state.soft.nucleus_occupancy.mean(),
            "melted_fraction": melted_fraction,
        }

    def forward_loss(offsets, point_values, key):
        final_state = state_from_offsets(offsets, point_values, key)
        return vgg_bridge.jax_forward_loss_only(
            soft_boundary_from_eta(final_state.eta)
        )

    value_and_grad = jax.jit(
        jax.value_and_grad(objective_with_aux, argnums=0, has_aux=True)
    )
    forward_loss_jit = jax.jit(forward_loss)
    zero = jnp.zeros((3,), dtype=jnp.float32)
    rows = []
    start = time.time()
    for point_name in points:
        point_values_host = np.asarray(
            PARAMETER_POINTS[point_name]["values"], dtype=np.float32
        )
        point_values = jnp.asarray(point_values_host)
        for seed in seeds:
            key = jax.random.PRNGKey(seed)
            ad_start = time.time()
            (base_loss_ad, aux), ad_gradient = value_and_grad(
                zero, point_values, key
            )
            jax.block_until_ready((base_loss_ad, aux, ad_gradient))
            ad_elapsed = time.time() - ad_start
            base_loss = forward_loss_jit(zero, point_values, key)
            jax.block_until_ready(base_loss)
            if not np.isclose(
                float(base_loss_ad), float(base_loss), rtol=1e-6, atol=1e-5
            ):
                raise ValueError(
                    "custom-VJP and forward-only VGG losses differ at "
                    f"point={point_name}, seed={seed}: "
                    f"{float(base_loss_ad)} vs {float(base_loss)}"
                )
            ad_host = np.asarray(ad_gradient, dtype=np.float64)
            if not np.all(np.isfinite(ad_host)):
                raise ValueError(
                    f"non-finite AD gradient at point={point_name}, seed={seed}"
                )

            for delta in deltas:
                fd_start = time.time()
                samples = []
                fd_gradient = np.empty((3,), dtype=np.float64)
                for parameter_index in range(3):
                    minus_offset, plus_offset = central_offsets(
                        parameter_index, delta
                    )
                    minus_loss = forward_loss_jit(
                        jnp.asarray(minus_offset), point_values, key
                    )
                    plus_loss = forward_loss_jit(
                        jnp.asarray(plus_offset), point_values, key
                    )
                    jax.block_until_ready((minus_loss, plus_loss))
                    minus_value = float(minus_loss)
                    plus_value = float(plus_loss)
                    fd_gradient[parameter_index] = (
                        plus_value - minus_value
                    ) / (2.0 * delta)
                    samples.append((minus_value, plus_value))
                fd_elapsed = time.time() - fd_start
                cosine, ad_norm, fd_norm = cosine_similarity(
                    ad_host, fd_gradient
                )
                for parameter_index, parameter in enumerate(PARAMETER_NAMES):
                    ad_value = float(ad_host[parameter_index])
                    fd_value = float(fd_gradient[parameter_index])
                    ad_sign = _sign(ad_value)
                    fd_sign = _sign(fd_value)
                    minus_value, plus_value = samples[parameter_index]
                    rows.append(
                        {
                            "point": point_name,
                            "seed": seed,
                            "delta_log": delta,
                            "parameter": parameter,
                            "parameter_index": parameter_index,
                            "m_g": float(point_values_host[0]),
                            "kappa_g": float(point_values_host[1]),
                            "rate_scale": float(point_values_host[2]),
                            "base_loss": float(base_loss),
                            "minus_loss": minus_value,
                            "plus_loss": plus_value,
                            "ad_gradient": ad_value,
                            "fd_gradient": fd_value,
                            "ad_sign": ad_sign,
                            "fd_sign": fd_sign,
                            "sign_agree": int(ad_sign == fd_sign),
                            "ad_vector_norm": ad_norm,
                            "fd_vector_norm": fd_norm,
                            "cosine_similarity": "" if cosine is None else cosine,
                            "soft_boundary_density": float(
                                aux["soft_boundary_density"]
                            ),
                            "hard_nucleus_fraction": float(
                                aux["hard_nucleus_fraction"]
                            ),
                            "soft_nucleus_fraction": float(
                                aux["soft_nucleus_fraction"]
                            ),
                            "melted_fraction": float(aux["melted_fraction"]),
                            "ad_elapsed_seconds": ad_elapsed,
                            "fd_elapsed_seconds": fd_elapsed,
                        }
                    )
                _write_csv(partial_path, rows)
                print(
                    json.dumps(
                        {
                            "point": point_name,
                            "seed": seed,
                            "delta_log": delta,
                            "base_loss": float(base_loss),
                            "ad_gradient": ad_host.tolist(),
                            "fd_gradient": fd_gradient.tolist(),
                            "cosine_similarity": cosine,
                            "elapsed_seconds": time.time() - start,
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )

    expected_rows = len(points) * len(seeds) * len(deltas) * len(PARAMETER_NAMES)
    if len(rows) != expected_rows:
        raise ValueError(f"expected {expected_rows} rows, collected {len(rows)}")
    if not all(_finite_row(row) for row in rows):
        raise ValueError("source data contain non-finite required values")
    partial_path.replace(csv_path)

    hash_paths = {}
    for relative in HASH_PATHS:
        path = ROOT / relative
        if path.exists():
            hash_paths[relative] = _sha256(path)
    metadata = {
        "schema_version": 1,
        "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "objective": {
            "name": "masked_soft_boundary_vgg_loss",
            "nucleation_forward": "hard",
            "nucleation_backward": "soft_st",
            "image_st": False,
            "rate_penalty": False,
            "x_slice": x_slice,
            "boundary_beta": BOUNDARY_BETA,
            "solid_only": True,
            "solid_mask_tau": SOLID_MASK_TAU,
            "detach_solid_mask_gradient": False,
            "boundary_renderer": boundary.TWO_SIDED_RENDERER,
            "liquid_q_max": config.nucleation.liquid_q_max,
            **vgg_bridge.config_metadata(),
            "bbox": list(namespace.bbox),
            "target_shape": list(target["real_roi_np"].shape),
            "target_mask_count": int(np.asarray(target["mask_roi_np"]).sum()),
        },
        "model": {
            "case": "AM-Bench case 0",
            "grid_shape": list(config.grid_shape),
            "num_orientations": config.num_orientations,
            "n_steps": namespace.n_steps,
            "chunk": namespace.chunk,
            "gradient_coordinates": (
                "u_i = log(theta_i / theta_i_at_parameter_point)"
            ),
            "parameter_names": list(PARAMETER_NAMES),
        },
        "sampling": {
            "points": {
                name: PARAMETER_POINTS[name] for name in points
            },
            "seeds": list(seeds),
            "deltas_log": list(deltas),
            "common_random_numbers": (
                "the identical jax.random.PRNGKey(seed) is reused for base, "
                "minus, and plus evaluations"
            ),
            "finite_difference": "central",
            "minimum_cosine_norm": 1e-12,
            "expected_rows": expected_rows,
            "actual_rows": len(rows),
            "cosine_na_count": sum(
                row["cosine_similarity"] == "" for row in rows
            ) // len(PARAMETER_NAMES),
        },
        "runtime": {
            "command": [sys.executable, *sys.argv],
            "working_directory": str(Path.cwd()),
            "elapsed_seconds": time.time() - start,
            "environment": {
                name: os.environ.get(name)
                for name in (
                    "CUDA_VISIBLE_DEVICES",
                    "XLA_PYTHON_CLIENT_PREALLOCATE",
                    "XLA_PYTHON_CLIENT_MEM_FRACTION",
                    "TF_GPU_ALLOCATOR",
                )
            },
            **_software_metadata(),
        },
        "provenance": {
            "git": _git_metadata(),
            "sha256": hash_paths,
            "source_data_sha256": _sha256(csv_path),
        },
        "columns": list(CSV_FIELDS),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(f"saved {csv_path}", flush=True)
    print(f"saved {metadata_path}", flush=True)
    return metadata


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--points", nargs="+", choices=tuple(PARAMETER_POINTS), default=DEFAULT_POINTS
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--deltas", type=float, nargs="+", default=DEFAULT_DELTAS)
    parser.add_argument("--n-steps", type=int, default=7500)
    parser.add_argument("--chunk", type=int, default=75)
    parser.add_argument("--bbox", type=int, nargs=4, default=data_alignment.DEFAULT_BBOX)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument(
        "--vgg-device", choices=("cpu", "cuda", "mps", "auto"), default="cuda"
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
