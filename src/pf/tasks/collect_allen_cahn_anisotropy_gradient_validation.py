"""Collect no-nucleation Allen-Cahn sensitivities and central differences."""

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

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.allen_cahn import allen_cahn_step, make_allen_cahn_rhs
from src.pf.config import ModelParameters


DEFAULT_OUTPUT_DIR = (
    ROOT
    / "figures/icces_figs/allen_cahn_anisotropy_gradient_validation/data"
)
PARAMETER_NAMES = ("m_g", "kappa_g")
DEFAULT_PARAMETER_VALUES = (2.4e-4, 2.77e-9)
DEFAULT_DELTAS = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05)
MINIMUM_NORM = 1e-12
FORWARD_RTOL = 1e-6
FORWARD_ATOL = 1e-6
CSV_FIELDS = (
    "delta_log",
    "parameter",
    "parameter_index",
    "m_g",
    "kappa_g",
    "active_cell_count",
    "active_component_count",
    "dot_product",
    "ad_norm",
    "fd_norm",
    "difference_norm",
    "cosine_similarity",
    "norm_ratio",
    "relative_l2",
    "metric_status",
    "base_forward_max_abs",
    "base_forward_relative_l2",
    "ad_elapsed_seconds",
    "fd_elapsed_seconds",
)
HASH_PATHS = (
    "src/pf/tasks/collect_allen_cahn_anisotropy_gradient_validation.py",
    "src/checkpoint.py",
    "src/pf/allen_cahn.py",
    "src/pf/anisotropy.py",
    "src/pf/calibration/ambbench_case0.py",
    "data/neper/full1/raster.tesr",
)


def parameters_from_log_offsets(
    offsets,
    base_values=DEFAULT_PARAMETER_VALUES,
):
    """Map dimensionless log offsets to m_g and kappa_g."""
    values = jnp.asarray(base_values) * jnp.exp(jnp.asarray(offsets))
    return ModelParameters(m_g=values[0], kappa_g=values[1])


def expected_row_count(
    deltas=DEFAULT_DELTAS,
    parameters=PARAMETER_NAMES,
):
    return len(deltas) * len(parameters)


def finite_difference_tangent(
    final_eta,
    offsets,
    parameter_index,
    delta,
):
    """Evaluate a centered finite difference of the no-nucleation solver."""
    perturbation = jnp.zeros_like(offsets).at[parameter_index].set(delta)
    eta_minus = final_eta(offsets - perturbation)
    eta_plus = final_eta(offsets + perturbation)
    return (eta_plus - eta_minus) / (2.0 * delta)


def make_allen_cahn_simulator(temperature_at_step, n_steps, config, chunk):
    """Build an Allen-Cahn + anisotropy solver with no nucleation calls."""
    from src.checkpoint import remat_scan

    n_steps = int(n_steps)
    chunk = int(chunk)
    rhs = make_allen_cahn_rhs(config)

    def simulate(initial_eta, process_inputs, parameters):
        temperature_initial = jnp.reshape(
            temperature_at_step(0, process_inputs), (-1,)
        )
        if initial_eta.shape[0] != temperature_initial.shape[0]:
            raise ValueError(
                "initial_eta and initial temperature must have the same cell count"
            )
        carry = (initial_eta, temperature_initial)

        def step_fn(current, step_id):
            eta, temperature_previous = current
            eta_next = allen_cahn_step(
                eta,
                temperature_previous,
                parameters,
                config,
                rhs=rhs,
            )
            temperature_next = jnp.reshape(
                temperature_at_step(step_id + 1, process_inputs), (-1,)
            )
            return eta_next, temperature_next

        final_eta, _ = remat_scan(step_fn, carry, n_steps, chunk)
        return final_eta

    return simulate


def thermal_active_mask(
    temperature_at_step,
    process_inputs,
    n_steps,
    temperature_threshold,
):
    """Return cells whose prescribed temperature reaches the model threshold."""
    initial = jnp.reshape(temperature_at_step(0, process_inputs), (-1,))
    active = initial >= temperature_threshold

    def step_fn(mask, step_id):
        temperature = jnp.reshape(
            temperature_at_step(step_id + 1, process_inputs), (-1,)
        )
        return mask | (temperature >= temperature_threshold), None

    active, _ = jax.lax.scan(
        step_fn,
        active,
        jnp.arange(int(n_steps), dtype=jnp.int32),
    )
    return active


def _metric_status(ad_norm, fd_norm, minimum_norm=MINIMUM_NORM):
    ad_zero = ad_norm < minimum_norm
    fd_zero = fd_norm < minimum_norm
    if ad_zero and fd_zero:
        return "both_zero"
    if ad_zero:
        return "ad_zero"
    if fd_zero:
        return "fd_zero"
    return "ok"


def metrics_from_reductions(
    dot_product,
    ad_squared_norm,
    fd_squared_norm,
    difference_squared_norm,
    minimum_norm=MINIMUM_NORM,
):
    ad_norm = float(np.sqrt(max(float(ad_squared_norm), 0.0)))
    fd_norm = float(np.sqrt(max(float(fd_squared_norm), 0.0)))
    difference_norm = float(
        np.sqrt(max(float(difference_squared_norm), 0.0))
    )
    status = _metric_status(ad_norm, fd_norm, minimum_norm)
    cosine = None
    norm_ratio = None
    relative_l2 = None
    if status == "ok":
        cosine = float(dot_product) / (ad_norm * fd_norm)
        cosine = float(np.clip(cosine, -1.0, 1.0))
        norm_ratio = ad_norm / fd_norm
        relative_l2 = difference_norm / fd_norm
    elif status == "ad_zero" and fd_norm >= minimum_norm:
        norm_ratio = 0.0
        relative_l2 = difference_norm / fd_norm
    return {
        "dot_product": float(dot_product),
        "ad_norm": ad_norm,
        "fd_norm": fd_norm,
        "difference_norm": difference_norm,
        "cosine_similarity": cosine,
        "norm_ratio": norm_ratio,
        "relative_l2": relative_l2,
        "metric_status": status,
    }


def tangent_reductions(ad_tangent, fd_tangent, active_mask):
    """Reduce two eta sensitivity fields on the fixed thermal active mask."""
    mask = jnp.reshape(active_mask, (-1, 1)).astype(ad_tangent.dtype)
    ad_active = ad_tangent * mask
    fd_active = fd_tangent * mask
    difference = ad_active - fd_active
    return (
        jnp.sum(ad_active * fd_active),
        jnp.sum(ad_active**2),
        jnp.sum(fd_active**2),
        jnp.sum(difference**2),
    )


def _forward_consistency(jvp_primal, direct_primal):
    difference = jvp_primal - direct_primal
    max_abs, difference_squared, direct_squared, direct_max = jax.device_get(
        (
            jnp.max(jnp.abs(difference)),
            jnp.sum(difference**2),
            jnp.sum(direct_primal**2),
            jnp.max(jnp.abs(direct_primal)),
        )
    )
    difference_norm = float(np.sqrt(max(float(difference_squared), 0.0)))
    direct_norm = float(np.sqrt(max(float(direct_squared), 0.0)))
    relative_l2 = (
        difference_norm / direct_norm if direct_norm > 0.0 else difference_norm
    )
    consistent = float(max_abs) <= FORWARD_ATOL + FORWARD_RTOL * float(direct_max)
    return consistent, float(max_abs), relative_l2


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
        return {"repository_available": False}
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
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "jax": jax.__version__,
        "numpy": np.__version__,
        "jax_devices": [str(device) for device in jax.devices()],
    }


def _write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _optional(value):
    return "" if value is None else value


def run(namespace):
    from src.pf.calibration.ambbench_case0 import build_case0_problem

    output_dir = namespace.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "source_data.csv"
    metadata_path = output_dir / "metadata.json"
    mask_path = output_dir / "active_mask.npz"
    partial_path = output_dir / "source_data.partial.csv"
    existing = [
        path
        for path in (csv_path, metadata_path, mask_path, partial_path)
        if path.exists()
    ]
    if existing and not namespace.overwrite:
        names = ", ".join(str(path) for path in existing)
        raise SystemExit(f"output exists: {names}; pass --overwrite to replace it")
    for path in existing:
        path.unlink()

    deltas = tuple(float(delta) for delta in namespace.deltas)
    if any(delta <= 0.0 for delta in deltas):
        raise ValueError("all finite-difference deltas must be positive")
    if namespace.n_steps <= 0 or namespace.chunk <= 0:
        raise ValueError("n_steps and chunk must be positive")
    if namespace.n_steps % namespace.chunk != 0:
        raise ValueError("n_steps must be divisible by chunk")

    problem = build_case0_problem(namespace.n_steps, namespace.chunk)
    simulate = make_allen_cahn_simulator(
        problem["temperature_at_step"],
        namespace.n_steps,
        problem["config"],
        namespace.chunk,
    )
    initial_eta = problem["initial_eta"]
    process_inputs = problem["thermal_parameters"]
    config = problem["config"]
    if float(config.anisotropy_epsilon) != 1.0:
        raise ValueError("this diagnostic requires anisotropy_epsilon=1.0")

    active_mask = jax.jit(
        lambda: thermal_active_mask(
            problem["temperature_at_step"],
            process_inputs,
            namespace.n_steps,
            config.material.melting_temperature,
        )
    )()
    active_mask.block_until_ready()
    active_mask_host = np.asarray(active_mask, dtype=bool)
    active_cell_count = int(active_mask_host.sum())
    if active_cell_count == 0:
        raise ValueError("temperature-defined active mask is empty")
    np.savez_compressed(
        mask_path,
        active_mask=active_mask_host.reshape(config.grid_shape),
        temperature_threshold=np.asarray(
            config.material.melting_temperature, dtype=np.float32
        ),
    )

    def final_eta(offsets):
        return simulate(
            initial_eta,
            process_inputs,
            parameters_from_log_offsets(offsets),
        )

    def ad_jvp(offsets, tangent):
        return jax.jvp(final_eta, (offsets,), (tangent,))

    final_eta_jit = jax.jit(final_eta)
    ad_jvp_jit = jax.jit(ad_jvp)
    reductions_jit = jax.jit(tangent_reductions)
    zero = jnp.zeros((len(PARAMETER_NAMES),), dtype=jnp.float32)
    basis_vectors = jnp.eye(len(PARAMETER_NAMES), dtype=jnp.float32)
    parameter_values = np.asarray(DEFAULT_PARAMETER_VALUES, dtype=np.float32)
    direct_base = final_eta_jit(zero)
    direct_base.block_until_ready()
    rows = []
    start = time.time()
    base_consistency = None

    for parameter_index, parameter in enumerate(PARAMETER_NAMES):
        ad_start = time.time()
        ad_base, ad_tangent = ad_jvp_jit(
            zero,
            basis_vectors[parameter_index],
        )
        jax.block_until_ready((ad_base, ad_tangent))
        ad_elapsed = time.time() - ad_start
        if base_consistency is None:
            base_consistency = _forward_consistency(ad_base, direct_base)
            if not base_consistency[0]:
                raise ValueError(
                    "JVP primal and direct no-nucleation forward differ: "
                    f"max_abs={base_consistency[1]:.8g}, "
                    f"relative_l2={base_consistency[2]:.8g}"
                )

        for delta in deltas:
            fd_start = time.time()
            fd_tangent = finite_difference_tangent(
                final_eta_jit,
                zero,
                parameter_index,
                delta,
            )
            reductions = reductions_jit(ad_tangent, fd_tangent, active_mask)
            jax.block_until_ready(reductions)
            fd_elapsed = time.time() - fd_start
            metrics = metrics_from_reductions(
                *(float(value) for value in jax.device_get(reductions))
            )
            row = {
                "delta_log": delta,
                "parameter": parameter,
                "parameter_index": parameter_index,
                "m_g": float(parameter_values[0]),
                "kappa_g": float(parameter_values[1]),
                "active_cell_count": active_cell_count,
                "active_component_count": (
                    active_cell_count * config.num_orientations
                ),
                "base_forward_max_abs": base_consistency[1],
                "base_forward_relative_l2": base_consistency[2],
                "ad_elapsed_seconds": ad_elapsed,
                "fd_elapsed_seconds": fd_elapsed,
                **{
                    name: _optional(value)
                    for name, value in metrics.items()
                },
            }
            rows.append(row)
            _write_csv(partial_path, rows)
            print(json.dumps(row, sort_keys=True), flush=True)

    expected_rows = expected_row_count(deltas)
    if len(rows) != expected_rows:
        raise ValueError(f"expected {expected_rows} rows, collected {len(rows)}")
    required_finite = (
        "dot_product",
        "ad_norm",
        "fd_norm",
        "difference_norm",
        "base_forward_max_abs",
        "base_forward_relative_l2",
    )
    if not all(
        np.isfinite(float(row[name])) for row in rows for name in required_finite
    ):
        raise ValueError("source data contain non-finite required values")
    partial_path.replace(csv_path)

    hashes = {}
    for relative in HASH_PATHS:
        path = ROOT / relative
        if path.exists():
            hashes[relative] = _sha256(path)
    status_counts = {
        status: sum(row["metric_status"] == status for row in rows)
        for status in ("ok", "ad_zero", "fd_zero", "both_zero")
    }
    metadata = {
        "schema_version": 1,
        "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "comparison": {
            "name": "allen_cahn_anisotropy_state_sensitivity",
            "scalar_loss": None,
            "image_readout": None,
            "ad_derivative": "jax.jvp of final eta",
            "fd_definition": "centered finite difference of the identical solver",
            "nucleation_enabled": False,
            "active_mask": (
                "cell is active iff max temperature over steps 0..n_steps "
                ">= material.melting_temperature"
            ),
            "minimum_norm": MINIMUM_NORM,
            "forward_consistency_rtol": FORWARD_RTOL,
            "forward_consistency_atol": FORWARD_ATOL,
            "formulas": {
                "coordinates": "u_i = log(theta_i / theta_i_default)",
                "cosine_similarity": "dot(J_AD, J_FD) / (norm(J_AD) norm(J_FD))",
                "norm_ratio": "norm(J_AD) / norm(J_FD)",
                "relative_l2": "norm(J_AD - J_FD) / norm(J_FD)",
            },
        },
        "model": {
            "case": "AM-Bench case 0",
            "components": ["Allen-Cahn", "grain-boundary anisotropy"],
            "nucleation": "disabled",
            "grid_shape": list(config.grid_shape),
            "num_orientations": config.num_orientations,
            "n_steps": namespace.n_steps,
            "chunk": namespace.chunk,
            "parameters": dict(zip(PARAMETER_NAMES, DEFAULT_PARAMETER_VALUES)),
            "anisotropy_epsilon": config.anisotropy_epsilon,
            "active_temperature_threshold": config.material.melting_temperature,
            "active_cell_count": active_cell_count,
        },
        "sampling": {
            "deltas_log": list(deltas),
            "parameter_names": list(PARAMETER_NAMES),
            "deterministic": True,
            "expected_rows": expected_rows,
            "actual_rows": len(rows),
            "status_counts": status_counts,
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
            "sha256": hashes,
            "source_data_sha256": _sha256(csv_path),
            "active_mask_sha256": _sha256(mask_path),
        },
        "columns": list(CSV_FIELDS),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(f"saved {csv_path}", flush=True)
    print(f"saved {metadata_path}", flush=True)
    print(f"saved {mask_path}", flush=True)
    return metadata


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--deltas", type=float, nargs="+", default=DEFAULT_DELTAS)
    parser.add_argument("--n-steps", type=int, default=7500)
    parser.add_argument("--chunk", type=int, default=75)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
