"""Explicit input paths and atomic, dtype-preserving result files."""
import csv
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

import numpy as np


def read_npz(path):
    with np.load(Path(path), allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def save_npz(path, **arrays):
    path = Path(path)
    temporary = path.with_suffix(".partial")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def json_value(value):
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(json_value(value), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_csv(path, rows):
    if rows:
        with Path(path).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_inputs(root):
    """Check only prepared input files, before importing a GPU backend."""
    root = Path(root).resolve()
    manifest = root / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"Prepared inputs require {manifest}")
    records = json.loads(manifest.read_text())["files"]
    for relative, expected in records.items():
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"Missing frozen input: {path}")
        if sha256(path) != expected["sha256"]:
            raise ValueError(f"Frozen input checksum differs: {path}")
    return records


def runtime_metadata(packages):
    import jax
    return dict(python=platform.python_version(),
                versions={name: importlib.metadata.version(name) for name in packages},
                devices=[str(device) for device in jax.devices()],
                x64=bool(jax.config.x64_enabled))


def require_fp32(*, gpu=False):
    import jax
    if jax.config.x64_enabled:
        raise RuntimeError("Paper runs require JAX_ENABLE_X64=0 before Python starts")
    if gpu and not any(device.platform == "gpu" for device in jax.devices()):
        raise RuntimeError("Full phase-field experiments require the Linux NVIDIA GPU environment. "
                           "Use the CPU environment for bounded migration checks and plotting.")


def load_bank(arrays):
    import jax.numpy as jnp
    from diffpf.common.model import CompactSphereBank
    return CompactSphereBank(**{
        name: jnp.asarray(arrays["bank_" + name])
        if name in ("site_linear_indices", "threshold_uniform", "orientations", "priority")
        else arrays["bank_" + name].item()
        for name in CompactSphereBank._fields
    })
