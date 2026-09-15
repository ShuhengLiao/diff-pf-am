"""Thin diagnostic access to the frozen SS316L production objective."""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from unittest.mock import patch

import numpy as np

SETTINGS = {
    "one_level": dict(remat_mode="one_level", remat_chunk_steps=320),
    "two_level": dict(remat_mode="two_level", remat_chunk_steps=320),
    "production": dict(remat_mode="three_level", remat_inner_steps=32,
                       remat_chunks_per_block=64),
    "small_block": dict(remat_mode="three_level", remat_inner_steps=32,
                        remat_chunks_per_block=16),
}
LABELS = {"one_level": "1 level", "two_level": "2 levels",
          "production": "3 levels\n32 × 64", "small_block": "3 levels\n32 × 16"}
WD0 = 26.730371475219727


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_csv(path, rows):
    import csv
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parser(description):
    result = argparse.ArgumentParser(description=description)
    result.add_argument("--frozen", type=Path, required=True)
    result.add_argument("--observation-module", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--gpu", type=int, default=0)
    return result


def gpu_info(gpu):
    line = subprocess.check_output([
        "nvidia-smi", f"--id={gpu}",
        "--query-gpu=uuid,name,memory.total,memory.used",
        "--format=csv,noheader,nounits"], text=True).strip().split(",")
    return dict(index=gpu, uuid=line[0].strip(), name=line[1].strip(),
                total_gb=float(line[2]) * 2**20 / 1e9,
                used_before_gb=float(line[3]) * 2**20 / 1e9)


class MemorySampler:
    """Sample device-used memory through the installed NVIDIA CLI."""
    def __init__(self, gpu):
        self.gpu = gpu
        self.peak_mib = 0.
        self.error = None

    def start(self):
        self.process = subprocess.Popen([
            "nvidia-smi", f"--id={self.gpu}", "--query-gpu=memory.used",
            "--format=csv,noheader,nounits", "--loop-ms=50"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        def read():
            try:
                for line in self.process.stdout:
                    self.peak_mib = max(self.peak_mib, float(line.strip()))
            except ValueError as error:
                self.error = error
        self.thread = threading.Thread(target=read, daemon=True)
        self.thread.start()

    def stop(self):
        self.process.terminate()
        self.process.wait()
        self.thread.join()
        if self.error or self.peak_mib <= 0:
            raise RuntimeError("GPU memory sampling failed") from self.error
        return self.peak_mib * 2**20 / 1e9


def load_production(args):
    """Load existing physics, controller, target and WD arithmetic unchanged."""
    production = args.frozen.resolve() / "production"
    sys.path.insert(0, str(production))
    os.chdir(production)
    import jax
    assert not jax.config.jax_enable_x64
    assert jax.devices()[0].platform == "gpu"
    run = importlib.import_module(
        "src.pf.tasks.stochastic_gradient.run_mirror_morphology_design_2um")
    assert Path(run.__file__).resolve().is_relative_to(production)
    spec = importlib.util.spec_from_file_location("fig2_observation", args.observation_module)
    observation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(observation)
    config = json.loads((args.frozen / "output/reports/config.json").read_text())
    assert config["production_commit"].startswith("0eae814")
    assert config["physics"] == run.reference.PHYSICS
    assert config["loss"]["formula"] == "WD_full/WD0_full"
    assert config["loss"]["WD0_full"] == WD0
    args.input_dir = args.frozen / "inputs"
    target_path = args.frozen / "mirror_target_full_domain_0_520.npz"
    target = run.mirror.read(target_path)
    observation.validate_target(target)
    visual = observation.make_visual(run, target, args.output_dir / "normalization.json")
    visual.freeze_scales(dict(wd0=WD0, density0=1.))
    visual.freeze_count = 1
    from src.pf.gaussian_nucleation.hard_v2 import backward_solver
    from src.pf.gaussian_nucleation.compact_sphere import integrator
    import torch
    metadata = dict(production_commit=config["production_commit"],
        production_path=str(production), target_path=str(target_path),
        observation_path=str(args.observation_module), physics=config["physics"],
        loss=config["loss"], controller=config["controller"],
        imports=dict(runner=run.__file__, solver=backward_solver.__file__,
                     integrator=integrator.__file__),
        versions=dict(jax=jax.__version__, torch=torch.__version__, numpy=np.__version__),
        environment={key: os.environ.get(key) for key in (
            "CUDA_VISIBLE_DEVICES", "JAX_ENABLE_X64", "XLA_PYTHON_CLIENT_PREALLOCATE",
            "XLA_PYTHON_CLIENT_MEM_FRACTION", "TF_GPU_ALLOCATOR", "OMP_NUM_THREADS")})
    return run, observation, target, visual, backward_solver, metadata


def build_experiment(args, loaded, setting="production", timing_disabled=False):
    run, observation, target, visual, solver, metadata = loaded
    import jax.numpy as jnp
    factory = solver.make_hard_v2_backward_forward
    def diagnostic_factory(problem, **kwargs):
        kwargs.update(SETTINGS[setting])
        kwargs["timing_diagnostic"] = timing_disabled
        forward = factory(problem, **kwargs)
        if not timing_disabled:
            return forward
        zero = jnp.zeros((int(problem["bank"].accepted_count),), dtype=jnp.float32)
        return lambda process, parameters: forward(process, parameters, zero)
    started = time.perf_counter()
    with patch.object(solver, "make_hard_v2_backward_forward", diagnostic_factory):
        exp = observation.build_experiment(run, args, target, visual)
    metadata["source_metadata"] = run.base._jsonable(exp["source_metadata"])
    print(json.dumps(dict(event="compiled", setting=setting,
        timing_disabled=timing_disabled, seconds=time.perf_counter()-started)), flush=True)
    return exp


def evaluate(exp, q, *, gradient=False, gpu=None):
    import jax
    import jax.numpy as jnp
    q = np.asarray(q, np.float32)
    assert q.shape == (100,) and np.isfinite(q).all()
    assert np.all((q >= 0) & (q <= 1))
    compiled = exp["gradient_compiled" if gradient else "forward_compiled"]
    device_q = jnp.asarray(q)
    sampler = MemorySampler(gpu) if gpu is not None else None
    if sampler:
        sampler.start()
    started = time.perf_counter()
    try:
        result = jax.block_until_ready(compiled(device_q))
        seconds = time.perf_counter() - started
    finally:
        peak = sampler.stop() if sampler else None
    result = jax.device_get(result)
    (loss, aux), grad = result if gradient else (result, None)
    assert bool(aux["finite"])
    for key in ("overflow_count", "invalid_time_count", "ordering_error_count"):
        assert np.all(aux[key] == 0), (key, aux[key])
    assert np.isfinite(loss) and np.isfinite(aux["eta"]).all()
    if grad is not None:
        assert grad.shape == (100,) and np.isfinite(grad).all()
    state = dict(q=q, loss=np.asarray(loss), eta=np.asarray(aux["eta"]),
                 fired=np.asarray(aux["fired"]), blocked=np.asarray(aux["blocked"]),
                 power_W=np.asarray(aux["power_W"]), wd_raw=np.asarray(aux["wd_raw"]))
    if grad is not None:
        state["gradient"] = np.asarray(grad)
    print(json.dumps(dict(event="evaluation", gradient=gradient,
        loss=float(loss), seconds=seconds, peak_memory_gb=peak)), flush=True)
    return state, seconds, peak


def compare_states(a, b, *, exact=False, gradient=True):
    errors = {}
    for key in ("fired", "blocked", "power_W", "q"):
        np.testing.assert_array_equal(a[key], b[key])
    for key in ("loss", "eta", "wd_raw") + (("gradient",) if gradient else ()):
        if exact:
            np.testing.assert_array_equal(a[key], b[key])
        else:
            np.testing.assert_allclose(a[key], b[key], rtol=1e-5, atol=1e-6)
        errors[key] = float(np.max(np.abs(a[key] - b[key])))
    return errors
