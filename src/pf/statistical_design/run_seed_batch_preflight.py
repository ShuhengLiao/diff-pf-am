"""Isolated three-step GPU capacity probes for robust different-init design."""

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.statistical_design.config import make_reduced_descriptor_config
from src.pf.statistical_design.optimization import (
    make_loss_function,
    optimize,
    write_json,
)
from src.pf.statistical_design.problem import (
    build_reduced_problem,
    differentiable_melt_coverage,
    hard_melt_roi,
    initialize_mlp,
    load_initial_eta,
)
from src.pf.statistical_design.workflow import make_different_reference


def probe(batch_size, output_path):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    problem = build_reduced_problem()
    baseline_power = jnp.full_like(problem.time_grid, 200.0)
    roi, _ = hard_melt_roi(problem, baseline_power)
    descriptor_config = make_reduced_descriptor_config(roi)
    initial_batch = jnp.stack(
        tuple(load_initial_eta(seed) for seed in range(1, batch_size + 1))
    )
    baseline_eta = jax.jit(problem.simulate_batch)(initial_batch, baseline_power)
    baseline_melt = differentiable_melt_coverage(
        problem, baseline_power, roi, x_bins=descriptor_config.x_bins
    )
    reference = jax.jit(
        lambda eta: make_different_reference(
            eta, baseline_melt, descriptor_config
        )
    )(baseline_eta)
    loss_function = make_loss_function(
        initial_batch,
        problem,
        descriptor_config,
        reference,
        include_seed_variance=True,
    )
    _, history = optimize(
        initialize_mlp(jax.random.PRNGKey(1)),
        loss_function,
        learning_rate=3.0e-4,
        iterations=3,
    )
    device = jax.devices()[0]
    memory = device.memory_stats() or {}
    peak = memory.get("peak_bytes_in_use", memory.get("bytes_in_use"))
    capacity = memory.get("bytes_limit")
    memory_fraction = None
    if peak is not None and capacity:
        memory_fraction = float(peak) / float(capacity)
    finite = all(
        np.isfinite(row["loss"]) and np.isfinite(row["gradient_norm"])
        for row in history
    )
    nonzero = max(row["gradient_norm"] for row in history) > 1.0e-12
    gpu = device.platform == "gpu"
    memory_ok = memory_fraction is not None and memory_fraction <= 0.85
    passed = bool(gpu and finite and nonzero and memory_ok)
    payload = {
        "batch_size": int(batch_size),
        "device": str(device),
        "platform": device.platform,
        "finite": finite,
        "nonzero_gradient": nonzero,
        "peak_memory_fraction": memory_fraction,
        "memory_limit_fraction": 0.85,
        "passed": passed,
        "history": history,
    }
    write_json(output_path, payload)
    return payload


def run_all(output_directory):
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    for batch_size in (1, 2, 4, 8, 12):
        report = output / f"batch_{batch_size}.json"
        command = [
            sys.executable,
            "-m",
            "src.pf.statistical_design.run_seed_batch_preflight",
            "--batch-size",
            str(batch_size),
            "--output",
            str(report),
        ]
        completed = subprocess.run(command, check=False)
        if completed.returncode == 0 and report.exists():
            results[batch_size] = json.loads(report.read_text(encoding="utf-8"))
        else:
            results[batch_size] = {
                "batch_size": batch_size,
                "passed": False,
                "returncode": completed.returncode,
            }
    passing = [size for size in (2, 4, 8, 12) if results[size]["passed"]]
    capacity = max(passing) if results[2]["passed"] and passing else None
    selected = min(capacity, 8) if capacity is not None else None
    summary = {
        "maximum_tested_passing_batch_size": capacity,
        "selected_batch_size": selected,
        "minimum_required": 2,
        "launch_robust_design": selected is not None,
        "results": results,
    }
    write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--all", action="store_true")
    arguments = parser.parse_args()
    if arguments.all:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        directory = arguments.output or Path("data/local_results") / f"{stamp}_statistical_seed_preflight"
        summary = run_all(directory)
        print(json.dumps(summary, indent=2))
        return
    if arguments.batch_size is None or arguments.output is None:
        parser.error("single probe requires --batch-size and --output")
    payload = probe(arguments.batch_size, arguments.output)
    print(json.dumps(payload, indent=2))
    if not payload["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
