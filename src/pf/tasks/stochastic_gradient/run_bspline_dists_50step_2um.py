"""DISTS: continue the lr=0.01 run or start fresh with lr=0.1, to u50."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import time

import numpy as np

from src.pf.tasks.stochastic_gradient import run_bspline_dists_region_vgg_10step_2um as runner


def restore_adam(path, optimizer):
    """Restore the existing schema without casting away dtype errors."""
    import jax.numpy as jnp
    saved = runner.geometry.read_arrays(path)
    expected = {"q": ((12,), np.float32), "adam_mu": ((12,), np.float32),
                "adam_nu": ((12,), np.float32), "adam_count": ((), np.int32),
                "update": ((), np.int32)}
    if int(saved["schema_version"]) != 2:
        raise RuntimeError("STOP: unexpected optimizer checkpoint schema")
    for key, (shape, dtype) in expected.items():
        if saved[key].shape != shape or saved[key].dtype != dtype or not np.isfinite(saved[key]).all():
            raise RuntimeError(f"STOP: invalid checkpoint {key}")
    if int(saved["update"]) != 10 or int(saved["adam_count"]) != 10:
        raise RuntimeError("STOP: continuation requires u10 and Adam count=10")
    if np.any(saved["q"] < 0) or np.any(saved["q"] > 1) or np.any(saved["adam_nu"] < 0):
        raise RuntimeError("STOP: invalid optimizer checkpoint values")
    q = jnp.asarray(saved["q"])
    state = optimizer.init(q)
    adam = state[0]._replace(count=jnp.asarray(saved["adam_count"]),
                             mu=jnp.asarray(saved["adam_mu"]), nu=jnp.asarray(saved["adam_nu"]))
    return q, (adam, *state[1:])


def continuation_gate(state, reference):
    checks = {k: bool(np.array_equal(state[k], reference[k])) for k in ("q", "power_W", "fired", "blocked")}
    error = float(np.max(np.abs(state["boundary"] - reference["boundary"])))
    checks["boundary"] = error <= 1e-6
    checks["loss"] = abs(float(state["total_loss"]) - float(reference["total_loss"])) <= 1e-5
    thermal = runner.geometry.temperature_parity(state["maximum_temperature_xz"], reference["maximum_temperature_xz"])
    checks["thermal"] = thermal["passed"]
    return {"passed": all(checks.values()), "checks": checks, "boundary_max_abs": error, "thermal": thermal}


def seed_continuation(source, paths, optimizer):
    summary = json.loads((source / "reports/summary.json").read_text())
    config = summary["configuration"]
    recovered = False
    recovery_path = source / "reports/archive_recovery.json"
    if recovery_path.exists():
        recovery = json.loads(recovery_path.read_text())
        recovered = (recovery["complete"] and recovery["pf_forward_calls"] == 0
                     and Path(recovery["archive"]).is_file()
                     and set(recovery["checks"]) == {str(i) for i in (0, summary["best_update"], 10)}
                     and all(v["boundary_max_abs"] <= 1e-6 and v["thermal"]["passed"]
                             for v in recovery["checks"].values())
                     and summary.get("error") == "RuntimeError: STOP: read-back actual eta does not reproduce its boundary")
    if summary["completed_updates"] != 10 or not ((summary["complete"] and summary["status"] == "complete") or recovered):
        raise RuntimeError("STOP: source optimization/archive checks have not completed")
    if config["variant"] != "dists" or config["optimizer"]["learning_rate_q"] != 0.01:
        raise RuntimeError("STOP: expected lr=0.01 DISTS source")
    q, optimizer_state = restore_adam(source / "checkpoints/latest.npz", optimizer)
    reference = runner.geometry.read_arrays(source / "numpy/u10.npz")
    final = runner.geometry.read_arrays(source / "numpy/final_eta.npz")
    if not np.array_equal(q, reference["q"]) or any(not np.array_equal(final[k], reference[k]) for k in ("q", "power_W", "update")):
        raise RuntimeError("STOP: checkpoint and actual terminal state disagree")
    with (source / "reports/states.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (source / "reports/updates.csv").open() as f:
        updates = list(csv.DictReader(f))
    if [int(r["update"]) for r in rows] != list(range(11)) or [int(r["from_update"]) for r in updates] != list(range(10)):
        raise RuntimeError("STOP: incomplete source history")
    history = []
    for i in range(11):
        path = source / f"numpy/u{i:02d}.npz"
        state = runner.geometry.read_arrays(path)
        if i < 10:
            history.append(state["q"].copy())
        shutil.copy2(path, paths["numpy"] / path.name)
    for path in (source / "numpy").glob("update_*.npz"):
        shutil.copy2(path, paths["numpy"] / path.name)
    for name in ("initial_eta.npz", "best_eta.npz"):
        shutil.copy2(source / "numpy" / name, paths["numpy"] / name)
    shutil.copy2(source / "checkpoints/best.npz", paths["checkpoints"] / "best.npz")
    return q, optimizer_state, rows[:10], updates, history, float(summary["best_loss"]), int(summary["best_update"]), reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ab-root", "diagnostic-root", "preflight-scores", "output-dir", "source-commit"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--resume-run")
    args = parser.parse_args()
    args.variant = "dists"
    output = Path(args.output_dir).resolve()
    if output.exists() and any(p.is_file() and p != output / "logs/run.log" for p in output.rglob("*")):
        raise FileExistsError(f"refusing to overwrite {output}")
    try:
        runner.run(args, num_updates=50, learning_rate=0.01 if args.resume_run else 0.1,
                   physical_gpu="0" if args.resume_run else "1", resume_run=args.resume_run)
    except Exception as error:
        path = output / "reports/summary.json"
        summary = json.loads(path.read_text()) if path.exists() else {"variant": "dists"}
        summary.update(complete=False, status="STOP", error=f"{type(error).__name__}: {error}", updated_at_unix=time.time())
        runner.base._atomic_json(path, summary)
        raise


if __name__ == "__main__":
    main()
