"""Replay and scan the feasible PCA plane of a completed 300/300 WD run.

Run from the repository root with CUDA_VISIBLE_DEVICES=1 and the source venv.
Only the original objective's primal is compiled. Invalid q is never clipped.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

import numpy as np


SOURCE_COMMIT = "134579e95a45c7235b6c53c3a3d35a7e7f80124e"
LOSS_RTOL, LOSS_ATOL = 1e-5, 1e-6


def save_json(path, values):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_npz(path, values):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **values)
    temporary.replace(path)


def read_npz(path):
    with np.load(path, allow_pickle=False) as values:
        return {key: values[key] for key in values.files}


def make_plane(q, losses, size):
    if q.ndim != 2 or q.shape[1] != 12 or q.dtype != np.float32:
        raise ValueError("Expected the saved float32 optimizer trajectory (N+1,12)")
    if losses.shape != (len(q),) or len(q) < 3 or not np.isfinite(q).all() or not np.isfinite(losses).all():
        raise ValueError("Incomplete or nonfinite source trajectory")
    if np.any((q < 0) | (q > 1)):
        raise ValueError("Source optimizer states violate their q bounds")
    q_ref = q.astype(np.float64).mean(axis=0)
    centered = q - q_ref
    _, singular, pcs = np.linalg.svd(centered, full_matrices=False)
    if singular[0] == 0:
        raise ValueError("A constant trajectory does not define a PCA landscape")
    directions = pcs[:2]
    np.testing.assert_allclose(directions @ directions.T, np.eye(2), atol=1e-12)
    xy = centered @ directions.T
    span = np.ptp(xy, axis=0)
    # Tiny second-direction spans receive only 1% of the observed leading span.
    width = np.maximum(span, 0.01 * span.max())
    midpoint = (xy.min(axis=0) + xy.max(axis=0)) / 2
    lo, hi = midpoint - 0.65 * width, midpoint + 0.65 * width
    alpha, beta = np.linspace(lo[0], hi[0], size), np.linspace(lo[1], hi[1], size)
    a, b = np.meshgrid(alpha, beta, indexing="xy")
    grid_q = q_ref + a[..., None] * directions[0] + b[..., None] * directions[1]
    valid = np.all((grid_q >= 0) & (grid_q <= 1), axis=-1)
    residual = np.linalg.norm(centered - xy @ directions, axis=1)
    best = int(np.argmin(losses))
    return dict(schema_version=np.asarray(1, np.int32), q_ref=q_ref,
                pc1=directions[0], pc2=directions[1], alpha_grid=alpha, beta_grid=beta,
                loss_grid=np.full((size, size), np.nan), valid_mask=valid,
                completed_mask=np.zeros((size, size), bool), trajectory_q=q,
                trajectory_alpha=xy[:, 0], trajectory_beta=xy[:, 1],
                trajectory_loss_actual=losses, trajectory_residual=residual,
                explained_variance_ratio=singular**2 / np.sum(singular**2),
                q0=q[0], q_best=q[best], q_final=q[-1], best_update=np.asarray(best, np.int32))


def load_or_create(path, expected, resume):
    if not path.exists():
        save_npz(path, expected)
        return expected
    if not resume:
        raise FileExistsError(f"Use --resume for this scan: {path}")
    saved = read_npz(path)
    for key in expected.keys() - {"loss_grid", "completed_mask"}:
        np.testing.assert_array_equal(saved[key], expected[key], err_msg=f"Resume mismatch: {key}")
    valid, done, loss = saved["valid_mask"], saved["completed_mask"], saved["loss_grid"]
    if done.dtype != bool or done.shape != valid.shape or loss.shape != valid.shape:
        raise ValueError("Invalid resume grid schema")
    if np.any(done & ~valid) or not np.isfinite(loss[done]).all() or not np.isnan(loss[~done]).all():
        raise ValueError("Inconsistent completed mask or invalid-region loss")
    return saved


def forbid_differentiation():
    """Allow only the original local-energy derivative inside the physical RHS."""
    import jax
    import optax

    physical_grad = jax.grad
    counts = {"physics_local_energy_grad_traces": 0}

    def forbidden(*args, **kwargs):
        raise RuntimeError("STOP: differentiation/Adam is forbidden in this forward-only scan")

    def grad_only_for_physics(function, *args, **kwargs):
        if (function.__module__ != "src.pf.allen_cahn" or
                function.__qualname__ != "make_allen_cahn_rhs.<locals>.rhs.<locals>.local_energy" or args or kwargs):
            return forbidden()
        counts["physics_local_energy_grad_traces"] += 1
        return physical_grad(function)

    jax.grad = grad_only_for_physics
    for name in ("value_and_grad", "vjp", "jvp", "jacrev", "jacfwd", "hessian", "linearize"):
        setattr(jax, name, forbidden)
    optax.adam = forbidden
    return counts


def load_source(source):
    config = json.loads((source / "reports/run_config.json").read_text())
    summary = json.loads((source / "reports/summary.json").read_text())
    if config["source_commit"] != SOURCE_COMMIT or not summary["complete"]:
        raise ValueError("Requires the selected, completed 300/300 WD source revision")
    n = int(summary["completed_updates"]) + 1
    if n != summary["evaluated_states"]:
        raise ValueError("Source state count does not match its summary")
    states = []
    for i in range(n):
        s = read_npz(source / f"numpy/u{i:02d}.npz")
        if int(s["update"]) != i:
            raise ValueError("Nonsequential source checkpoints")
        states.append(s)
    q = np.stack([s["q"] for s in states])
    losses = np.asarray([s["total_loss"] for s in states], np.float32)
    with (source / "reports/states.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    np.testing.assert_array_equal([int(r["update"]) for r in rows], np.arange(n))
    np.testing.assert_array_equal(np.asarray([float(r["total_loss"]) for r in rows], np.float32), losses)
    np.testing.assert_array_equal(np.asarray([[float(r[f"q_{i:02d}"]) for i in range(1, 13)] for r in rows], np.float32), q)
    if int(np.argmin(losses)) != summary["best_update"]:
        raise ValueError("Best-state definition differs from the saved history")
    return config, states, q, losses


def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1" or os.environ.get("JAX_ENABLE_X64") != "0":
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES=1 and JAX_ENABLE_X64=0 before starting Python")
    config, states, q, losses = load_source(args.source_run)
    args.output_dir.mkdir(parents=True, exist_ok=args.resume)
    data = load_or_create(args.output_dir / "landscape.npz", make_plane(q, losses, 21), args.resume)
    smoke = load_or_create(args.output_dir / "smoke.npz", make_plane(q, losses, 3), args.resume)
    status_path = args.output_dir / "status.json"
    status = (json.loads(status_path.read_text()) if status_path.exists() else
              dict(replay=[], forward_attempts=0, forward_completed=0, forward_seconds=0.,
                   wall_seconds=0., smoke_passed=False, complete=False))
    previous_wall, start = status["wall_seconds"], time.monotonic()

    def persist(stage):
        status.update(stage=stage, pid=os.getpid(), wall_seconds=previous_wall + time.monotonic() - start,
                      updated_at=datetime.now(timezone.utc).isoformat(),
                      scan_completed=int(data["completed_mask"].sum()),
                      scan_valid=int(data["valid_mask"].sum()), scan_invalid=int((~data["valid_mask"]).sum()))
        save_json(status_path, status)

    persist("building")
    print(json.dumps(dict(event="plane", checkpoints=len(q),
          explained_variance=data["explained_variance_ratio"][:2].tolist(),
          cumulative=float(data["explained_variance_ratio"][:2].sum()),
          alpha_range=data["alpha_grid"][[0, -1]].tolist(), beta_range=data["beta_grid"][[0, -1]].tolist(),
          residual_rms=float(np.sqrt(np.mean(data["trajectory_residual"]**2))),
          residual_max=float(data["trajectory_residual"].max()), valid=status["scan_valid"],
          invalid=status["scan_invalid"], smoke_valid=int(smoke["valid_mask"].sum()))), flush=True)
    try:
        import jax
        import jax.numpy as jnp
        from src.pf.tasks.stochastic_gradient import run_300w300w_wd_50step_2um as production

        guard_counts = forbid_differentiation()
        if jax.config.jax_enable_x64 or len(jax.devices("gpu")) != 1:
            raise RuntimeError("Expected exactly one visible GPU and FP32")
        reference, control, _, target, q0 = production.load_inputs(args.input_dir)
        visual = production.wd.LocalWassersteinDensity(target["boundary"][None], config["normalization"])
        original_evaluate = visual.evaluate

        def evaluate_without_gradient(boundary, need_grad=False):
            if need_grad:
                raise RuntimeError("STOP: image backward is forbidden in this forward-only scan")
            return original_evaluate(boundary, need_grad=False)

        visual.evaluate = evaluate_without_gradient
        for key, value in config["visual_loss"].items():
            if visual.metadata[key] != value:
                raise ValueError(f"Visual loss mismatch: {key}")
        if config["physics"] != production.reference.PHYSICS:
            raise ValueError("Physical configuration mismatch")
        if config["loss"] != dict(fixed_bbox=list(production.reference.BBOX), boundary_beta=10.,
                                  vertical_flip=True, formula="WD/WD0 + density/density0"):
            raise ValueError("Observation mismatch")
        ns = SimpleNamespace(input_dir=args.input_dir, physical_gpu=1, beta1=config["optimizer"]["beta1"])
        exp = production.build_experiment(ns, target, control, q0, visual, reference, compile_gradient=False)
        assert exp["gradient_compiled"] is None
        gpu = subprocess.check_output(["nvidia-smi", "-i", "1", "--query-gpu=index,uuid,name", "--format=csv,noheader"], text=True).strip()
        metadata = dict(source_run=str(args.source_run), source_config=config, source_input_dir=str(args.input_dir),
                        target=config["target_archive"], roi=config["loss"], normalization=config["normalization"],
                        seed=dict(nucleation=int(exp["problem"]["bank_seed"]), initial_neper=2, target_neper=1, orientation=0),
                        bank_identity=exp["problem"]["bank_sha256"],
                        grid_size=21, grid_order="loss_grid[beta_index, alpha_index]", grid_margin_per_side=0.15,
                        git_commit=args.source_commit, production_commit=SOURCE_COMMIT, gpu=gpu,
                        cuda_visible_devices="1", logical_gpu=str(jax.devices("gpu")[0]),
                        dtype="float32 evaluator; float64 PCA coordinates", timestamp=datetime.now(timezone.utc).isoformat(),
                        feasible_rule="all 12 affine q coordinates in [0,1]; no clip; invalid loss is NaN",
                        replay_tolerance=dict(rtol=LOSS_RTOL, atol=LOSS_ATOL),
                        differentiation="only existing Allen-Cahn local-energy grad allowed; loss gradients/VJP/JVP/Adam forbidden; image callback rejects need_grad=True",
                        guard_counts=guard_counts,
                        trajectory_3d="height interpolation only inside grid cells with four valid evaluated corners")
        save_json(args.output_dir / "config.json", metadata)
        print(json.dumps(dict(event="forward_ready", gpu=gpu, logical_gpu=str(jax.devices("gpu")[0]), seed=metadata["seed"])), flush=True)

        def evaluate(q64):
            if not np.all((q64 >= 0) & (q64 <= 1)):
                raise ValueError("Refusing to evaluate an infeasible q")
            q32 = np.asarray(q64, np.float32)
            status["forward_attempts"] += 1
            before = time.monotonic()
            value, aux = jax.device_get(exp["forward_compiled"](jnp.asarray(q32)))
            elapsed = time.monotonic() - before
            if not np.isfinite(value) or not bool(aux["finite"]) or any(int(aux[k]) for k in production.reference.HEALTH[1:]):
                raise RuntimeError("STOP: nonfinite loss or failed hard-forward health")
            power = np.asarray(aux["power_W"])
            if power.shape != (134,) or power.dtype != np.float32 or not np.isfinite(power).all() or power.min() < -1e-4 or power.max() > 700.0001:
                raise RuntimeError("STOP: invalid production q-to-power output")
            status["forward_completed"] += 1
            status["forward_seconds"] += elapsed
            return float(value), aux, elapsed

        replay_updates = [0, int(data["best_update"]), len(q) - 1]
        for role, u in zip(("start", "best", "final"), replay_updates):
            if any(row["role"] == role and row["passed"] for row in status["replay"]):
                continue
            persist(f"replay_{role}")
            value, aux, seconds = evaluate(q[u])
            checks = {"loss": bool(np.isclose(value, losses[u], rtol=LOSS_RTOL, atol=LOSS_ATOL)),
                      "power": bool(np.allclose(aux["power_W"], states[u]["power_W"], rtol=0, atol=1e-4)),
                      "boundary": bool(np.allclose(aux["rectangular_boundary"], states[u]["boundary"], rtol=0, atol=1e-5))}
            for key in (*visual.names, "fired", "blocked"):
                checks[key] = bool(np.allclose(aux[key], states[u][key], rtol=LOSS_RTOL, atol=LOSS_ATOL))
            row = dict(role=role, update=u, historical=float(losses[u]), replay=value,
                       absolute_error=abs(value-float(losses[u])), seconds=seconds,
                       checks=checks, passed=all(checks.values()))
            status["replay"].append(row)
            persist(f"replay_{role}")
            print(json.dumps(dict(event="replay", **row)), flush=True)
            del aux
            if not row["passed"]:
                raise RuntimeError(f"STOP: historical replay mismatch at {role}")

        def scan_grid(grid, name):
            valid, done = grid["valid_mask"], grid["completed_mask"]
            for j, beta in enumerate(grid["beta_grid"]):
                for i, alpha in enumerate(grid["alpha_grid"]):
                    if not valid[j, i] or done[j, i]:
                        continue
                    persist(name)
                    candidate = grid["q_ref"] + alpha * grid["pc1"] + beta * grid["pc2"]
                    loss, aux, seconds = evaluate(candidate)
                    del aux
                    grid["loss_grid"][j, i], done[j, i] = loss, True
                    remaining = int(np.count_nonzero(valid & ~done))
                    status["eta_seconds"] = remaining * status["forward_seconds"] / status["forward_completed"]
                    print(f"[{name} row {j+1:02d}/{len(valid)}] point {j*len(valid)+i+1}/{valid.size} "
                          f"valid_done={int(done.sum())}/{int(valid.sum())} alpha={alpha:.8g} beta={beta:.8g} "
                          f"loss={loss:.9g} seconds={seconds:.2f} elapsed={time.monotonic()-start:.1f} "
                          f"ETA={status['eta_seconds']:.1f}s", flush=True)
                save_npz(args.output_dir / f"{name}.npz", grid)
                persist(name)
                if done.any():
                    print(json.dumps(dict(event="row_saved", grid=name, row=j+1,
                          finite_count=int(done.sum()), minimum=float(np.nanmin(grid["loss_grid"])),
                          maximum=float(np.nanmax(grid["loss_grid"])))), flush=True)
            if not done[valid].all() or not np.isnan(grid["loss_grid"][~valid]).all():
                raise RuntimeError("Incomplete feasible grid or filled invalid points")

        if not status["smoke_passed"]:
            scan_grid(smoke, "smoke")
            status["smoke_passed"] = True
            status["smoke_valid"] = int(smoke["valid_mask"].sum())
            persist("smoke_passed")
            print(json.dumps(dict(event="smoke_passed", valid=status["smoke_valid"], invalid=int((~smoke["valid_mask"]).sum()))), flush=True)
        scan_grid(data, "landscape")
        j, i = np.unravel_index(np.nanargmin(data["loss_grid"]), data["loss_grid"].shape)
        best = int(data["best_update"])
        best_xy = [float(data["trajectory_alpha"][best]), float(data["trajectory_beta"][best])]
        minimum_xy = [float(data["alpha_grid"][i]), float(data["beta_grid"][j])]
        status.update(complete=True, landscape_min=float(np.nanmin(data["loss_grid"])),
                      landscape_max=float(np.nanmax(data["loss_grid"])), surface_minimum=minimum_xy,
                      projected_best=best_xy, surface_minimum_to_projected_best=float(np.linalg.norm(np.subtract(minimum_xy, best_xy))), eta_seconds=0.)
        persist("scan_complete")
        print(json.dumps(status), flush=True)
    except Exception as exc:
        status["error"] = f"{type(exc).__name__}: {exc}"
        persist("stopped")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True, help="Source output directory containing reports/ and numpy/")
    parser.add_argument("--input-dir", type=Path, required=True, help="Original shared directory containing forward/ and seed2_raster.tesr")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.source_run, args.input_dir, args.output_dir = [p.resolve() for p in (args.source_run, args.input_dir, args.output_dir)]
    run(args)


if __name__ == "__main__":
    main()
