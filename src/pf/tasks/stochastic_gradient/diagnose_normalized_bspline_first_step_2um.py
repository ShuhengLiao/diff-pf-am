"""Frozen u0 directional responses, with finite-response chain contractions."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np


SOURCE_COMMIT = "2218f8147a1372d9c99bc94188a7bcc6c1e7a704"
RUNS = {"A": "01_gpu0_rectangular", "B": "02_gpu1_target_melt_masked"}
MODES = {"A": "rectangular", "B": "target-melt-masked"}
PARITY_ATOL = 1.0e-5


def read_csv(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def vector(row, prefix, count=12):
    return np.asarray([float(row[f"{prefix}_{i:02d}"]) for i in range(1, count + 1)])


def scaled_point(q0, direction, radius_W, power):
    """Scale in actual 134-bin power space, without clipping q."""
    q0 = np.asarray(q0, dtype=np.float32)
    direction = np.asarray(direction, dtype=np.float64)
    p0 = np.asarray(power(q0), dtype=np.float64)
    span = np.asarray(power(np.asarray(q0 + direction, dtype=np.float32))) - p0
    size = float(np.max(np.abs(span)))
    if not np.isfinite(size) or size <= 0:
        raise ValueError("direction has no finite power response")
    point = np.asarray(q0 + direction * (float(radius_W) / size), dtype=np.float32)
    if np.any(point < 0) or np.any(point > 1):
        raise ValueError("diagnostic perturbation would require projection")
    return point


def event_changes(center, point):
    changes = {
        f"{name}_id_changes": int(np.count_nonzero(center[name] != point[name]))
        for name in ("resolved", "fired", "blocked")
    }
    common = np.asarray(center["resolved"]) & np.asarray(point["resolved"])
    ids = np.flatnonzero(common)
    changes["resolution_step_changes"] = int(np.count_nonzero(
        center["resolution_step"][common] != point["resolution_step"][common]
    ))
    changes["substep_interval_changes"] = int(np.count_nonzero(
        np.floor(4 * center["resolution_fraction"][common])
        != np.floor(4 * point["resolution_fraction"][common])
    ))
    orders = []
    for state in (center, point):
        orders.append(ids[np.lexsort((ids, state["resolution_fraction"][common],
                                     state["resolution_step"][common]))])
    changes["common_event_order_positions_changed"] = int(np.count_nonzero(orders[0] != orders[1]))
    changes["same_recorded_event_branch"] = not any(changes.values())
    return changes


def contractions(delta_q, gradient_q, delta_eta, cot_eta, delta_boundary, cot_boundary, delta_loss):
    q_prediction = float(np.vdot(np.asarray(gradient_q, np.float64), delta_q))
    eta_prediction = float(np.vdot(np.asarray(cot_eta, np.float64), np.asarray(delta_eta, np.float64)))
    boundary_prediction = float(np.vdot(np.asarray(cot_boundary, np.float64), np.asarray(delta_boundary, np.float64)))
    return {
        "predicted_delta_loss": q_prediction,
        "eta_linear_delta": eta_prediction,
        "boundary_linear_delta": boundary_prediction,
        "actual_delta_loss": float(delta_loss),
        "physics_residual": eta_prediction - q_prediction,
        "boundary_residual": boundary_prediction - eta_prediction,
        "vgg_residual": float(delta_loss) - boundary_prediction,
    }


def save_arrays(path, arrays):
    from src.pf.tasks.stochastic_gradient import run_bspline_roi_design_10step_2um as base

    base._atomic_savez(path, **arrays)
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(arrays):
            raise RuntimeError("diagnostic archive field mismatch")
        for name, value in arrays.items():
            expected = np.asarray(value)
            actual = archive[name]
            equal = np.array_equal(actual, expected, equal_nan=True) if expected.dtype.kind in "fc" else np.array_equal(actual, expected)
            if actual.dtype != expected.dtype or actual.shape != expected.shape or not equal:
                raise RuntimeError(f"diagnostic archive round-trip mismatch: {name}")


def run(arguments):
    os.environ["JAX_ENABLE_X64"] = "0"
    import jax
    import jax.numpy as jnp
    from src.pf.tasks.stochastic_gradient import run_normalized_bspline_roi_design_50step_2um as normalized
    from src.pf.gaussian_nucleation.hard_v2.solver import make_hard_v2_forward
    from src.pf.gaussian_nucleation.hard_v2.backward_solver import make_hard_v2_backward_forward
    from src.pf.ss316l_design.roi_vgg_design import configure_vgg_target, roi_soft_boundary
    from src.pf.vgg_design import vgg_bridge

    if jax.config.jax_enable_x64 or jax.devices()[0].platform != "gpu":
        raise RuntimeError("physical probes require the frozen FP32 GPU environment")
    base = normalized.base
    output = Path(arguments.output_dir).resolve()
    if output.exists() and any(child.name != "logs" for child in output.iterdir()):
        raise FileExistsError(f"refusing to overwrite {output}")
    reports, arrays_dir = output / "reports", output / "numpy"
    reports.mkdir(parents=True)
    arrays_dir.mkdir()
    root = Path(arguments.ab_root).resolve()
    configs, states, updates = {}, {}, {}
    for key, directory in RUNS.items():
        report_dir = root / "runs" / directory / "reports"
        configs[key] = json.loads((report_dir / "run_config.json").read_text())
        states[key] = read_csv(report_dir / "states.csv")
        updates[key] = read_csv(report_dir / "updates.csv")
    cfg = configs["A"]
    if cfg["source_commit"] != SOURCE_COMMIT:
        raise RuntimeError("wrong scientific source commit")
    for key in cfg:
        if key not in ("CUDA_VISIBLE_DEVICES", "device", "roi_mode") and configs["B"][key] != cfg[key]:
            raise RuntimeError(f"A/B frozen contract differs: {key}")
    ns = SimpleNamespace(
        initial_tesr=cfg["candidate"]["path"], target_archive=cfg["target"]["path"],
        baseline_archive=cfg["baseline"]["path"], normalizer_archive=cfg["normalizers"]["path"],
        source_commit=SOURCE_COMMIT, roi_mode="rectangular", startup_only=False,
    )
    experiment = normalized._build_experiment(ns, compile_gradient=False)
    rebuilt = base._jsonable(normalized._configuration(ns, experiment))
    for key, value in rebuilt.items():
        if value != cfg[key]:
            raise RuntimeError(f"rebuilt scientific configuration differs: {key}")
    q0 = vector(states["A"][0], "q").astype(np.float32)
    if not np.array_equal(q0, vector(states["B"][0], "q").astype(np.float32)):
        raise RuntimeError("A/B q0 differ")
    fit = json.loads(Path(arguments.fit_summary).read_text())
    for actual, expected in (
        (fit["candidate"]["initial_tesr_sha256"], cfg["candidate"]["sha256"]),
        (fit["target"]["sha256"], cfg["target"]["sha256"]),
        (fit["native_vgg"]["normalizer_sha256"], cfg["normalizers"]["sha256"]),
    ):
        if actual != expected:
            raise RuntimeError("reachability inputs do not match latest experiment")
    gradient_q = {key: vector(updates[key][0], "gradient_q") for key in RUNS}
    directions = {"adam_A": vector(updates["A"][0], "delta_actual_q"),
                  "target_fit": np.asarray(fit["power_fit"]["coefficients_W"]) / 700.0 - q0}
    basis = experiment["basis_device"]
    power = jax.jit(lambda q: 700.0 * (basis @ q))
    power0 = np.asarray(power(q0))
    radius = float(np.max(np.abs(np.asarray(power(q0 + directions["adam_A"].astype(np.float32))) - power0)))
    shape = experiment["shape"]
    xz_index = int(experiment["target"]["xz_index"])
    physics = cfg["physics"]
    hard = make_hard_v2_forward(experiment["problem"], n_steps=physics["n_steps"],
                                capacity=physics["capacity"], q_occ_max=physics["q_occ_max"])

    def xz(eta):
        return eta.reshape((*shape, eta.shape[-1]))[:, xz_index, :, :]

    def physical(q):
        p = 700.0 * (basis @ q)
        r = hard(p, experiment["parameters"])
        return {"q": q, "power_W": p, "eta_xz": xz(r["eta"]),
                "maximum_temperature_xz": r["maximum_temperature"].reshape(shape)[:, xz_index, :],
                "resolved": r["state"].resolved, "fired": r["state"].fired,
                "blocked": r["blocked"], "resolution_step": r["resolution_step"],
                "resolution_fraction": r["resolution_fraction"],
                "resolution_q_support": r["resolution_q_support"],
                **{key: r[key] for key in ("finite", "overflow_count", "invalid_time_count", "ordering_error_count")}}

    print("compiling hard forward", flush=True)
    compiled = jax.jit(physical).lower(jnp.asarray(q0)).compile()
    records, metadata, rows, cotangents = {}, {}, [], {}
    report = {"complete": False, "scientific_source_commit": SOURCE_COMMIT,
              "diagnostic_source_commit": os.environ.get("DIAGNOSTIC_SOURCE_COMMIT"),
              "configuration": cfg, "device": str(jax.devices()[0]),
              "ab_root": str(root), "fit_summary": str(arguments.fit_summary),
              "radius_W": radius, "forward_calls": 0, "physical_backward_calls": 0}
    base._atomic_json(reports / "run_config.json", report)

    def sample(name, q, direction, factor):
        result, seconds = base._run_compiled(compiled, jnp.asarray(q, dtype=jnp.float32))
        result = {k: np.asarray(v) for k, v in jax.device_get(result).items()}
        save_arrays(arrays_dir / f"{name}.npz", {
            "schema_version": np.asarray(1, np.int32), "state_role": np.asarray(name),
            "shape_zyx": np.asarray(shape, np.int32), "xz_index": np.asarray(xz_index, np.int32),
            "spacing_mm": np.asarray(experiment["problem"]["config"].spacing, np.float64), **result,
        })
        report["forward_calls"] += 1
        valid = bool(result["finite"]) and all(int(result[k]) == 0 for k in ("overflow_count", "invalid_time_count", "ordering_error_count"))
        if not valid:
            base._atomic_json(reports / "failure.json", {"name": name, "reason": "invalid hard forward"})
            raise RuntimeError(f"STOP: invalid hard forward {name}")
        records[name] = result
        metadata[name] = {"direction": direction, "factor": factor, "forward_seconds": seconds}
        print(json.dumps({"sample": name, "seconds": seconds, "fired": int(result["fired"].sum()), "blocked": int(result["blocked"].sum())}), flush=True)

    sample("u0", q0, "baseline", 0.0)
    center = records["u0"]
    fixed_roi = np.zeros((shape[0], shape[2]), np.float32)
    z0, z1, x0, x1 = cfg["loss"]["fixed_bbox"]
    fixed_roi[z0:z1, x0:x1] = 1
    roi_device = jnp.asarray(fixed_roi)
    target_temperature = experiment["target"]["maximum_temperature"].reshape(shape)[:, xz_index, :]
    liquidus = float(experiment["target"]["liquidus_temperature"])
    target_melt = target_temperature >= liquidus
    weights = np.asarray([0.5 / cfg["normalizers"]["S0"], 1.5 / cfg["normalizers"]["C0"]], np.float32)

    def evaluate():
        rows.clear()
        for key, mode in MODES.items():
            support = jnp.ones((101, 499), jnp.float32) if key == "A" else jnp.asarray(experiment["edge_support"], jnp.float32)
            def boundary_fn(eta):
                return roi_soft_boundary(eta, roi_device, cfg["loss"]["fixed_bbox"], beta=cfg["loss"]["boundary_beta"]) * support
            b0, pullback = jax.vjp(boundary_fn, jnp.asarray(center["eta_xz"]))
            b0 = np.asarray(b0)
            target_boundary = base.apply_roi_mode(experiment["target_boundary_rectangular"], experiment["edge_support"], mode).astype(np.float32)
            configure_vgg_target(target_boundary, device="cpu", vertical_flip=True, preprocessing="native")
            total = vgg_bridge.weighted_loss_and_grad_np(b0[None], weights)
            style = vgg_bridge.weighted_loss_and_grad_np(b0[None], np.asarray([weights[0], 0], np.float32))
            cb = np.asarray(total["gradient"][0]); cs = np.asarray(style["gradient"][0])
            ce = np.asarray(pullback(jnp.asarray(cb))[0]); ces = np.asarray(pullback(jnp.asarray(cs))[0])
            cotangents[key] = {"boundary": cb, "eta": ce, "style_boundary": cs, "style_eta": ces}
            center_loss = float(total["total"])
            parity = abs(center_loss - float(states[key][0]["total_loss"]))
            report.setdefault("u0_parity", {})[key] = parity
            if parity > PARITY_ATOL:
                base._atomic_json(reports / "failure.json", {"reason": "u0 parity", "roi": key, "error": parity, "loss": center_loss})
                raise RuntimeError(f"STOP: u0 parity {key}: {parity}")
            floor = max(PARITY_ATOL, 10 * parity)
            for name, result in records.items():
                b = np.asarray(boundary_fn(jnp.asarray(result["eta_xz"])))
                comp = vgg_bridge.components_np(b[None])
                weighted = base.reachability.compose_native_vgg_loss(comp["style"], comp["content"], cfg["normalizers"]["S0"], cfg["normalizers"]["C0"])
                loss = weighted["weighted_total"]
                # Match the reported weighted scalar's FP32 accumulation at u0.
                actual_delta = loss - (0.5 * float(total["style"]) / cfg["normalizers"]["S0"] + 1.5 * float(total["content"]) / cfg["normalizers"]["C0"])
                delta_eta = result["eta_xz"].astype(np.float64) - center["eta_xz"]
                delta_b = b.astype(np.float64) - b0
                dq = result["q"].astype(np.float64) - center["q"]
                dp = result["power_W"].astype(np.float64) - center["power_W"]
                melted = result["maximum_temperature_xz"] >= liquidus
                row = {"name": name, "roi": key, **metadata[name],
                       "scale_inf_W": float(np.max(np.abs(dp))), "scale_rms_W": float(np.sqrt(np.mean(dp**2))),
                       "delta_P_front_W": float(dp[:67].mean()), "delta_P_back_W": float(dp[67:].mean()),
                       **weighted, "delta_weighted_style": 0.5 * (comp["style"] - total["style"]) / cfg["normalizers"]["S0"],
                       "delta_weighted_content": 1.5 * (comp["content"] - total["content"]) / cfg["normalizers"]["C0"],
                       **contractions(dq, gradient_q[key], delta_eta, ce, delta_b, cb, actual_delta),
                       "style_eta_linear_delta": float(np.vdot(ces.astype(np.float64), delta_eta)),
                       "style_boundary_linear_delta": float(np.vdot(cs.astype(np.float64), delta_b)),
                       "objective_boundary_mse": float(np.mean((b.astype(np.float64) - target_boundary)**2)),
                       "melted_xz_cells": int(melted.sum()),
                       "target_melt_iou": float(np.count_nonzero(melted & target_melt) / np.count_nonzero(melted | target_melt)),
                       "fired_count": int(result["fired"].sum()), "blocked_count": int(result["blocked"].sum()),
                       "noise_floor": floor, **event_changes(center, result)}
                rows.append(row)
                if name == "adam_A_plus_1" and key == "A" and abs(loss - float(states["A"][1]["total_loss"])) > PARITY_ATOL:
                    base._atomic_json(reports / "failure.json", {"reason": "A u1 parity", "loss": loss, "recorded": states["A"][1]["total_loss"]})
                    raise RuntimeError("STOP: A u1 hard-primal parity")
        save_arrays(arrays_dir / "cotangents.npz", {f"{key}_{field}": value for key, fields in cotangents.items() for field, value in fields.items()})
        base._atomic_csv(reports / "responses.csv", rows, tuple(rows[0]))
        base._atomic_json(reports / "summary.json", {**report, "responses": rows})
        print(json.dumps({"responses": [{k: row[k] for k in ("name", "roi", "predicted_delta_loss", "actual_delta_loss", "eta_linear_delta", "boundary_linear_delta", "same_recorded_event_branch")} for row in rows]}), flush=True)

    evaluate()
    for direction, d in directions.items():
        for sign in (1, -1):
            name = f"{direction}_{'plus' if sign > 0 else 'minus'}_1"
            # The positive Adam point is exactly the recorded q1, not an approximation.
            q = vector(states["A"][1], "q").astype(np.float32) if direction == "adam_A" and sign == 1 else scaled_point(q0, d, sign * radius, power)
            sample(name, q, direction, float(sign))
    evaluate()
    extra = []
    for direction in directions:
        selected = [r for r in rows if r["direction"] == direction]
        if any((not r["same_recorded_event_branch"]) or abs(r["actual_delta_loss"]) <= r["noise_floor"] or r["actual_delta_loss"] * r["predicted_delta_loss"] < 0 for r in selected):
            extra.append(direction)
    report["smaller_scale_directions"] = extra
    for direction in extra:
        for sign in (1, -1):
            sample(f"{direction}_{'plus' if sign > 0 else 'minus'}_01", scaled_point(q0, directions[direction], sign * radius * 0.1, power), direction, sign * 0.1)
    if extra:
        evaluate()
    small_a = [r for r in rows if r["roi"] == "A" and abs(r["factor"]) == 0.1]
    physical_mismatch = any(abs(r["physics_residual"]) > r["noise_floor"] and abs(r["physics_residual"]) > abs(r["boundary_residual"]) + abs(r["vgg_residual"]) for r in small_a)
    if physical_mismatch:
        # Release forward executables before building full reverse-mode work.
        del compiled
        experiment["forward_compiled"] = None
        jax.clear_caches()
        gradients = {}
        for label, stop_temperature in (("total", False), ("event_time", True)):
            forward = make_hard_v2_backward_forward(experiment["problem"], n_steps=physics["n_steps"], capacity=physics["capacity"],
                backward_kind="time_only", q_occ_max=physics["q_occ_max"], remat_chunk_steps=physics["remat_chunk_steps"],
                remat_mode=physics["remat_mode"], remat_inner_steps=physics["remat_inner_steps"], remat_chunks_per_block=physics["remat_chunks_per_block"],
                pf_integrator="custom_vjp", fixed_pf_parameters=experiment["parameters"], stop_pf_temperature_gradient=stop_temperature)
            cot = jnp.asarray(cotangents["A"]["eta"])
            def objective(p):
                result = forward(p, experiment["parameters"])
                eta = xz(result["eta"])
                return jnp.vdot(eta, cot), {"eta_xz": eta, **{k: result[k] for k in ("finite", "overflow_count", "invalid_time_count", "ordering_error_count")}}
            print(f"compiling P-space backward: {label}", flush=True)
            backward = jax.jit(jax.value_and_grad(objective, has_aux=True)).lower(jnp.asarray(center["power_W"])).compile()
            ((value, auxiliary), gp), seconds = base._run_compiled(backward, jnp.asarray(center["power_W"]))
            auxiliary = jax.device_get(auxiliary); gp = np.asarray(gp)
            gq = np.asarray(700.0 * (basis.T @ jnp.asarray(gp)))
            report["physical_backward_calls"] += 1
            save_arrays(arrays_dir / f"backward_{label}.npz", {"gradient_P": gp, "gradient_q": gq, "eta_xz": auxiliary["eta_xz"], "stop_pf_temperature_gradient": np.asarray(stop_temperature)})
            if not np.all(np.isfinite(gp)) or not bool(auxiliary["finite"]) or any(int(auxiliary[k]) for k in ("overflow_count", "invalid_time_count", "ordering_error_count")):
                raise RuntimeError("STOP: invalid physical backward")
            gradients[label] = gq.astype(np.float64)
            diagnostic = {"seconds": seconds, "stop_pf_temperature_gradient": stop_temperature,
                          "eta_primal_max_abs_difference": float(np.max(np.abs(auxiliary["eta_xz"] - center["eta_xz"]))),
                          "gradient_q": gq.tolist(), "gradient_P_norm": float(np.linalg.norm(gp))}
            if label == "total":
                error = float(np.linalg.norm(gq - gradient_q["A"]) / np.linalg.norm(gradient_q["A"]))
                diagnostic["relative_q_gradient_error"] = error
                diagnostic["gradient_cosine"] = float(gq @ gradient_q["A"] / (np.linalg.norm(gq) * np.linalg.norm(gradient_q["A"])))
            report.setdefault("backward", {})[label] = diagnostic
            base._atomic_json(reports / "summary.json", {**report, "responses": rows})
            print(json.dumps({"backward": label, **diagnostic}), flush=True)
            if label == "total" and error > 1.0e-3:
                raise RuntimeError("STOP: total P-space backward does not reproduce recorded q gradient")
            del backward, forward
            jax.clear_caches()
        report["backward"]["continuous_temperature_gradient_q"] = (gradients["total"] - gradients["event_time"]).tolist()
    report["complete"] = True
    base._atomic_json(reports / "summary.json", {**report, "responses": rows})
    print(json.dumps({"complete": True, "forward_calls": report["forward_calls"], "physical_backward_calls": report["physical_backward_calls"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ab-root", type=Path, required=True)
    parser.add_argument("--fit-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    run(parser.parse_args())
