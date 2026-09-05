"""Two fixed VGG variants, each with ten frozen normalized-q Adam updates."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from src.pf.tasks.stochastic_gradient import (
    diagnose_bspline_loss_geometry_first_step_2um as geometry,
    run_normalized_bspline_roi_design_50step_2um as normalized,
)

base = normalized.base
NUM_UPDATES = 10
SCIENTIFIC_COMMIT = "2218f8147a1372d9c99bc94188a7bcc6c1e7a704"
VARIANTS = {"gaussian": {"gaussian_sigma_native_px": 2.0, "pooling": "max"},
            "avgpool": {"gaussian_sigma_native_px": 0.0, "pooling": "avg"}}
PHYSICAL_GPU = {"gaussian": "0", "avgpool": "1"}


def boundary_from_xz(eta_xz, bbox, beta):
    import jax.numpy as jnp
    from src.pf.ss316l_design.roi_vgg_design import roi_soft_boundary

    roi = np.zeros(eta_xz.shape[:2], np.float32)
    z0, z1, x0, x1 = bbox
    roi[z0:z1, x0:x1] = 1
    return np.asarray(roi_soft_boundary(jnp.asarray(eta_xz), jnp.asarray(roi), bbox, beta=beta))


def startup_gate(state, reference, expected_score, bbox, beta):
    """Physical parity and new-objective parity are independent requirements."""
    old_boundary = boundary_from_xz(reference["eta_xz"], bbox, beta)
    boundary_error = float(np.max(np.abs(state["boundary"] - old_boundary)))
    checks = {
        "q0": np.array_equal(state["q"], reference["q"]),
        "q0_190": np.array_equal(state["q"], np.full(12, 190 / 700, np.float32)),
        "power0": np.allclose(state["power_W"], reference["power_W"], rtol=0, atol=1e-4),
        "boundary": boundary_error <= 1e-6,
        "fired_ids": np.array_equal(state["fired"], reference["fired"]),
        "blocked_ids": np.array_equal(state["blocked"], reference["blocked"]),
        "total": abs(float(state["total_loss"]) - expected_score["total"]) <= 1e-5,
        "style": np.isclose(float(state["style_raw"]), expected_score["style"], rtol=1e-6, atol=1e-5),
        "content": np.isclose(float(state["content_raw"]), expected_score["content"], rtol=1e-6, atol=1e-5),
    }
    thermal = geometry.temperature_parity(state["maximum_temperature_xz"], reference["maximum_temperature_xz"])
    checks["thermal"] = thermal["passed"]
    return {"passed": bool(all(checks.values())), "checks": checks,
            "boundary_max_abs": boundary_error, "thermal": thermal,
            "expected_variant_score": expected_score}


def validate_small_state(state, event_shape):
    expected = {"q": ((12,), np.float32), "power_W": ((134,), np.float32),
                "boundary": ((101, 499), np.float32),
                "maximum_temperature_xz": ((50, 260), np.float32),
                "fired": (event_shape, np.bool_), "blocked": (event_shape, np.bool_)}
    for key, (shape, dtype) in expected.items():
        a = np.asarray(state[key])
        if a.shape != shape or a.dtype != dtype or not np.isfinite(a).all():
            raise RuntimeError(f"STOP: invalid saved state field {key}: {a.shape}/{a.dtype}")
    for key in ("total_loss", "style_raw", "content_raw"):
        if not np.isfinite(state[key]):
            raise RuntimeError(f"STOP: nonfinite {key}")


def endpoint_updates(best_update):
    return tuple(dict.fromkeys(u for u in (int(best_update), NUM_UPDATES) if u != 0))


def run(args):
    import jax
    import jax.numpy as jnp
    import optax
    from src.pf.ss316l_design import roi_vgg_design as roi
    from src.pf.vgg_design import vgg_bridge

    if jax.config.jax_enable_x64 or jax.devices()[0].platform != "gpu":
        raise RuntimeError("STOP: frozen global-FP32 GPU execution required")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != PHYSICAL_GPU[args.variant]:
        raise RuntimeError("STOP: variant is not bound to its specified physical GPU")
    root, output = Path(args.ab_root).resolve(), Path(args.output_dir).resolve()
    paths = {name: output / name for name in ("reports", "numpy", "checkpoints")}
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    summary = {"complete": False, "status": "building", "variant": args.variant,
               "source_commit": args.source_commit, "scientific_source_commit": SCIENTIFIC_COMMIT,
               "evaluated_states": 0, "completed_updates": 0,
               "counts": {"value_gradient_attempts": 0, "value_gradient_completed": 0,
                          "terminal_forward_attempts": 0, "terminal_forward_completed": 0,
                          "slice_thermal_attempts": 0, "slice_thermal_completed": 0,
                          "endpoint_forward_attempts": 0, "endpoint_forward_completed": 0}}

    def persist():
        summary["updated_at_unix"] = time.time()
        base._atomic_json(paths["reports"] / "summary.json", summary)

    persist()
    cfg = json.loads((root / "runs/01_gpu0_rectangular/reports/run_config.json").read_text())
    if cfg["source_commit"] != SCIENTIFIC_COMMIT:
        raise RuntimeError("STOP: unexpected scientific baseline")
    prior = Path(args.diagnostic_root).resolve()
    reference = geometry.read_arrays(prior / "numpy/u0.npz")
    scores = json.loads(Path(args.preflight_scores).read_text())
    expected_score = scores["variants"][args.variant]["u0"]
    ns = SimpleNamespace(initial_tesr=cfg["candidate"]["path"], target_archive=cfg["target"]["path"],
                         baseline_archive=cfg["baseline"]["path"], normalizer_archive=cfg["normalizers"]["path"],
                         source_commit=SCIENTIFIC_COMMIT, roi_mode="rectangular", startup_only=False)
    experiment = normalized._build_experiment(ns, compile_gradient=True)
    rebuilt = base._jsonable(normalized._configuration(ns, experiment))
    for key, value in rebuilt.items():
        if key not in ("CUDA_VISIBLE_DEVICES", "device") and value != cfg[key]:
            raise RuntimeError(f"STOP: frozen configuration changed: {key}")
    variant = VARIANTS[args.variant]
    vgg_bridge.configure(experiment["target_boundary_rectangular"][None], device="cpu", microbatch=1,
                         vertical_flip=True, preprocessing="native", **variant)
    config = {**rebuilt, "source_commit": args.source_commit, "scientific_source_commit": SCIENTIFIC_COMMIT,
              "variant": args.variant, "vgg": vgg_bridge.metadata(),
              "optimizer": {**rebuilt["optimizer"], "updates": NUM_UPDATES}}
    base._atomic_json(paths["reports"] / "run_config.json", config)
    summary["configuration"] = config
    shape, index = experiment["shape"], int(experiment["problem"]["xz_index"])
    bbox = tuple(cfg["loss"]["fixed_bbox"])
    if tuple(reference["shape_zyx"]) != shape or int(reference["xz_index"]) != index:
        raise RuntimeError("STOP: saved u0 observation shape/index changed")
    basis = experiment["basis_device"]
    power_fn = jax.jit(lambda q: 700 * (basis @ q))
    points = np.asarray(experiment["problem"]["centroids"]).reshape((*shape, 3))[:, index:index + 1].reshape((-1, 3))
    if experiment["problem"]["thermal_kernel"] != "separable":
        raise RuntimeError("STOP: frozen separable kernel required")
    temperature = roi.make_differentiable_temperature(points, 134, kernel="separable",
                        shape_zyx=(shape[0], 1, shape[2]), fixed_velocity_mm_per_s=700.0)
    thermal = jax.jit(lambda power: geometry.streaming_maximum(temperature, power, cfg["physics"]["n_steps"])[0].reshape((50, 260)))
    optimizer = optax.adam(0.01, b1=0.9, b2=0.999, eps=1e-8)
    q = jnp.asarray(experiment["initial_coefficients"], dtype=jnp.float32)
    optimizer_state = optimizer.init(q)
    state_rows, update_rows, q_history = [], [], []
    best_loss, best_update = np.inf, None
    summary["status"] = "optimizing"
    persist()

    for update in range(NUM_UPDATES + 1):
        gradient = None
        kind = "value_gradient" if update < NUM_UPDATES else "terminal_forward"
        summary["active_update"] = update
        summary["counts"][f"{kind}_attempts"] += 1
        persist()
        executable = experiment["gradient_compiled"] if update < NUM_UPDATES else experiment["forward_compiled"]
        result, runtime = base._run_compiled(executable, q)
        if update < NUM_UPDATES:
            (value_device, aux_device), gradient = result
        else:
            value_device, aux_device = result
        value = float(jax.device_get(value_device))
        auxiliary = jax.device_get(aux_device)
        summary["counts"][f"{kind}_completed"] += 1
        q_host, power = (np.asarray(jax.device_get(a)) for a in (q, power_fn(q)))
        row = normalized._state_record(update, "rectangular", q_host, power, value, auxiliary, runtime)
        row["variant"] = args.variant
        bad = normalized._invalid_state_reasons(row, q_host, None if gradient is None else jax.device_get(gradient))
        if bad:
            normalized._record_fail_closed(paths["reports"] / "failure.json", update, row, bad)
            raise RuntimeError(f"STOP: invalid u{update}: {bad}")
        summary["counts"]["slice_thermal_attempts"] += 1
        persist()
        maximum, thermal_seconds = base._run_compiled(thermal, power)
        summary["counts"]["slice_thermal_completed"] += 1
        state = {"schema_version": np.asarray(1, np.int32), "update": np.asarray(update, np.int32),
                 "variant": np.asarray(args.variant), "shape_zyx": np.asarray(shape, np.int32),
                 "xz_index": np.asarray(index, np.int32), "spacing_mm": reference["spacing_mm"],
                 "q": q_host, "power_W": power, "boundary": np.asarray(auxiliary["rectangular_boundary"]),
                 "maximum_temperature_xz": np.asarray(jax.device_get(maximum)),
                 "total_loss": np.asarray(value_device), "style_raw": np.asarray(auxiliary["style_raw"]),
                 "content_raw": np.asarray(auxiliary["content_raw"]),
                 "fired": np.asarray(auxiliary["fired"]), "blocked": np.asarray(auxiliary["blocked"]),
                 **{key: np.asarray(auxiliary[key]) for key in geometry.HEALTH}}
        validate_small_state(state, reference["fired"].shape)
        geometry.save_arrays(paths["numpy"] / f"u{update:02d}.npz", state)
        if update == 0:
            gate = startup_gate(state, reference, expected_score, bbox, cfg["loss"]["boundary_beta"])
            summary["startup_gate"] = gate
            persist()
            if not gate["passed"]:
                raise RuntimeError(f"STOP: u0 startup parity failed: {gate}")
        if value < best_loss:
            best_loss, best_update = value, update
            normalized._save_checkpoint(paths["checkpoints"] / "best.npz", q, optimizer_state, update, value)
        row.update(best_update_so_far=best_update, best_loss_so_far=best_loss,
                   thermal_runtime_seconds=thermal_seconds)
        state_rows.append(row)
        q_history.append(q_host.copy())
        update_row = None
        if update < NUM_UPDATES:
            raw_updates, optimizer_state = optimizer.update(gradient, optimizer_state, q)
            raw_next = optax.apply_updates(q, raw_updates)
            projection = normalized.projection_diagnostics(q_host, np.asarray(jax.device_get(raw_next)))
            next_q = jnp.clip(raw_next, 0.0, 1.0)
            if not np.isfinite(np.asarray(jax.device_get(next_q))).all():
                raise RuntimeError("STOP: nonfinite Adam update")
            gradient_host = np.asarray(jax.device_get(gradient))
            next_power = np.asarray(jax.device_get(power_fn(next_q)))
            delta_power = next_power - power
            delta_q = np.asarray(jax.device_get(next_q)) - q_host
            update_row = normalized._update_record(update, gradient_host, projection)
            update_row.update(predicted_delta_loss=float(gradient_host.astype(np.float64) @ delta_q.astype(np.float64)),
                              delta_P_l2_W=float(np.linalg.norm(delta_power.astype(np.float64))), variant=args.variant)
            geometry.save_arrays(paths["numpy"] / f"update_{update:02d}.npz",
                                 {"schema_version": np.asarray(1, np.int32), "from_update": np.asarray(update, np.int32),
                                  "gradient_q": gradient_host, "adam_updates_q": np.asarray(jax.device_get(raw_updates)),
                                  "raw_next_q": np.asarray(jax.device_get(raw_next)), "next_q": np.asarray(jax.device_get(next_q)),
                                  "projection_correction_q": np.asarray(jax.device_get(next_q - raw_next)),
                                  "delta_q": delta_q, "delta_P_W": delta_power, "next_power_W": next_power})
            update_rows.append(update_row)
            q = next_q
        normalized._save_checkpoint(paths["checkpoints"] / "latest.npz", q, optimizer_state,
                                    min(update + 1, NUM_UPDATES), value if update == NUM_UPDATES else None)
        base._atomic_csv(paths["reports"] / "states.csv", state_rows, tuple(state_rows[0]))
        if update_rows:
            base._atomic_csv(paths["reports"] / "updates.csv", update_rows, tuple(update_rows[0]))
        summary.update(evaluated_states=len(state_rows), completed_updates=len(update_rows), best_update=best_update,
                       best_loss=best_loss, last_state=row)
        persist()
        normalized._print_state_and_update(row, update_row)

    if len(state_rows) != 11 or len(update_rows) != 10:
        raise RuntimeError("STOP: expected 11 states and 10 updates")
    summary["status"] = "archiving"
    persist()
    old_archive = normalized.load_morphology_archive(root / "runs/01_gpu0_rectangular/numpy/morphology_forward_states.npz")
    if old_archive["eta"].dtype != np.float32 or old_archive["maximum_temperature"].dtype != np.float32:
        raise RuntimeError("STOP: frozen full archive dtype mismatch")
    if old_archive["shape_zyx"] != shape or old_archive["xz_index"] != index:
        raise RuntimeError("STOP: frozen full archive observation mismatch")
    initial = {"eta": old_archive["eta"][0], "maximum_temperature": old_archive["maximum_temperature"][0]}
    initial_boundary = boundary_from_xz(initial["eta"].reshape((*shape, -1))[:, index], bbox, cfg["loss"]["boundary_beta"])
    if not np.allclose(initial_boundary, geometry.read_arrays(paths["numpy"] / "u00.npz")["boundary"], rtol=0, atol=1e-6):
        raise RuntimeError("STOP: frozen Initial archive does not match u0")
    initial_thermal = geometry.temperature_parity(initial["maximum_temperature"].reshape(shape)[:, index], reference["maximum_temperature_xz"])
    if not initial_thermal["passed"] or not np.array_equal(old_archive["candidate_q"][0], reference["q"]):
        raise RuntimeError("STOP: frozen Initial archive process/temperature mismatch")
    states_by_update = {0: initial}
    del old_archive
    for update in endpoint_updates(best_update):
        summary["counts"]["endpoint_forward_attempts"] += 1
        persist()
        states, runtimes = base._hard_forward_states(experiment, [q_history[update]])
        result = states[0]
        summary["counts"]["endpoint_forward_completed"] += 1
        saved = geometry.read_arrays(paths["numpy"] / f"u{update:02d}.npz")
        full_boundary = boundary_from_xz(np.asarray(result["eta"]).reshape((*shape, -1))[:, index], bbox, cfg["loss"]["boundary_beta"])
        check = geometry.temperature_parity(np.asarray(result["maximum_temperature"]).reshape(shape)[:, index], saved["maximum_temperature_xz"])
        if not check["passed"] or not np.allclose(full_boundary, saved["boundary"], rtol=0, atol=1e-6):
            raise RuntimeError(f"STOP: endpoint u{update} differs from retained optimization state")
        if not np.array_equal(result["state"].fired, saved["fired"]) or not np.array_equal(result["blocked"], saved["blocked"]):
            raise RuntimeError(f"STOP: endpoint u{update} event vectors changed")
        states_by_update[update] = result
        summary.setdefault("endpoint_checks", {})[str(update)] = {**check, "seconds": runtimes[0]}
        persist()
    target = {"eta": experiment["target"]["eta"], "maximum_temperature": experiment["target"]["maximum_temperature"]}
    experiment["best_update"] = best_update
    panels = (("Initial u0", "initial", states_by_update[0]), (f"Best u{best_update}", "best", states_by_update[best_update]),
              ("Final u10", "final", states_by_update[10]), ("Target", "target", target))
    normalized.save_morphology_archive(paths["numpy"] / "morphology_forward_states.npz", experiment, panels,
                                      [q_history[i] for i in (0, best_update, 10)], final_update=10)
    summary.update(complete=True, software_valid=True, status="complete", morphology_forward_states=str(paths["numpy"] / "morphology_forward_states.npz"))
    persist()
    print(json.dumps({"event": "complete", "variant": args.variant, "best_update": best_update,
                      "best_loss": best_loss, "counts": summary["counts"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ab-root", required=True)
    parser.add_argument("--diagnostic-root", required=True)
    parser.add_argument("--preflight-scores", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--variant", choices=tuple(VARIANTS), required=True)
    parser.add_argument("--source-commit", required=True)
    args = parser.parse_args()
    output = Path(args.output_dir).resolve()
    if output.exists() and any(p.is_file() and p != output / "logs/run.log" for p in output.rglob("*")):
        raise FileExistsError(f"refusing to overwrite {output}")
    try:
        run(args)
    except Exception as error:
        path = Path(args.output_dir) / "reports/summary.json"
        summary = json.loads(path.read_text()) if path.exists() else {"variant": args.variant}
        summary.update(complete=False, status="STOP", error=f"{type(error).__name__}: {error}", updated_at_unix=time.time())
        base._atomic_json(path, summary)
        raise


if __name__ == "__main__":
    main()
