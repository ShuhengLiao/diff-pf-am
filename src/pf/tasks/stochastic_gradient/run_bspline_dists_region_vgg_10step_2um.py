"""Official DISTS and regional VGG, with actual optimization eta archives."""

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
VARIANTS = ("dists", "region_vgg")
PHYSICAL_GPU = {"dists": "0", "region_vgg": "1"}


def boundary_from_xz(eta_xz, bbox, beta):
    import jax
    import jax.numpy as jnp
    from src.pf.ss316l_design.roi_vgg_design import roi_soft_boundary

    roi = np.zeros(eta_xz.shape[:2], np.float32)
    z0, z1, x0, x1 = bbox
    roi[z0:z1, x0:x1] = 1
    render = jax.jit(lambda eta: roi_soft_boundary(eta, jnp.asarray(roi), bbox, beta=beta))
    return np.asarray(render(jnp.asarray(eta_xz)))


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
    }
    thermal = geometry.temperature_parity(state["maximum_temperature_xz"], reference["maximum_temperature_xz"])
    checks["thermal"] = thermal["passed"]
    return {"passed": bool(all(checks.values())), "checks": checks,
            "boundary_max_abs": boundary_error, "thermal": thermal,
            "expected_variant_score": expected_score}


def validate_small_state(state, event_shape, num_coefficients=12):
    expected = {"q": ((num_coefficients,), np.float32), "power_W": ((134,), np.float32),
                "boundary": ((101, 499), np.float32),
                "maximum_temperature_xz": ((50, 260), np.float32),
                "fired": (event_shape, np.bool_), "blocked": (event_shape, np.bool_)}
    for key, (shape, dtype) in expected.items():
        a = np.asarray(state[key])
        if a.shape != shape or a.dtype != dtype or not np.isfinite(a).all():
            raise RuntimeError(f"STOP: invalid saved state field {key}: {a.shape}/{a.dtype}")
    for key in ("total_loss",):
        if not np.isfinite(state[key]):
            raise RuntimeError(f"STOP: nonfinite {key}")


def state_record(update, q, power, value, auxiliary, runtime, visual):
    health = {k: bool(auxiliary[k]) if k == "finite" else int(auxiliary[k]) for k in geometry.HEALTH}
    row = {"update": update, "variant": visual.kind, "total_loss": value,
           **{k: float(auxiliary[k]) for k in visual.names},
           **health, "software_valid": health["finite"] and all(health[k] == 0 for k in geometry.HEALTH[1:]),
           "fired": int(np.count_nonzero(auxiliary["fired"])),
           "blocked": int(np.count_nonzero(auxiliary["blocked"])),
           "maximum_opportunities": int(auxiliary["maximum_opportunities"]),
           "objective_boundary_mse": float(auxiliary["objective_boundary_mse"]),
           "P_min": float(power.min()), "P_mean": float(power.mean()), "P_max": float(power.max()),
           "P_front_mean": float(power[:67].astype(np.float64).mean()),
           "P_back_mean": float(power[67:].astype(np.float64).mean()),
           "P_front_minus_back": float(power[:67].astype(np.float64).mean() - power[67:].astype(np.float64).mean()),
           "state_runtime_seconds": runtime}
    row.update({f"q_{i:02d}": float(v) for i, v in enumerate(q, 1)})
    row.update({f"P_bin_{i:03d}_W": float(v) for i, v in enumerate(power, 1)})
    return row


def streaming_temperature_maximum(temperature, power, n_steps):
    """Only a running full-domain maximum; no PF state and no time history."""
    import jax
    import jax.numpy as jnp
    def step(maximum, index):
        return jnp.maximum(maximum, temperature(index, power)), None
    return jax.lax.scan(step, temperature(0, power),
                        jnp.arange(1, n_steps + 1, dtype=jnp.int32))[0]


def save_actual_eta(path, eta, small_state):
    values = {"eta": np.asarray(eta), "update": small_state["update"],
              "q": small_state["q"], "power_W": small_state["power_W"],
              "shape_zyx": small_state["shape_zyx"], "xz_index": small_state["xz_index"],
              "spacing_mm": small_state["spacing_mm"],
              "eta_source": np.asarray("actual optimization forward auxiliary output")}
    base._atomic_savez(path, **values)



def run(args, *, num_updates=10, learning_rate=0.01, physical_gpu=None, resume_run=None):
    import jax
    import jax.numpy as jnp
    import optax
    from src.pf.ss316l_design import roi_vgg_design as roi
    from src.pf.vgg_design.dists_region_loss import VisualLoss

    if jax.config.jax_enable_x64 or jax.devices()[0].platform != "gpu":
        raise RuntimeError("STOP: frozen global-FP32 GPU execution required")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != (physical_gpu or PHYSICAL_GPU[args.variant]):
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
                          "full_thermal_attempts": 0, "full_thermal_completed": 0,
                          "endpoint_pf_forward_calls": 0}}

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
    if not scores["implementation_checks"][args.variant]["passed"]:
        raise RuntimeError("STOP: visual implementation checks did not pass")
    gate_path = Path(args.preflight_scores).parent / "image_review.json"
    image_review = json.loads(gate_path.read_text())
    if image_review[args.variant]["decision"] != "pass":
        raise RuntimeError("STOP: visual image review did not pass")
    expected_score = scores["variants"][args.variant]["u0"]
    target_boundary = geometry.read_arrays(Path(args.preflight_scores).parent / "target_boundary.npz")["boundary"]
    visual = VisualLoss(args.variant, target_boundary[None], scales=scores["metadata"][args.variant].get("scales"))
    ns = SimpleNamespace(initial_tesr=cfg["candidate"]["path"], target_archive=cfg["target"]["path"],
                         baseline_archive=cfg["baseline"]["path"], normalizer_archive=cfg["normalizers"]["path"],
                         source_commit=SCIENTIFIC_COMMIT, roi_mode="rectangular", startup_only=False)
    experiment = normalized._build_experiment(ns, compile_gradient=True,
                                               visual_loss=visual.loss, retain_eta=True)
    rebuilt = base._jsonable(normalized._configuration(ns, experiment))
    for key, value in rebuilt.items():
        if key not in ("CUDA_VISIBLE_DEVICES", "device") and value != cfg[key]:
            raise RuntimeError(f"STOP: frozen configuration changed: {key}")
    config = {**rebuilt, "source_commit": args.source_commit, "scientific_source_commit": SCIENTIFIC_COMMIT,
              "variant": args.variant, "visual_loss": visual.metadata,
              "loss": {**rebuilt["loss"], "formula": "DISTS" if args.variant == "dists" else
                       "0.5*S_region/S_region_0 + 1.5*C_region/C_region_0"},
              "optimizer": {**rebuilt["optimizer"], "updates": num_updates, "learning_rate_q": learning_rate}}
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
    optimizer = optax.adam(learning_rate, b1=0.9, b2=0.999, eps=1e-8)
    q = jnp.asarray(experiment["initial_coefficients"], dtype=jnp.float32)
    optimizer_state = optimizer.init(q)
    state_rows, update_rows, q_history = [], [], []
    best_loss, best_update = np.inf, None
    start_update, resume_reference = 0, None
    if resume_run is not None:
        from src.pf.tasks.stochastic_gradient.run_bspline_dists_50step_2um import seed_continuation
        resumed = seed_continuation(Path(resume_run), paths, optimizer)
        q, optimizer_state, state_rows, update_rows, q_history, best_loss, best_update, resume_reference = resumed
        start_update = 10
        config["resume_run"] = str(Path(resume_run).resolve())
        config["resume_update"] = start_update
        base._atomic_json(paths["reports"] / "run_config.json", config)
        summary["resume_run"] = config["resume_run"]
    summary["status"] = "optimizing"
    persist()

    for update in range(start_update, num_updates + 1):
        gradient = None
        kind = "value_gradient" if update < num_updates else "terminal_forward"
        summary["active_update"] = update
        summary["counts"][f"{kind}_attempts"] += 1
        persist()
        executable = experiment["gradient_compiled"] if update < num_updates else experiment["forward_compiled"]
        result, runtime = base._run_compiled(executable, q)
        if update < num_updates:
            (value_device, aux_device), gradient = result
        else:
            value_device, aux_device = result
        value = float(jax.device_get(value_device))
        auxiliary = jax.device_get(aux_device)
        summary["counts"][f"{kind}_completed"] += 1
        persist()
        q_host = np.asarray(jax.device_get(q))
        power = np.asarray(auxiliary["power_W"])
        row = state_record(update, q_host, power, value, auxiliary, runtime, visual)
        bad = normalized._invalid_state_reasons(row, q_host, None if gradient is None else jax.device_get(gradient))
        if bad:
            base._atomic_savez(paths["numpy"] / f"failed_u{update:02d}.npz",
                               q=q_host, power_W=power, eta=np.asarray(auxiliary["eta"]),
                               boundary=np.asarray(auxiliary["rectangular_boundary"]),
                               total_loss=np.asarray(value_device),
                               **{k: np.asarray(auxiliary[k]) for k in geometry.HEALTH})
            normalized._record_fail_closed(paths["reports"] / "failure.json", update, row, bad)
            raise RuntimeError(f"STOP: invalid u{update}: {bad}")
        summary["counts"]["slice_thermal_attempts"] += 1
        persist()
        maximum, thermal_seconds = base._run_compiled(thermal, power)
        summary["counts"]["slice_thermal_completed"] += 1
        persist()
        state = {"schema_version": np.asarray(1, np.int32), "update": np.asarray(update, np.int32),
                 "variant": np.asarray(args.variant), "shape_zyx": np.asarray(shape, np.int32),
                 "xz_index": np.asarray(index, np.int32), "spacing_mm": reference["spacing_mm"],
                 "q": q_host, "power_W": power, "boundary": np.asarray(auxiliary["rectangular_boundary"]),
                 "maximum_temperature_xz": np.asarray(jax.device_get(maximum)),
                 "total_loss": np.asarray(jax.device_get(value_device)),
                 **{k: np.asarray(auxiliary[k]) for k in visual.names},
                 "fired": np.asarray(auxiliary["fired"]), "blocked": np.asarray(auxiliary["blocked"]),
                 **{key: np.asarray(auxiliary[key]) for key in geometry.HEALTH}}
        validate_small_state(state, reference["fired"].shape)
        geometry.save_arrays(paths["numpy"] / f"u{update:02d}.npz", state)
        # Persist actual endpoints before any later archival/temperature failure.
        if update == 0:
            save_actual_eta(paths["numpy"] / "initial_eta.npz", auxiliary["eta"], state)
        if update == num_updates:
            save_actual_eta(paths["numpy"] / "final_eta.npz", auxiliary["eta"], state)
        if value < best_loss:
            save_actual_eta(paths["numpy"] / "best_eta.npz", auxiliary["eta"], state)
        summary["evaluated_states"] = update + 1
        persist()
        if update == 0:
            gate = startup_gate(state, reference, expected_score, bbox, cfg["loss"]["boundary_beta"])
            summary["startup_gate"] = gate
            persist()
            if not gate["passed"]:
                raise RuntimeError(f"STOP: u0 startup parity failed: {gate}")
        if resume_reference is not None and update == start_update:
            from src.pf.tasks.stochastic_gradient.run_bspline_dists_50step_2um import continuation_gate
            gate = continuation_gate(state, resume_reference)
            summary["resume_gate"] = gate
            persist()
            if not gate["passed"]:
                raise RuntimeError(f"STOP: resumed u10 parity failed: {gate}")
        if value < best_loss:
            best_loss, best_update = value, update
            normalized._save_checkpoint(paths["checkpoints"] / "best.npz", q, optimizer_state, update, value)
        row.update(best_update_so_far=best_update, best_loss_so_far=best_loss,
                   thermal_runtime_seconds=thermal_seconds)
        state_rows.append(row)
        q_history.append(q_host.copy())
        update_row = None
        if update < num_updates:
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
                                    min(update + 1, num_updates), value if update == num_updates else None)
        base._atomic_csv(paths["reports"] / "states.csv", state_rows, tuple(state_rows[0]))
        if update_rows:
            base._atomic_csv(paths["reports"] / "updates.csv", update_rows, tuple(update_rows[0]))
        summary.update(evaluated_states=len(state_rows), completed_updates=len(update_rows), best_update=best_update,
                       best_loss=best_loss, last_state=row)
        persist()
        print(json.dumps({"event": "state", "update": update, "variant": args.variant,
                          "loss": value, "components": {k: row[k] for k in visual.names},
                          "best_update": best_update, "best_loss": best_loss,
                          "P_front_mean": row["P_front_mean"], "P_back_mean": row["P_back_mean"],
                          "completed_updates": len(update_rows), "runtime_seconds": runtime}), flush=True)
        del result, auxiliary, aux_device

    if len(state_rows) != num_updates + 1 or len(update_rows) != num_updates:
        raise RuntimeError(f"STOP: expected {num_updates + 1} states and {num_updates} updates")
    summary["status"] = "archiving"
    persist()
    # Reuse only the matched Initial temperature from the old archive, never its eta.
    archive_path = root / "runs/01_gpu0_rectangular/numpy/morphology_forward_states.npz"
    with np.load(archive_path, allow_pickle=False) as old:
        old_temperature = old["maximum_temperature"][0]
        old_q, old_power = old["candidate_q"][0], old["power_schedules_W"][0]
    saved_initial = geometry.read_arrays(paths["numpy"] / "u00.npz")
    initial_matches = (np.array_equal(old_q, saved_initial["q"]) and
                       np.allclose(old_power, saved_initial["power_W"], rtol=0, atol=1e-4) and
                       geometry.temperature_parity(old_temperature.reshape(shape)[:, index],
                                                   saved_initial["maximum_temperature_xz"])["passed"])
    full_thermal = jax.jit(lambda power: streaming_temperature_maximum(
        experiment["problem"]["temperature_for_process"], power, cfg["physics"]["n_steps"]))
    states_by_update, thermal_sources = {}, {}
    actual_paths = {0: "initial_eta.npz", best_update: "best_eta.npz", num_updates: "final_eta.npz"}
    for update in dict.fromkeys((0, best_update, num_updates)):
        retained = geometry.read_arrays(paths["numpy"] / actual_paths[update])
        saved = geometry.read_arrays(paths["numpy"] / f"u{update:02d}.npz")
        eta = retained["eta"]
        if eta.dtype != np.float32 or eta.shape != experiment["target"]["eta"].shape:
            raise RuntimeError("STOP: actual eta shape/dtype changed")
        if not np.array_equal(retained["power_W"], saved["power_W"]):
            raise RuntimeError("STOP: actual eta power association changed")
        full_boundary = boundary_from_xz(eta.reshape((*shape, -1))[:, index], bbox, cfg["loss"]["boundary_beta"])
        if not np.allclose(full_boundary, saved["boundary"], rtol=0, atol=1e-6):
            raise RuntimeError("STOP: read-back actual eta does not reproduce its boundary")
        if update == 0 and initial_matches:
            maximum = old_temperature
            thermal_sources[update] = "matched retained Initial temperature archive"
        else:
            summary["counts"]["full_thermal_attempts"] += 1
            persist()
            maximum, seconds = base._run_compiled(full_thermal, saved["power_W"])
            maximum = np.asarray(jax.device_get(maximum)).reshape(old_temperature.shape)
            summary["counts"]["full_thermal_completed"] += 1
            summary.setdefault("full_thermal_seconds", {})[str(update)] = seconds
            persist()
            thermal_sources[update] = "pure original thermal model, actual FP32 P, sequential Tmax; no PF"
        check = geometry.temperature_parity(maximum.reshape(shape)[:, index], saved["maximum_temperature_xz"])
        summary.setdefault("archive_temperature_checks", {})[str(update)] = check
        persist()
        if not check["passed"]:
            # Preserve the concrete mismatch before stopping.
            base._atomic_savez(paths["numpy"] / f"failed_full_temperature_u{update:02d}.npz",
                               maximum_temperature=maximum, power_W=saved["power_W"])
            raise RuntimeError(f"STOP: full/slice thermal mismatch u{update}: {check}")
        states_by_update[update] = {"eta": eta, "maximum_temperature": maximum}
    target = {"eta": experiment["target"]["eta"], "maximum_temperature": experiment["target"]["maximum_temperature"]}
    experiment["best_update"] = best_update
    panels = (("Initial u0", "initial", states_by_update[0]), (f"Best u{best_update}", "best", states_by_update[best_update]),
              (f"Final u{num_updates}", "final", states_by_update[num_updates]), ("Target", "target", target))
    candidate_updates = (0, best_update, num_updates)
    powers = [geometry.read_arrays(paths["numpy"] / f"u{i:02d}.npz")["power_W"] for i in candidate_updates]
    normalized.save_morphology_archive(paths["numpy"] / "morphology_forward_states.npz", experiment, panels,
                                      [q_history[i] for i in candidate_updates], final_update=num_updates,
                                      candidate_powers=np.stack(powers),
                                      temperature_sources=[thermal_sources[i] for i in candidate_updates] + ["frozen target archive"])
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
