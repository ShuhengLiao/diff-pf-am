"""Frozen Style/path attribution and a gated melt-Dice first-step diagnostic."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np


SOURCE_COMMIT = "2218f8147a1372d9c99bc94188a7bcc6c1e7a704"
PRIOR_COMMIT = "39072138e163f27262d494e1ecbb49650b33e475"
LOSS_TOL = 1e-5
POWER_TOL_W = 1e-3
HEALTH = ("finite", "overflow_count", "invalid_time_count", "ordering_error_count")


def read_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def save_arrays(path, arrays):
    from src.pf.tasks.stochastic_gradient import run_bspline_roi_design_10step_2um as base

    base._atomic_savez(path, **arrays)
    actual = read_arrays(path)
    if set(actual) != set(arrays):
        raise RuntimeError("archive field mismatch")
    for key, value in arrays.items():
        expected = np.asarray(value)
        equal = np.array_equal(actual[key], expected, equal_nan=True) if expected.dtype.kind in "fc" else np.array_equal(actual[key], expected)
        if actual[key].dtype != expected.dtype or actual[key].shape != expected.shape or not equal:
            raise RuntimeError(f"archive round-trip mismatch: {key}")


def terminal_pairing(eta, weighted_cotangent):
    import jax.numpy as jnp

    return jnp.vdot(eta, weighted_cotangent)


def geometry_loss(maximum_temperature, target_mask, bbox):
    from src.pf.ss316l_design.roi_vgg_design import melt_soft_mask, soft_dice_loss

    z0, z1, x0, x1 = bbox
    candidate = melt_soft_mask(maximum_temperature[z0:z1, x0:x1], tau_K=2.0)
    return soft_dice_loss(candidate, target_mask[z0:z1, x0:x1], epsilon=1e-8)


def streaming_maximum(temperature, process, n_steps):
    """Use the hard solver's sequential maximum, including steps 0 and n."""
    import jax
    import jax.numpy as jnp

    initial = temperature(0, process)

    def step(carry, index):
        maximum, peak = carry
        current = temperature(index, process)
        # Earliest peak is diagnostic only; AD follows jnp.maximum itself.
        return (jnp.maximum(maximum, current), jnp.where(current > maximum, index, peak)), None

    return jax.lax.scan(step, (initial, jnp.zeros(initial.shape, jnp.int32)),
                        jnp.arange(1, n_steps + 1, dtype=jnp.int32))[0]


def power_gate(power0, power1, fit_power):
    p0, p1, fit = (np.asarray(x, np.float64) for x in (power0, power1, fit_power))
    delta = p1 - p0
    middle = len(delta) // 2
    before = float(np.sqrt(np.mean((p0 - fit)**2)))
    after = float(np.sqrt(np.mean((p1 - fit)**2)))
    front, back = float(delta[:middle].mean()), float(delta[middle:].mean())
    return {"front_delta_W": front, "back_delta_W": back,
            "fit_rms_before_W": before, "fit_rms_after_W": after,
            "passed": bool(front > POWER_TOL_W and back < -POWER_TOL_W and after < before - POWER_TOL_W)}


def temperature_parity(actual, reference):
    actual, reference = np.asarray(actual), np.asarray(reference)
    if actual.shape != reference.shape or actual.dtype != np.float32 or reference.dtype != np.float32:
        raise RuntimeError("thermal state shape/dtype differs")
    delta = np.abs(actual.astype(np.float64) - reference.astype(np.float64))
    tolerance = 16 * np.spacing(np.abs(reference)).astype(np.float64)
    return {"max_abs_K": float(delta.max()), "rms_K": float(np.sqrt(np.mean(delta**2))),
            "max_ulp": float(np.max(delta / (tolerance / 16))),
            "passed": bool(np.all(np.isfinite(actual)) and np.all(delta <= tolerance))}


def run(args):
    os.environ["JAX_ENABLE_X64"] = "0"
    import jax
    import jax.numpy as jnp
    import optax
    from src.pf.tasks.stochastic_gradient import run_normalized_bspline_roi_design_50step_2um as normalized
    from src.pf.gaussian_nucleation.hard_v2.backward_solver import make_hard_v2_backward_forward
    from src.pf.ss316l_design import roi_vgg_design as roi
    from src.pf.vgg_design import vgg_bridge

    if jax.config.jax_enable_x64 or jax.devices()[0].platform != "gpu":
        raise RuntimeError("STOP: frozen FP32 GPU environment required")
    base = normalized.base
    root, prior, output = (Path(x).resolve() for x in (args.ab_root, args.diagnostic_root, args.output_dir))
    if output.exists() and any(p.name != "logs" for p in output.iterdir()):
        raise FileExistsError(output)
    reports, arrays_dir = output / "reports", output / "numpy"
    reports.mkdir(parents=True)
    arrays_dir.mkdir()
    old = json.loads((prior / "reports/summary.json").read_text())
    cfg = json.loads((root / "runs/01_gpu0_rectangular/reports/run_config.json").read_text())
    if not old["complete"] or old["scientific_source_commit"] != SOURCE_COMMIT or old["diagnostic_source_commit"] != PRIOR_COMMIT or old["configuration"] != cfg:
        raise RuntimeError("STOP: prior provenance/configuration mismatch")
    ns = SimpleNamespace(initial_tesr=cfg["candidate"]["path"], target_archive=cfg["target"]["path"],
        baseline_archive=cfg["baseline"]["path"], normalizer_archive=cfg["normalizers"]["path"],
        source_commit=SOURCE_COMMIT, roi_mode="rectangular", startup_only=False)
    experiment = normalized._build_experiment(ns, compile_gradient=False)
    rebuilt = base._jsonable(normalized._configuration(ns, experiment))
    for key, value in rebuilt.items():
        if key not in ("CUDA_VISIBLE_DEVICES", "device") and value != cfg[key]:
            raise RuntimeError(f"STOP: rebuilt contract differs: {key}")
    shape = experiment["shape"]
    index = int(experiment["target"]["xz_index"])
    bbox = tuple(cfg["loss"]["fixed_bbox"])
    liquidus = float(experiment["target"]["liquidus_temperature"])
    if liquidus != roi.LIQUIDUS_TEMPERATURE_K:
        raise RuntimeError("STOP: melt mask liquidus differs from target")
    old_rows = old["responses"]
    names = list(dict.fromkeys(row["name"] for row in old_rows))
    states = {name: read_arrays(prior / f"numpy/{name}.npz") for name in names}
    if len(states) != 9:
        raise RuntimeError("expected exactly nine retained states")
    center = states["u0"]
    cot = read_arrays(prior / "numpy/cotangents.npz")["A_style_eta"]
    if cot.shape != center["eta_xz"].shape or cot.dtype != np.float32 or not np.isfinite(cot).all():
        raise RuntimeError("invalid saved weighted Style cotangent")
    for state in states.values():
        if tuple(state["shape_zyx"]) != tuple(shape) or int(state["xz_index"]) != index or state["eta_xz"].dtype != np.float32:
            raise RuntimeError("retained state contract differs")
    basis = experiment["basis_device"]
    basis_host = np.asarray(basis, np.float64)
    target_temperature = experiment["target"]["maximum_temperature"].reshape(shape)[:, index, :]
    target_mask = roi.melt_soft_mask(jnp.asarray(target_temperature), tau_K=2.0)
    geometry = jax.jit(lambda t: geometry_loss(t, target_mask, bbox))
    losses = {name: float(geometry(jnp.asarray(s["maximum_temperature_xz"]))) for name, s in states.items()}
    response_rows = [{**r, "geometry_loss": losses[r["name"]], "delta_geometry": losses[r["name"]] - losses["u0"]} for r in old_rows]
    report = {"complete": False, "scientific_source_commit": SOURCE_COMMIT,
        "diagnostic_source_commit": os.environ.get("DIAGNOSTIC_SOURCE_COMMIT"), "prior_diagnostic": str(prior),
        "configuration": cfg, "actual_device": str(jax.devices()[0]), "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "style_backward_calls": 0, "geometry_gradient_calls": 0, "thermal_primal_calls": 0, "new_hard_forward_calls": 0,
        "geometry": {"bbox": bbox, "tau_K": 2.0, "epsilon": 1e-8, "liquidus_K": liquidus, "loss_tolerance": LOSS_TOL},
        "gradient_arithmetic": "physical arrays float32; differences and projection accumulation float64",
        "geometry_gate": {"plus_delta": losses["target_fit_plus_01"] - losses["u0"],
                          "minus_delta": losses["target_fit_minus_01"] - losses["u0"]}}
    report["geometry_gate"]["passed"] = bool(report["geometry_gate"]["plus_delta"] < -LOSS_TOL and report["geometry_gate"]["minus_delta"] > LOSS_TOL)

    def persist():
        base._atomic_json(reports / "summary.json", report)
        base._atomic_csv(reports / "responses.csv", response_rows, tuple(dict.fromkeys(k for row in response_rows for k in row)))

    base._atomic_json(reports / "run_config.json", report)
    persist()
    print(json.dumps({"geometry_gate": report["geometry_gate"], "geometry_old_states": losses}), flush=True)
    physics = cfg["physics"]
    gradients = {}
    for label, stopped in (("style_total", False), ("style_event", True)):
        forward = make_hard_v2_backward_forward(experiment["problem"], n_steps=physics["n_steps"], capacity=physics["capacity"],
            backward_kind=physics["backward_kind"], q_occ_max=physics["q_occ_max"], remat_chunk_steps=physics["remat_chunk_steps"],
            remat_mode=physics["remat_mode"], remat_inner_steps=physics["remat_inner_steps"],
            remat_chunks_per_block=physics["remat_chunks_per_block"], pf_integrator="custom_vjp",
            fixed_pf_parameters=experiment["parameters"], stop_pf_temperature_gradient=stopped)

        def objective(p):
            state = forward(p, experiment["parameters"])
            eta = state["eta"].reshape((*shape, state["eta"].shape[-1]))[:, index, :, :]
            return terminal_pairing(eta, jnp.asarray(cot)), {"eta_xz": eta, **{k: state[k] for k in HEALTH}}

        print(f"compiling backward {label}", flush=True)
        compiled = jax.jit(jax.value_and_grad(objective, has_aux=True)).lower(jnp.asarray(center["power_W"])).compile()
        report["style_backward_calls"] += 1
        persist()
        ((_, aux), gp), seconds = base._run_compiled(compiled, jnp.asarray(center["power_W"]))
        aux = jax.device_get(aux)
        gp = np.asarray(gp)
        parity = float(np.max(np.abs(aux["eta_xz"] - center["eta_xz"])))
        save_arrays(arrays_dir / f"backward_{label}.npz", {"gradient_P": gp, "gradient_q": np.asarray(700 * (basis.T @ jnp.asarray(gp))),
            "eta_xz": aux["eta_xz"], "stop_pf_temperature_gradient": np.asarray(stopped), **{k: np.asarray(aux[k]) for k in HEALTH}})
        report.setdefault("backward", {})[label] = {"seconds": seconds, "eta_max_abs_difference": parity,
            **{k: bool(aux[k]) if k == "finite" else int(aux[k]) for k in HEALTH}}
        persist()
        if not np.isfinite(gp).all() or not bool(aux["finite"]) or any(int(aux[k]) for k in HEALTH[1:]) or parity > 1e-6:
            raise RuntimeError(f"STOP: invalid backward or primal mismatch: {label}")
        gradients[label] = gp.astype(np.float64)
        print(json.dumps({"backward": label, **report["backward"][label]}), flush=True)
        del compiled, forward
        jax.clear_caches()
    total = read_arrays(prior / "numpy/backward_total.npz")["gradient_P"].astype(np.float64)
    event = read_arrays(prior / "numpy/backward_event_time.npz")["gradient_P"].astype(np.float64)
    parts = {"Style_event": gradients["style_event"], "Style_temperature": gradients["style_total"] - gradients["style_event"],
             "Content_event": event - gradients["style_event"],
             "Content_temperature": (total - event) - (gradients["style_total"] - gradients["style_event"])}
    qparts = {key: 700 * (basis_host.T @ value) for key, value in parts.items()}
    save_arrays(arrays_dir / "four_components.npz", {**{f"{k}_P": v for k, v in parts.items()}, **{f"{k}_q": v for k, v in qparts.items()}})
    contributions = [{"name": name, **{k: float(g @ (s["q"].astype(np.float64) - center["q"])) for k, g in qparts.items()}}
                     for name, s in states.items() if name != "u0"]
    control_rows = [{"control": i + 1, **{k: float(g[i]) for k, g in qparts.items()},
        "total": float(sum(g[i] for g in qparts.values())),
        "original_delta_q": float(states["adam_A_plus_1"]["q"][i]) - float(center["q"][i])} for i in range(12)]
    base._atomic_csv(reports / "direction_attribution.csv", contributions, tuple(contributions[0]))
    base._atomic_csv(reports / "control_attribution.csv", control_rows, tuple(control_rows[0]))
    report["attribution"] = contributions
    report["component_closure_P_max_abs"] = float(np.max(np.abs(sum(parts.values()) - total)))
    persist()
    if not report["geometry_gate"]["passed"]:
        report.update(complete=True, geometry_status="old_0.7W_signal_not_supported")
        persist()
        print(json.dumps({"complete": True, "geometry_status": report["geometry_status"]}), flush=True)
        return

    points = np.asarray(experiment["problem"]["centroids"]).reshape((*shape, 3))[:, index:index + 1, :, :].reshape((-1, 3))
    if experiment["problem"]["thermal_kernel"] != "separable":
        raise RuntimeError("STOP: frozen separable kernel required")
    temperature = roi.make_differentiable_temperature(points, len(center["power_W"]), kernel="separable",
        shape_zyx=(shape[0], 1, shape[2]), fixed_velocity_mm_per_s=physics["fixed_velocity_mm_per_s"])

    def thermal_objective(q):
        maximum, peak = streaming_maximum(temperature, 700 * (basis @ q), physics["n_steps"])
        maximum = maximum.reshape((shape[0], shape[2]))
        return geometry(maximum), {"maximum_temperature_xz": maximum, "peak_step_xz": peak.reshape(maximum.shape)}

    thermal = jax.jit(thermal_objective)
    thermal_states = {}
    for name in ("u0", "target_fit_plus_01"):
        (loss, auxiliary), seconds = base._run_compiled(thermal, jnp.asarray(states[name]["q"]))
        auxiliary = jax.device_get(auxiliary)
        report["thermal_primal_calls"] += 1
        thermal_states[name] = auxiliary
        check = {**temperature_parity(auxiliary["maximum_temperature_xz"], states[name]["maximum_temperature_xz"]),
                 "loss_abs_difference": abs(float(loss) - losses[name]), "seconds": seconds}
        save_arrays(arrays_dir / f"thermal_{name}.npz", auxiliary)
        report.setdefault("thermal_parity", {})[name] = check
        persist()
        if not check["passed"] or check["loss_abs_difference"] > LOSS_TOL:
            report.update(complete=True, geometry_status="STOP_thermal_parity")
            persist()
            print(json.dumps({"geometry_status": report["geometry_status"], "check": check}), flush=True)
            return
    report["thermal_peak_step_changes"] = int(np.count_nonzero(thermal_states["u0"]["peak_step_xz"] != thermal_states["target_fit_plus_01"]["peak_step_xz"]))
    print("compiling geometry jacfwd", flush=True)
    (gq, auxiliary), seconds = base._run_compiled(jax.jit(jax.jacfwd(thermal_objective, has_aux=True)), jnp.asarray(center["q"]))
    gq = np.asarray(gq)
    report["geometry_gradient_calls"] += 1
    if not np.isfinite(gq).all():
        raise RuntimeError("STOP: nonfinite geometry gradient")
    report["geometry_gradient_seconds"] = seconds
    save_arrays(arrays_dir / "geometry_gradient.npz", {"gradient_q": gq})
    for row in response_rows:
        row["geometry_predicted_delta"] = float(gq.astype(np.float64) @ (states[row["name"]]["q"].astype(np.float64) - center["q"]))
    q0 = jnp.asarray(center["q"])
    optimizer = optax.adam(learning_rate=0.01, b1=0.9, b2=0.999, eps=1e-8)
    update, _ = optimizer.update(jnp.asarray(gq), optimizer.init(q0), q0)
    raw = optax.apply_updates(q0, update)
    q1 = jnp.clip(raw, 0.0, 1.0)
    p1 = np.asarray(700 * (basis @ q1))
    fit = json.loads(Path(old["fit_summary"]).read_text())
    fit_power = np.asarray(700 * (basis @ jnp.asarray(np.asarray(fit["power_fit"]["coefficients_W"]) / 700, jnp.float32)))
    report["adam_power_gate"] = power_gate(center["power_W"], p1, fit_power)
    save_arrays(arrays_dir / "geometry_adam_step.npz", {"q0": center["q"], "gradient_q": gq, "raw_q1": np.asarray(raw),
        "q1": np.asarray(q1), "delta_q": np.asarray(q1) - center["q"], "power_W": p1, "delta_power_W": p1 - center["power_W"],
        "projection_correction": np.asarray(q1 - raw), "fit_power_W": fit_power})
    report["adam_step"] = {"q1": np.asarray(q1).tolist(), "control_delta_W": (700 * (np.asarray(q1) - center["q"])).tolist(),
                           "projection_max_abs": float(jnp.max(jnp.abs(q1 - raw)))}
    persist()
    print(json.dumps({"adam_power_gate": report["adam_power_gate"], "adam_step": report["adam_step"]}), flush=True)
    if not report["adam_power_gate"]["passed"]:
        report.update(complete=True, geometry_status="adam_power_direction_not_supported")
        persist()
        return
    (new_loss, new_aux), seconds = base._run_compiled(thermal, q1)
    new_aux = jax.device_get(new_aux)
    report["thermal_primal_calls"] += 1
    if not np.isfinite(float(new_loss)) or not np.isfinite(new_aux["maximum_temperature_xz"]).all():
        raise RuntimeError("STOP: invalid candidate thermal response")
    save_arrays(arrays_dir / "thermal_geometry_adam.npz", new_aux)
    report["adam_geometry_delta"] = float(new_loss) - losses["u0"]
    if report["adam_geometry_delta"] >= -LOSS_TOL:
        report.update(complete=True, geometry_status="adam_thermal_dice_not_supported")
        persist()
        return
    del thermal
    jax.clear_caches()
    print("running sole new hard forward", flush=True)
    report["new_hard_forward_calls"] += 1
    persist()
    results, runtimes = base._hard_forward_states(experiment, [np.asarray(q1)])
    result = results[0]
    new = {"schema_version": np.asarray(1, np.int32), "state_role": np.asarray("geometry_adam"),
        "shape_zyx": np.asarray(shape, np.int32), "xz_index": np.asarray(index, np.int32), "spacing_mm": center["spacing_mm"],
        "q": np.asarray(q1), "power_W": p1,
        "eta_xz": result["eta"].reshape((*shape, result["eta"].shape[-1]))[:, index, :, :],
        "maximum_temperature_xz": result["maximum_temperature"].reshape(shape)[:, index, :],
        **{k: np.asarray(result[k]) for k in HEALTH}, "fired": np.asarray(result["state"].fired), "blocked": np.asarray(result["blocked"])}
    save_arrays(arrays_dir / "geometry_adam.npz", new)
    report["new_hard_seconds"] = runtimes[0]
    check = temperature_parity(new_aux["maximum_temperature_xz"], new["maximum_temperature_xz"])
    actual_geometry = float(geometry(jnp.asarray(new["maximum_temperature_xz"])))
    report["new_hard_thermal_parity"] = {**check, "loss_abs_difference": abs(actual_geometry - float(new_loss))}
    if not check["passed"] or abs(actual_geometry - float(new_loss)) > LOSS_TOL:
        persist()
        raise RuntimeError("STOP: new hard/thermal parity")
    fixed_roi = np.zeros((shape[0], shape[2]), np.float32)
    z0, z1, x0, x1 = bbox
    fixed_roi[z0:z1, x0:x1] = 1
    raw_boundary = np.asarray(roi.roi_soft_boundary(jnp.asarray(new["eta_xz"]), jnp.asarray(fixed_roi), bbox, beta=cfg["loss"]["boundary_beta"]))
    melted = new["maximum_temperature_xz"] >= liquidus
    target_melt = target_temperature >= liquidus
    for key, mode in (("A", "rectangular"), ("B", "target-melt-masked")):
        boundary = base.apply_roi_mode(raw_boundary, experiment["edge_support"], mode)
        target_boundary = base.apply_roi_mode(experiment["target_boundary_rectangular"], experiment["edge_support"], mode)
        roi.configure_vgg_target(target_boundary, device="cpu", vertical_flip=True, preprocessing="native")
        comp = vgg_bridge.components_np(boundary[None])
        weighted = base.reachability.compose_native_vgg_loss(comp["style"], comp["content"], cfg["normalizers"]["S0"], cfg["normalizers"]["C0"])
        original = next(row for row in old_rows if row["name"] == "u0" and row["roi"] == key)
        response_rows.append({"name": "geometry_adam", "roi": key, **weighted,
            "actual_delta_loss": weighted["weighted_total"] - original["weighted_total"],
            "delta_weighted_style": weighted["weighted_style"] - original["weighted_style"],
            "delta_weighted_content": weighted["weighted_content"] - original["weighted_content"],
            "geometry_loss": actual_geometry, "delta_geometry": actual_geometry - losses["u0"],
            "objective_boundary_mse": float(np.mean((boundary.astype(np.float64) - target_boundary)**2)),
            "target_melt_iou": float(np.count_nonzero(melted & target_melt) / np.count_nonzero(melted | target_melt)),
            "fired_count": int(new["fired"].sum()), "blocked_count": int(new["blocked"].sum()),
            **{k: bool(new[k]) if k == "finite" else int(new[k]) for k in HEALTH}})
    report.update(complete=True, geometry_status="single_hard_candidate_completed")
    persist()
    print(json.dumps({"complete": True, "geometry_status": report["geometry_status"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ab-root", type=Path, required=True)
    parser.add_argument("--diagnostic-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    run(parser.parse_args())
