"""One frozen WD+density experiment: actual-u0 smoke, then ten Adam updates."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from src.pf.tasks.stochastic_gradient import run_bspline_dists_region_vgg_10step_2um as shared
from src.pf.vgg_design.local_wd_density_loss import (
    LocalWassersteinDensity, official_consistency, raw_boundary_forward,
)

normalized, base, geometry = shared.normalized, shared.base, shared.geometry
SETTINGS = json.loads(Path(__file__).with_name("local_wd_density_10step_2um.json").read_text())


def read(path):
    return geometry.read_arrays(Path(path))


def event(name, **values):
    print(json.dumps(dict(event=name, **values), allow_nan=False), flush=True)


def baseline_reference(path):
    """Read the formal A u0 constants and already-evaluated u0/u1 controls."""
    summary = json.loads((path / "reports/smoke.json").read_text())
    cfg = json.loads((path / "reports/run_config.json").read_text())
    expected = dict(beta1=0.9, beta2=0.999, epsilon=1e-8, learning_rate_q=0.1, updates=10)
    if not summary["passed"] or any(cfg["optimizer"][k] != v for k, v in expected.items()):
        raise RuntimeError("STOP: expected the passed formal beta1=0.9 WD+density baseline")
    if cfg["variant"] != "local_wd_density" or cfg["visual_loss"]["scales"] != summary["scales"]:
        raise RuntimeError("STOP: baseline loss/normalization record disagrees")
    return dict(summary=summary, config=cfg, u0=read(path / "numpy/u00.npz"),
                gradient=read(path / "numpy/smoke_u0_gradient.npz"),
                u1=read(path / "numpy/u01.npz"))


def initial_parity(state, gradient, first_q, first_power, reference):
    """Compare saved arrays only; this check never evaluates PF."""
    checks, errors = {}, {}
    pairs = {"total_loss": (state["total_loss"], reference["u0"]["total_loss"], 1e-5, 1e-6)}
    for key in ("wd_raw", "wd_normalized", "density_raw", "density_normalized"):
        pairs[key] = (state[key], reference["u0"][key], 1e-5, 1e-6)
    pairs.update(gradient_q=(gradient, reference["gradient"]["gradient_q"], 1e-5, 1e-7),
                 u0_q=(state["q"], reference["u0"]["q"], 0., 1e-6),
                 u0_power=(state["power_W"], reference["u0"]["power_W"], 0., 1e-3),
                 u1_q=(first_q, reference["u1"]["q"], 0., 1e-6),
                 u1_power=(first_power, reference["u1"]["power_W"], 0., 1e-3))
    for key, (actual, expected, rtol, atol) in pairs.items():
        a, b = np.asarray(actual), np.asarray(expected)
        checks[key] = bool(a.shape == b.shape and np.allclose(a, b, rtol=rtol, atol=atol))
        errors[key] = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
    return dict(passed=all(checks.values()), checks=checks, max_absolute_errors=errors,
                loss_rtol=1e-5, loss_atol=1e-6, gradient_rtol=1e-5, gradient_atol=1e-7,
                q_atol=1e-6, power_atol_W=1e-3)


def momentum_diagnostics(gradient, raw_delta, current, next_q, adam_state):
    """Moments are the post-gradient moments used for this exact update."""
    gradient, raw_delta = np.asarray(gradient), np.asarray(raw_delta)
    actual = np.asarray(next_q) - np.asarray(current)
    raw_next = np.asarray(current) + raw_delta
    arrays = dict(adam_mu=np.asarray(adam_state.mu), adam_nu=np.asarray(adam_state.nu),
                  adam_count=np.asarray(adam_state.count), gradient_sign=np.sign(gradient).astype(np.int8),
                  momentum_sign=np.sign(np.asarray(adam_state.mu)).astype(np.int8),
                  adam_update_sign=np.sign(raw_delta).astype(np.int8),
                  actual_update_sign=np.sign(actual).astype(np.int8),
                  momentum_lag=(gradient < 0) & (raw_delta < 0),
                  actual_down_against_gradient=(gradient < 0) & (actual < 0))
    row = {"adam_count": int(arrays["adam_count"]),
           "clipped_low_count": int(np.count_nonzero(raw_next < 0)),
           "post_at_zero_count": int(np.count_nonzero(np.asarray(next_q) == 0)),
           "momentum_lag_count": int(np.count_nonzero(arrays["momentum_lag"])),
           "back_momentum_lag_count": int(np.count_nonzero(arrays["momentum_lag"][6:])),
           "back_actual_down_against_gradient_count": int(np.count_nonzero(arrays["actual_down_against_gradient"][6:]))}
    for name, array in arrays.items():
        if array.ndim:
            row.update({f"{name}_{i:02d}": value.item() for i, value in enumerate(array, 1)})
    return arrays, row


def experiment(args, visual_loss, compile_gradient):
    import jax

    if jax.config.jax_enable_x64 or jax.devices()[0].platform != "gpu":
        raise RuntimeError("STOP: frozen FP32 GPU execution required")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.physical_gpu:
        raise RuntimeError(f"STOP: expected physical GPU {args.physical_gpu}")
    ns = SimpleNamespace(initial_tesr=str(args.input_dir / "seed2_raster.tesr"),
                         target_archive=str(args.input_dir / "target.npz"),
                         baseline_archive=str(args.input_dir / "baseline.npz"),
                         normalizer_archive=str(args.input_dir / "normalizers.npz"),
                         source_commit=SETTINGS["scientific_source_commit"],
                         roi_mode="rectangular", startup_only=False)
    event("building", compile_gradient=compile_gradient)
    result = normalized._build_experiment(ns, compile_gradient=compile_gradient,
                                          visual_loss=visual_loss, retain_eta=True)
    cfg = base._jsonable(normalized._configuration(ns, result))
    reference = json.loads((args.input_dir / "reference_config.json").read_text())
    for key in ("physics", "controller", "roi_mode", "target_melt_mask"):
        if cfg[key] != reference[key]:
            raise RuntimeError(f"STOP: frozen configuration changed: {key}")
    for key in ("fixed_bbox", "boundary_beta", "preprocessing", "vertical_flip"):
        if cfg["loss"][key] != reference["loss"][key]:
            raise RuntimeError(f"STOP: frozen observation changed: {key}")
    for key in ("candidate", "target", "baseline", "normalizers"):
        if cfg[key]["sha256"] != reference[key]["sha256"]:
            raise RuntimeError(f"STOP: frozen input changed: {key}")
    # Actual spatial metadata plus the renderer's face/center coordinate mapping.
    z0, z1, x0, x1 = cfg["loss"]["fixed_bbox"]
    dz, _, dx = 1000 * np.asarray(result["problem"]["config"].spacing)
    h, w = result["target_boundary_objective"].shape
    extent = [x0 * dx, x1 * dx, z0 * dz, z1 * dz]
    sampling = [(extent[1] - extent[0]) / (w - 1), (extent[3] - extent[2]) / (h - 1)]
    np.testing.assert_allclose(extent, SETTINGS["boundary_extent_xz_um"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(sampling, SETTINGS["boundary_sampling_xz_um"], rtol=0, atol=1e-9)
    settings = dict(SETTINGS, physical_gpu=args.physical_gpu,
                    adam=dict(SETTINGS["adam"], b1=args.beta1))
    if args.baseline_output_dir is not None:
        reference = baseline_reference(args.baseline_output_dir)
        for key in ("physics", "controller", "roi_mode", "target_melt_mask"):
            if cfg[key] != reference["config"][key]:
                raise RuntimeError(f"STOP: baseline configuration changed: {key}")
        settings["normalization_source"] = str(args.baseline_output_dir / "reports/smoke.json")
    cfg.update(source_commit=args.source_commit,
               scientific_source_commit=SETTINGS["scientific_source_commit"],
               variant="local_wd_density", experiment=settings,
               runtime_versions={name: importlib.metadata.version(name)
                                 for name in ("jax", "jaxlib", "optax", "torch", "torchvision")})
    cfg["optimizer"].update(updates=10, learning_rate_q=0.1, beta1=args.beta1)
    cfg["loss"]["formula"] = SETTINGS["formula"]
    return result, cfg


def thermal_functions(exp):
    import jax
    from src.pf.ss316l_design import roi_vgg_design as roi

    shape, index = exp["shape"], exp["problem"]["xz_index"]
    points = np.asarray(exp["problem"]["centroids"]).reshape((*shape, 3))[:, index:index + 1].reshape((-1, 3))
    temperature = roi.make_differentiable_temperature(
        points, 134, kernel="separable", shape_zyx=(shape[0], 1, shape[2]), fixed_velocity_mm_per_s=700.0)
    return jax.jit(lambda power: geometry.streaming_maximum(temperature, power, 14167)[0].reshape((50, 260)))


def capture(args, exp, visual, update, q, value, aux, runtime, thermal, gradient=None):
    import jax

    q = np.asarray(jax.device_get(q))
    power = np.asarray(aux["power_W"])
    row = shared.state_record(update, q, power, float(value), aux, runtime, visual)
    row["post_at_zero_count"] = int(np.count_nonzero(q == 0))
    bad = normalized._invalid_state_reasons(row, q, gradient)
    if bad:
        base._atomic_savez(args.output_dir / "numpy" / f"failed_u{update:02d}.npz",
                           q=q, power_W=power, eta=np.asarray(aux["eta"]),
                           boundary=np.asarray(aux["rectangular_boundary"]))
        normalized._record_fail_closed(args.output_dir / "reports/failure.json", update, row, bad)
        raise RuntimeError(f"STOP: invalid u{update}: {bad}")
    maximum, _ = base._run_compiled(thermal, power)
    state = dict(schema_version=np.asarray(1, np.int32), update=np.asarray(update, np.int32),
                 variant=np.asarray(visual.kind), q=q, power_W=power,
                 boundary=np.asarray(aux["rectangular_boundary"]),
                 total_loss=np.asarray(value, np.float32),
                 maximum_temperature_xz=np.asarray(jax.device_get(maximum)),
                 shape_zyx=np.asarray(exp["shape"], np.int32),
                 xz_index=np.asarray(exp["problem"]["xz_index"], np.int32),
                 spacing_mm=np.asarray(exp["problem"]["config"].spacing, np.float64),
                 fired=np.asarray(aux["fired"]), blocked=np.asarray(aux["blocked"]),
                 **{key: np.asarray(aux[key]) for key in (*visual.names, *geometry.HEALTH)})
    shared.validate_small_state(state, exp["problem"]["bank"].site_linear_indices.shape)
    base._atomic_savez(args.output_dir / "numpy" / f"u{update:02d}.npz", **state)
    return state, row


def smoke(args):
    import jax
    import jax.numpy as jnp
    import optax

    if args.output_dir.exists():
        raise FileExistsError(f"refusing existing smoke output: {args.output_dir}")
    for name in ("reports", "numpy", "checkpoints"):
        (args.output_dir / name).mkdir(parents=True)
    reference = None
    if args.baseline_output_dir is not None:
        reference = baseline_reference(args.baseline_output_dir)
        target = normalized.base.reachability.load_hard_target(args.input_dir / "target.npz")
        boundary = normalized.base.reachability._soft_boundary(
            target["eta"], target["shape_zyx"], target["xz_index"], (0, 50, 4, 253))
        visual = LocalWassersteinDensity(boundary[None], reference["summary"]["scales"])
        raw_boundary = reference["u0"]["boundary"]
        expected = {"total": float(reference["u0"]["total_loss"])}
        checks = {"normalization_from_baseline": True,
                  "official_wd_reused_from": str(args.baseline_output_dir / "reports/smoke.json")}
        event("normalization_loaded", **visual.scales, source=str(args.baseline_output_dir))
        del target
    else:
        exp, cfg = experiment(args, raw_boundary_forward, False)
        q = exp["initial_coefficients"]
        event("normalization_u0_forward_started")
        result, raw_seconds = base._run_compiled(exp["forward_compiled"], q)
        _, raw_aux = jax.device_get(result)
        if not bool(raw_aux["finite"]) or any(int(raw_aux[k]) for k in geometry.HEALTH[1:]):
            base._atomic_savez(args.output_dir / "numpy/failed_normalization_u0.npz",
                               eta=np.asarray(raw_aux["eta"]), boundary=np.asarray(raw_aux["rectangular_boundary"]),
                               **{k: np.asarray(raw_aux[k]) for k in geometry.HEALTH})
            raise RuntimeError("STOP: invalid normalization u0 forward")
        actual_boundary = np.asarray(raw_aux["rectangular_boundary"])[None]
        visual = LocalWassersteinDensity(exp["target_boundary_objective"][None])
        with visual.torch.no_grad():
            wd0, density0, _ = visual.raw_terms(visual.torch.tensor(actual_boundary))
        visual.freeze_scales(dict(wd0=float(wd0), density0=float(density0)))
        cfg["visual_loss"] = visual.metadata
        base._atomic_json(args.output_dir / "reports/run_config.json", cfg)
        event("normalization_frozen", **visual.scales, forward_seconds=raw_seconds)
        checks = {"official_wd": official_consistency(visual, actual_boundary)}
        identical = visual.evaluate(visual.target_boundary)
        if any(abs(float(identical[key])) > 1e-6 for key in ("total", "wd_raw", "density_raw")):
            raise RuntimeError("STOP: Target/self loss is not zero")
        expected = visual.evaluate(actual_boundary, need_grad=True)
        if not np.any(expected["gradient"]):
            raise RuntimeError("STOP: zero u0 boundary gradient")
        bridge_value, bridge_gradient = jax.jit(jax.value_and_grad(lambda b: visual.loss(b)[0]))(jnp.asarray(actual_boundary))
        np.testing.assert_allclose(np.asarray(bridge_value), expected["total"], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(np.asarray(bridge_gradient), expected["gradient"], rtol=1e-5, atol=1e-6)
        changed = visual.evaluate(read(args.input_dir / "historical_dists/u10.npz")["boundary"][None])
        if all(np.isclose(changed[key], expected[key], rtol=1e-6, atol=1e-9) for key in ("wd_raw", "density_raw")):
            raise RuntimeError("STOP: changed retained boundary has no loss response")
        checks.update(target_self={k: float(v) for k, v in identical.items()},
                      changed_dists_u10={k: float(v) for k, v in changed.items()}, bridge_passed=True)
        raw_boundary = actual_boundary[0].copy()
        del raw_aux, result, exp
        jax.clear_caches()
    exp, cfg = experiment(args, visual.loss, True)
    cfg["visual_loss"] = visual.metadata
    base._atomic_json(args.output_dir / "reports/run_config.json", cfg)
    q = exp["initial_coefficients"]
    event("u0_value_gradient_started")
    result, seconds = base._run_compiled(exp["gradient_compiled"], q)
    (value, aux), gradient = jax.device_get(result)
    if not np.isfinite(gradient).all() or not np.any(gradient):
        raise RuntimeError("STOP: u0 q gradient is nonfinite or zero")
    state, row = capture(args, exp, visual, 0, q, value, aux, seconds, thermal_functions(exp), gradient)
    base._atomic_savez(args.output_dir / "numpy/smoke_u0_gradient.npz",
                       q=np.asarray(q), gradient_q=gradient)
    np.testing.assert_allclose(aux["rectangular_boundary"], raw_boundary, rtol=0, atol=1e-6)
    gate = shared.startup_gate(state, read(args.input_dir / "reference_u0.npz"),
                              {"total": float(expected["total"])}, tuple(cfg["loss"]["fixed_bbox"]), 10.0)
    if not gate["passed"]:
        raise RuntimeError(f"STOP: u0 physical parity failed: {gate}")
    shared.save_actual_eta(args.output_dir / "numpy/initial_eta.npz", aux["eta"], state)
    shared.save_actual_eta(args.output_dir / "numpy/best_eta.npz", aux["eta"], state)
    optimizer = optax.adam(0.1, **dict(SETTINGS["adam"], b1=args.beta1))
    optimizer_state = optimizer.init(q)
    delta, _ = optimizer.update(jnp.asarray(gradient), optimizer_state, q)
    first_q = jnp.clip(optax.apply_updates(q, delta), 0, 1)
    if not np.isfinite(np.asarray(first_q)).all():
        raise RuntimeError("STOP: invalid first Adam update")
    first_power = np.asarray(jax.jit(lambda controls: 700 * (exp["basis_device"] @ controls))(first_q))
    if reference is not None:
        checks["baseline_initial_parity"] = initial_parity(state, gradient, first_q, first_power, reference)
        base._atomic_json(args.output_dir / "reports/initial_parity.json", checks["baseline_initial_parity"])
        if not checks["baseline_initial_parity"]["passed"]:
            raise RuntimeError(f"STOP: baseline u0/u1 parity failed: {checks['baseline_initial_parity']}")
    base._atomic_savez(args.output_dir / "numpy/smoke_u0_gradient.npz",
                       q=np.asarray(q), gradient_q=gradient, first_q=np.asarray(first_q), first_power_W=first_power)
    normalized._save_checkpoint(args.output_dir / "checkpoints/latest.npz", q, optimizer_state, 0, float(value))
    normalized._save_checkpoint(args.output_dir / "checkpoints/best.npz", q, optimizer_state, 0, float(value))
    row.update(best_update_so_far=0, best_loss_so_far=float(value))
    base._atomic_csv(args.output_dir / "reports/states.csv", [row], tuple(row))
    summary = dict(passed=True, stage="smoke_complete", complete=False, completed_updates=0,
                   evaluated_states=1, best_update=0, best_loss=float(value), last_state=row,
                   checks=checks, startup_gate=gate, scales=visual.scales,
                   normalization_forward_calls=int(reference is None), pf_value_gradient_calls=1,
                   u0_gradient_l2=float(np.linalg.norm(gradient.astype(np.float64))))
    base._atomic_json(args.output_dir / "reports/smoke.json", summary)
    base._atomic_json(args.output_dir / "reports/summary.json", summary)
    event("smoke_complete", total=float(value), **visual.scales, gradient_q=gradient.tolist())


def archive(args, exp, best_update):
    import jax

    paths = args.output_dir / "numpy"
    shape, index = exp["shape"], exp["problem"]["xz_index"]
    full_thermal = jax.jit(lambda p: shared.streaming_temperature_maximum(
        exp["problem"]["temperature_for_process"], p, 14167))
    retained = {0: "initial_eta.npz", 1: "u01_eta.npz", 10: "final_eta.npz"}
    retained[best_update] = "best_eta.npz"
    states, maxima = {}, {}
    for update in dict.fromkeys((0, 1, 10, best_update)):
        state = read(paths / f"u{update:02d}.npz")
        saved = read(paths / retained[update])
        for key in ("q", "power_W", "update"):
            np.testing.assert_array_equal(saved[key], state[key])
        eta = saved["eta"]
        if eta.shape != exp["target"]["eta"].shape or eta.dtype != np.float32:
            raise RuntimeError("STOP: actual eta shape/dtype changed")
        image = shared.boundary_from_xz(eta.reshape((*shape, -1))[:, index], (0, 50, 4, 253), 10.0)
        np.testing.assert_allclose(image, state["boundary"], rtol=0, atol=1e-6)
        maximum, seconds = base._run_compiled(full_thermal, state["power_W"])
        maximum = np.asarray(jax.device_get(maximum)).reshape(-1)
        parity = geometry.temperature_parity(maximum.reshape(shape)[:, index], state["maximum_temperature_xz"])
        if not parity["passed"]:
            base._atomic_savez(paths / f"failed_full_temperature_u{update:02d}.npz", maximum_temperature=maximum)
            raise RuntimeError(f"STOP: full/slice Tmax mismatch: {parity}")
        states[update], maxima[update] = eta, maximum
        event("archived_full_temperature", update=update, seconds=seconds)
    order = (0, 1, 10, best_update)
    small = [read(paths / f"u{u:02d}.npz") for u in order]
    target = exp["target"]
    base._atomic_savez(paths / "morphology_forward_states.npz",
        schema_version=np.asarray(1, np.int32), schema_name=np.asarray("local_wd_density_five_states"),
        state_roles=np.asarray(("target", "initial", "first", "final", "best")),
        labels=np.asarray(("Target", "u0", "u1", "u10", f"Best u{best_update}")),
        eta=np.stack([target["eta"], *(states[u] for u in order)]),
        maximum_temperature=np.stack([target["maximum_temperature"].reshape(-1), *(maxima[u] for u in order)]),
        boundary=np.stack([exp["target_boundary_objective"], *(s["boundary"] for s in small)]),
        candidate_q=np.stack([s["q"] for s in small]), candidate_updates=np.asarray(order, np.int32),
        power_schedules_W=np.stack([target["P_active"], *(s["power_W"] for s in small)]),
        shape_zyx=np.asarray(shape, np.int32), spacing_mm=np.asarray(exp["problem"]["config"].spacing, np.float64),
        xz_index=np.asarray(index, np.int32), liquidus_temperature=np.asarray(target["liquidus_temperature"], np.float64),
        colors=np.asarray(target["colors"]), eta_source=np.asarray("actual optimization forward"),
        maximum_temperature_source=np.asarray("frozen Target; original thermal model at retained candidate powers"),
        **{key: np.stack([s[key] for s in small]) for key in (*geometry.HEALTH, "fired", "blocked")})
    validate_archive(paths / "morphology_forward_states.npz")


def validate_archive(path):
    with np.load(path, allow_pickle=False) as a:
        assert str(a["schema_name"]) == "local_wd_density_five_states" and int(a["schema_version"]) == 1
        assert tuple(a["state_roles"]) == ("target", "initial", "first", "final", "best")
        cells = int(np.prod(a["shape_zyx"]))
        assert a["eta"].shape[:2] == (5, cells) and a["eta"].dtype == np.float32
        assert a["maximum_temperature"].shape == (5, cells) and a["maximum_temperature"].dtype == np.float32
        assert a["candidate_q"].shape == (4, 12) and a["candidate_q"].dtype == np.float32
        assert a["power_schedules_W"].shape == (5, 134) and a["power_schedules_W"].dtype == np.float32
        assert a["boundary"].shape == (5, 101, 499)


def run(args):
    import jax
    import jax.numpy as jnp
    import optax
    summary = json.loads((args.output_dir / "reports/smoke.json").read_text())
    if not summary["passed"] or (args.output_dir / "reports/updates.csv").exists():
        raise RuntimeError("STOP: requires passed, unused u0 smoke")
    cfg = json.loads((args.output_dir / "reports/run_config.json").read_text())
    if cfg["optimizer"]["beta1"] != args.beta1:
        raise RuntimeError("STOP: smoke/run beta1 mismatch")
    target = normalized.base.reachability.load_hard_target(args.input_dir / "target.npz")
    boundary = normalized.base.reachability._soft_boundary(target["eta"], target["shape_zyx"], target["xz_index"], (0, 50, 4, 253))
    visual = LocalWassersteinDensity(boundary[None], summary["scales"])
    exp, cfg = experiment(args, visual.loss, True)
    cfg["visual_loss"] = visual.metadata
    base._atomic_json(args.output_dir / "reports/run_config.json", cfg)
    thermal = thermal_functions(exp)
    optimizer = optax.adam(0.1, **dict(SETTINGS["adam"], b1=args.beta1))
    smoke_state = read(args.output_dir / "numpy/smoke_u0_gradient.npz")
    q, gradient = jnp.asarray(smoke_state["q"]), jnp.asarray(smoke_state["gradient_q"])
    np.testing.assert_array_equal(np.asarray(q), exp["initial_coefficients"])
    optimizer_state = optimizer.init(q)
    # Use numeric u0 row from the smoke report, not CSV strings.
    rows, updates = [summary["last_state"]], []
    best_loss, best_update = summary["best_loss"], 0
    summary.update(stage="optimizing", source_commit=args.source_commit, pf_value_gradient_calls=1)

    def persist():
        summary.update(updated_at_unix=time.time(), best_loss=best_loss, best_update=best_update)
        base._atomic_json(args.output_dir / "reports/summary.json", summary)

    persist()
    for update in range(10):
        current = np.asarray(q)
        raw_delta, optimizer_state = optimizer.update(gradient, optimizer_state, q)
        raw_next = optax.apply_updates(q, raw_delta)
        projection = normalized.projection_diagnostics(current, np.asarray(raw_next))
        q = jnp.clip(raw_next, 0, 1)
        if not all(np.isfinite(np.asarray(a)).all() for a in jax.tree_util.tree_leaves((q, raw_delta, optimizer_state))):
            raise RuntimeError("STOP: nonfinite Adam state or update")
        if update == 0:
            np.testing.assert_array_equal(np.asarray(q), smoke_state["first_q"])
        update_row = normalized._update_record(update, np.asarray(gradient), projection)
        diagnostic_arrays, diagnostic_row = momentum_diagnostics(
            gradient, raw_delta, current, q, optimizer_state[0])
        update_row.update(diagnostic_row)
        update_row["predicted_delta_loss"] = float(np.asarray(gradient, np.float64) @ (np.asarray(q, np.float64) - current))
        updates.append(update_row)
        base._atomic_csv(args.output_dir / "reports/updates.csv", updates, tuple(updates[0]))
        base._atomic_savez(args.output_dir / "numpy" / f"update_{update:02d}.npz",
                           from_update=np.asarray(update, np.int32), gradient_q=np.asarray(gradient),
                           adam_updates_q=np.asarray(raw_delta), delta_q=np.asarray(q) - current,
                           q=current, next_q=np.asarray(q), **diagnostic_arrays)
        normalized._save_checkpoint(args.output_dir / "checkpoints/latest.npz", q, optimizer_state, update + 1, None)
        summary.update(active_update=update + 1, completed_updates=update + 1)
        persist()
        event("state_started", update=update + 1)
        terminal = update == 9
        executable = exp["forward_compiled"] if terminal else exp["gradient_compiled"]
        result, seconds = base._run_compiled(executable, q)
        result = jax.device_get(result)
        if terminal:
            value, aux = result
            gradient = None
        else:
            (value, aux), gradient = result
            summary["pf_value_gradient_calls"] += 1
        state, row = capture(args, exp, visual, update + 1, q, value, aux, seconds, thermal, gradient)
        if update == 0:
            if args.baseline_output_dir is not None:
                reference_u1 = read(args.baseline_output_dir / "numpy/u01.npz")
                np.testing.assert_allclose(state["q"], reference_u1["q"], rtol=0, atol=1e-6)
                np.testing.assert_allclose(state["power_W"], reference_u1["power_W"], rtol=0, atol=1e-3)
            shared.save_actual_eta(args.output_dir / "numpy/u01_eta.npz", aux["eta"], state)
        if terminal:
            shared.save_actual_eta(args.output_dir / "numpy/final_eta.npz", aux["eta"], state)
        if float(value) < best_loss:
            best_loss, best_update = float(value), update + 1
            shared.save_actual_eta(args.output_dir / "numpy/best_eta.npz", aux["eta"], state)
            normalized._save_checkpoint(args.output_dir / "checkpoints/best.npz", q, optimizer_state, update + 1, float(value))
        row.update(best_update_so_far=best_update, best_loss_so_far=best_loss)
        rows.append(row)
        base._atomic_csv(args.output_dir / "reports/states.csv", rows, tuple(rows[0]))
        summary.update(evaluated_states=len(rows), last_state=row)
        persist()
        event("state", update=update + 1, total=float(value),
              **{k: float(state[k]) for k in visual.names}, seconds=seconds)
        del result, aux
    if len(rows) != 11 or len(updates) != 10:
        raise RuntimeError("STOP: expected 11 states and 10 updates")
    normalized._save_checkpoint(args.output_dir / "checkpoints/latest.npz", q, optimizer_state, 10, rows[-1]["total_loss"])
    summary["stage"] = "archiving"
    persist()
    archive(args, exp, best_update)
    summary.update(complete=True, software_valid=True, stage="complete", terminal_forward_calls=1)
    persist()
    event("complete", best_update=best_update, best_loss=best_loss)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("smoke", "run"), required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--physical-gpu", choices=("0", "1"), default="0")
    parser.add_argument("--baseline-output-dir", type=Path)
    args = parser.parse_args()
    if not 0 <= args.beta1 < 1:
        parser.error("beta1 must be in [0,1)")
    args.input_dir, args.output_dir = args.input_dir.resolve(), args.output_dir.resolve()
    if args.baseline_output_dir is not None:
        args.baseline_output_dir = args.baseline_output_dir.resolve()
    try:
        (smoke if args.stage == "smoke" else run)(args)
    except Exception as exc:
        if (args.output_dir / "reports").exists():
            base._atomic_json(args.output_dir / "reports/runner_error.json", dict(stage=args.stage, error=f"{type(exc).__name__}: {exc}"))
        raise


if __name__ == "__main__":
    main()
