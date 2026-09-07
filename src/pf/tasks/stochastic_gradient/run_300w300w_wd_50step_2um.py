"""Frozen 300/300 -> 600/200 WD+density run; only beta1 differs between GPUs."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import time

import numpy as np

from src.pf.tasks.stochastic_gradient import diagnose_600w200w_wd_forward_2um as reference
from src.pf.tasks.stochastic_gradient import run_local_wd_density_10step_2um as wd
from src.pf.tasks.stochastic_gradient.analyze_bspline_vgg_robustness_2um import independent_metrics

base, shared, normalized = wd.base, wd.shared, wd.normalized
N_UPDATES = 50
LEARNING_RATE = 0.1
MILESTONES = (0, 1, 10, 20, 30, 40, 50)
REFERENCE_COMMIT = "bb9a11a5bd859ffb4912257dc452acc4139daf2c"
def frozen_settings(config, control, scores):
    """Validate the reused Target/basis source; old normalization is unused."""
    if config["source_commit"] != REFERENCE_COMMIT or config["physics"] != reference.PHYSICS:
        raise RuntimeError("STOP: wrong forward reference or physical configuration")
    if config["roi"] != list(reference.BBOX) or config["boundary_beta"] != 10. or not config["vertical_flip"]:
        raise RuntimeError("STOP: changed observation")
    _, _, basis, _ = reference._build_basis()
    np.testing.assert_array_equal(control["basis_matrix"].astype(np.float32), basis.astype(np.float32))
    np.testing.assert_array_equal(control["target_power_W"], np.r_[np.full(67, 600., np.float32), np.full(67, 200., np.float32)])
    if control["fitted_power_W"].shape != (134,) or not np.isfinite(control["fitted_power_W"]).all():
        raise RuntimeError("STOP: invalid retained Fit-200 power")


def load_inputs(path):
    root = path / "forward"
    config = json.loads((root / "reports/run_config.json").read_text())
    with (root / "reports/scores.csv").open() as stream:
        scores = list(csv.DictReader(stream))
    control = wd.read(root / "controls/power_fit.npz")
    frozen_settings(config, control, scores)
    q0 = np.full(12, 300. / 700., np.float32)
    target = wd.read(root / "numpy/target.npz")
    reference.validate_state(target)
    if str(target["state_role"]) != "target" or int(target["seed"]) != 1 or str(target["source_commit"]) != REFERENCE_COMMIT:
        raise RuntimeError("STOP: wrong Target archive")
    np.testing.assert_array_equal(target["P_active"], control["target_power_W"])
    return config, control, scores, target, q0


def build_experiment(args, target, control, q0, visual, reference_config, *, compile_gradient=True):
    import jax
    import jax.numpy as jnp
    from src.pf.tasks.stochastic_gradient.run_hard_v2_fixed_bbox_different_init_50step_2um import build_different_init_problems
    from src.pf.ss316l_design.roi_vgg_design import roi_soft_boundary

    candidate, _, provenance = build_different_init_problems(args.input_dir / "seed2_raster.tesr")
    expected = reference_config["source_metadata"]
    for name in ("crn", "initial", "target"):
        actual = base._jsonable({k: v for k, v in provenance[name].items() if k != "path"})
        frozen = {k: v for k, v in expected[name].items() if k != "path"}
        if actual != frozen:
            raise RuntimeError(f"STOP: changed frozen source metadata: {name}")
    problem, primal, full_maximum = reference.build_forward(candidate)
    basis = jnp.asarray(control["basis_matrix"], jnp.float32)
    roi = np.zeros(reference.SHAPE[::2], np.float32)
    z0, z1, x0, x1 = reference.BBOX
    roi[z0:z1, x0:x1] = 1.
    roi_device, target_boundary = jnp.asarray(roi), jnp.asarray(target["boundary"])

    def objective(q):
        power = jnp.float32(700.) * (basis @ q)
        result = primal(power)
        eta_xz = result["eta"].reshape((*reference.SHAPE, -1))[:, 50]
        boundary = roi_soft_boundary(eta_xz, roi_device, reference.BBOX, beta=10.)
        total, parts = visual.loss(boundary[None])
        return total, dict(**parts, eta=result["eta"], power_W=power,
                           rectangular_boundary=boundary,
                           objective_boundary_mse=jnp.mean((boundary - target_boundary) ** 2),
                           fired=result["state"].fired, blocked=result["blocked"],
                           maximum_opportunities=result["maximum_opportunities"],
                           **{k: result[k] for k in reference.HEALTH})

    wd.event("building", physical_gpu=args.physical_gpu, beta1=args.beta1)
    q = jnp.asarray(q0)
    forward = jax.jit(objective).lower(q).compile()
    gradient = (jax.jit(jax.value_and_grad(objective, has_aux=True)).lower(q).compile()
                if compile_gradient else None)
    return dict(problem=problem, shape=reference.SHAPE, target=target,
                basis_host=control["basis_matrix"], initial_coefficients=q0,
                forward_compiled=forward, gradient_compiled=gradient,
                full_maximum=full_maximum, source_metadata=provenance)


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


class InitialNormalizedLoss(wd.LocalWassersteinDensity):
    """Freeze shared detached scales in the first actual-u0 image callback."""

    def __init__(self, target, args):
        self.args = args
        super().__init__(target)

    def evaluate_torch(self, boundary):
        raw_wd, density, components = self.raw_terms(boundary)
        if self.scales is None:
            raw = dict(wd0=float(raw_wd.detach()), density0=float(density.detach()))
            if not all(np.isfinite(v) and v > 0 for v in raw.values()):
                raise RuntimeError("STOP: invalid actual-u0 normalization")
            base._atomic_json(self.args.output_dir / "reports/u0_raw_normalization.json", raw)
            peer = self.args.peer_output_dir / "reports/u0_raw_normalization.json"
            while not peer.exists():
                if (self.args.peer_output_dir / "reports/runner_error.json").exists() or (self.args.peer_output_dir.parent / "logs/run.exit").exists():
                    break
                time.sleep(1)
            if peer.exists():
                other = json.loads(peer.read_text())
                np.testing.assert_allclose(list(raw.values()), [other[k] for k in raw], rtol=1e-5, atol=1e-6)
                common = raw if self.args.physical_gpu == 0 else other
            else:
                common = raw
            self.freeze_scales(common)
            base._atomic_json(self.args.output_dir / "reports/normalization.json", dict(
                scales=self.scales, source="first actual u0 loss callback; detached constants", extra_pf_calls=0))
        wn, dn = raw_wd / self.scales["wd0"], density / self.scales["density0"]
        return wn + dn, dict(zip(self.names, (raw_wd, wn, density, dn, *components), strict=True))


def check_u0(state, gradient, scales):
    expected = dict(total_loss=2., wd_raw=scales["wd0"], wd_normalized=1.,
                    density_raw=scales["density0"], density_normalized=1.)
    checks = {k: bool(np.isclose(float(state[k]), v, rtol=1e-5, atol=1e-6)) for k, v in expected.items()}
    checks.update(q0=np.array_equal(state["q"], np.full(12, 300. / 700., np.float32)),
                  power0=bool(np.allclose(state["power_W"], 300., rtol=0, atol=1e-4)),
                  gradient_finite=bool(np.asarray(gradient).shape == (12,) and
                  np.asarray(gradient).dtype == np.float32 and np.isfinite(gradient).all()))
    return dict(passed=all(checks.values()), checks=checks, loss_rtol=1e-5, loss_atol=1e-6,
                values={k: float(state[k]) for k in expected}, gradient_q=np.asarray(gradient).tolist(), scales=scales)


def initial_direction(basis, gradient, current, next_q):
    direction = 700. * np.asarray(basis, np.float64) @ (-np.asarray(gradient, np.float64))
    power0 = 700. * np.asarray(basis, np.float64) @ np.asarray(current, np.float64)
    power1 = 700. * np.asarray(basis, np.float64) @ np.asarray(next_q, np.float64)
    def means(values):
        front, back = float(values[:67].mean()), float(values[67:].mean())
        return dict(front=front, back=back, front_minus_back=front-back,
                    desired_front_up_back_down=front > 0 and back < 0)
    return dict(report_only=True, predicted=means(direction), actual_u0_to_u1_W=means(power1-power0),
                predicted_units="W per unit step along minus gradient_q", power_u1_W=power1.tolist())


def compare_u0(left, right):
    a, b = np.asarray(left["gradient_q"], np.float64), np.asarray(right["gradient_q"], np.float64)
    allowance = 1e-6 + 1e-4 * np.maximum(np.abs(a), np.abs(b))
    checks = dict(target=left["target_archive"] == right["target_archive"],
                  scales=left["scales"] == right["scales"],
                  gradient=bool(a.shape == b.shape == (12,) and np.isfinite(a).all() and
                                np.isfinite(b).all() and np.all(np.abs(a - b) <= allowance)),
                  losses=all(np.isclose(v, right["values"][k], rtol=1e-5, atol=1e-6)
                             for k, v in left["values"].items()))
    return dict(passed=all(checks.values()), checks=checks, gradient_rtol=1e-4, gradient_atol=1e-6,
                gradient_max_absolute_error=float(np.max(np.abs(a - b))))


def await_peer(args, own):
    """A failed peer does not block the healthy run; no process is restarted."""
    peer = args.peer_output_dir
    while True:
        ready = peer / "reports/u0_check.json"
        if ready.exists():
            other = json.loads(ready.read_text())
            if other["passed"]:
                report = compare_u0(own, other)
                break
            report = dict(passed=True, comparison_available=False, reason="peer u0 failed its own check")
            break
        if (peer / "reports/runner_error.json").exists() or (peer.parent / "logs/run.exit").exists():
            report = dict(passed=True, comparison_available=False, reason="peer stopped before a valid u0")
            break
        time.sleep(2)
    base._atomic_json(args.output_dir / "reports/u0_pair_check.json", report)
    if not report["passed"]:
        raise RuntimeError(f"STOP: u0 pair mismatch: {report}")
    return report


def save_morphology(args, exp, state, eta, role):
    import jax

    maximum, seconds = base._run_compiled(exp["full_maximum"], state["power_W"])
    maximum = np.asarray(jax.device_get(maximum)).reshape(-1)
    parity = wd.geometry.temperature_parity(maximum.reshape(reference.SHAPE)[:, 50], state["maximum_temperature_xz"])
    if not parity["passed"]:
        raise RuntimeError(f"STOP: full/slice Tmax mismatch: {parity}")
    values = dict(state, eta=np.asarray(eta), maximum_temperature=maximum,
                  colors=exp["target"]["colors"], liquidus_temperature=exp["target"]["liquidus_temperature"],
                  state_role=np.asarray(role), label=np.asarray("Best" if role == "best" else f"u{int(state['update'])}"),
                  source_commit=np.asarray(args.source_commit),
                  eta_source=np.asarray("actual optimization forward"),
                  maximum_temperature_source=np.asarray("original thermal-only streaming maximum"))
    if values["eta"].shape != exp["target"]["eta"].shape or values["eta"].dtype != np.float32 or maximum.dtype != np.float32:
        raise RuntimeError("STOP: full morphology shape/dtype mismatch")
    name = "best.npz" if role == "best" else f"u{int(state['update']):02d}.npz"
    path = args.output_dir / "numpy/morphology" / name
    base._atomic_savez(path, **values)
    with np.load(path, allow_pickle=False) as saved:
        for key in ("q", "power_W", "update", "shape_zyx"):
            np.testing.assert_array_equal(saved[key], state[key])
    wd.event("morphology_saved", update=int(state["update"]), role=role, thermal_seconds=seconds)
    return path


def run(args):
    import jax
    import jax.numpy as jnp
    import optax
    import torch

    if jax.config.jax_enable_x64 or jax.devices()[0].platform != "gpu" or not jax.devices("cpu"):
        raise RuntimeError("STOP: requires FP32 GPU with CPU callback backend")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.physical_gpu):
        raise RuntimeError("STOP: physical GPU selection mismatch")
    reference_config, control, scores, target, q0 = load_inputs(args.input_dir)
    visual = InitialNormalizedLoss(target["boundary"][None], args)
    if visual.torch.get_num_threads() != 4:
        raise RuntimeError("STOP: expected four Torch threads")
    for key, value in reference_config["loss_settings"].items():
        if visual.metadata[key] != value:
            raise RuntimeError(f"STOP: changed visual setting {key}")
    cfg = dict(source_commit=args.source_commit, reference_commit=REFERENCE_COMMIT,
               reference_directory=str(args.input_dir / "forward"),
               target_archive=str((args.input_dir / "forward/numpy/target.npz").resolve()),
               initial=dict(seed=2, q=q0.tolist(), power_W=300.),
               physical_gpu=args.physical_gpu, physics=reference.PHYSICS, normalization=None,
               loss=dict(fixed_bbox=list(reference.BBOX), boundary_beta=10., vertical_flip=True,
                         formula="WD/WD0 + density/density0"),
               visual_loss=visual.metadata, controller=dict(dof=12, power_scale_W=700., clip=[0., 1.]),
               optimizer=dict(beta1=args.beta1, beta2=.999, epsilon=1e-8, learning_rate_q=LEARNING_RATE,
                              updates=N_UPDATES, fresh=True, retain_moments_after_clip=True),
               morphology_updates=list(MILESTONES), best_definition="minimum total",
               versions=dict(jax=jax.__version__, optax=optax.__version__, torch=torch.__version__))
    base._atomic_json(args.output_dir / "reports/run_config.json", cfg)
    summary = dict(complete=False, stage="building", evaluated_states=0, completed_updates=0,
                   active_update=0, pf_value_gradient_calls=0, terminal_forward_calls=0,
                   normalization_forward_calls=0, source_commit=args.source_commit, beta1=args.beta1)

    def persist():
        summary["updated_at_unix"] = time.time()
        base._atomic_json(args.output_dir / "reports/summary.json", summary)

    persist()
    exp = build_experiment(args, target, control, q0, visual, reference_config)
    cfg["source_metadata"] = exp["source_metadata"]
    base._atomic_json(args.output_dir / "reports/run_config.json", cfg)
    thermal = wd.thermal_functions(exp)
    metric_target = dict(target, maximum_temperature_xz=target["maximum_temperature"].reshape(reference.SHAPE)[:, 50])
    q = jnp.asarray(q0)
    optimizer = optax.adam(LEARNING_RATE, b1=args.beta1, b2=.999, eps=1e-8)
    optimizer_state = optimizer.init(q)
    rows, updates = [], []
    best_loss, best_update = float("inf"), 0
    for u in range(N_UPDATES + 1):
        terminal = u == N_UPDATES
        summary.update(active_update=u, stage="terminal_forward" if terminal else "optimizing")
        summary["terminal_forward_calls" if terminal else "pf_value_gradient_calls"] += 1
        persist()
        wd.event("state_started", update=u, terminal=terminal)
        result, seconds = base._run_compiled(exp["forward_compiled"] if terminal else exp["gradient_compiled"], q)
        result = jax.device_get(result)
        if terminal:
            value, aux = result
            gradient = None
        else:
            (value, aux), gradient = result
        state, row = wd.capture(args, exp, visual, u, q, value, aux, seconds, thermal, gradient)
        row.update(independent_metrics(state, state["boundary"], metric_target, target["boundary"], cfg,
                                       control["fitted_power_W"]))
        row.update(beta1=args.beta1, post_at_zero_count=int(np.count_nonzero(np.asarray(q) == 0)),
                   q_gradient_l2=None if terminal else float(np.linalg.norm(np.asarray(gradient, np.float64))))
        if not all(np.isfinite(row[k]) for k in (*visual.names, "target_melt_iou", "geometry_dice_loss", "boundary_mse", "target_fit_rms_W")):
            raise RuntimeError(f"STOP: nonfinite state metrics at u{u}")
        is_best = float(value) < best_loss
        if u in MILESTONES:
            save_morphology(args, exp, state, aux["eta"], "initial" if u == 0 else "candidate")
        if is_best:
            best_loss, best_update = float(value), u
            save_morphology(args, exp, state, aux["eta"], "best")
            normalized._save_checkpoint(args.output_dir / "checkpoints/best.npz", q, optimizer_state, u, float(value))
        row.update(best_update_so_far=best_update, best_loss_so_far=best_loss)
        rows.append(row)
        base._atomic_csv(args.output_dir / "reports/states.csv", rows, tuple(rows[0]))
        summary.update(evaluated_states=len(rows), completed_updates=u, last_state=row,
                       best_update=best_update, best_loss=best_loss)
        normalized._save_checkpoint(args.output_dir / "checkpoints/latest.npz", q, optimizer_state, u, float(value))
        persist()
        wd.event("state", update=u, total=float(value), best_update=best_update, **{k:row[k] for k in
                 ("wd_raw", "wd_normalized", "density_raw", "density_normalized", "P_front_mean", "P_back_mean",
                  "target_melt_iou", "geometry_dice_loss", "boundary_mse", "target_fit_rms_W")})
        if u == 1:
            report_path = args.output_dir / "reports/initial_direction.json"
            direction = json.loads(report_path.read_text())
            initial = wd.read(args.output_dir / "numpy/u00.npz")
            delta = state["power_W"].astype(np.float64) - initial["power_W"]
            front, back = float(delta[:67].mean()), float(delta[67:].mean())
            direction["saved_u0_to_u1_W"] = dict(front=front, back=back, front_minus_back=front-back,
                                                desired_front_up_back_down=front > 0 and back < 0)
            base._atomic_json(report_path, direction)
        if u == 0:
            cfg["normalization"] = visual.scales
            cfg["visual_loss"] = visual.metadata
            base._atomic_json(args.output_dir / "reports/run_config.json", cfg)
            own = check_u0(state, gradient, visual.scales)
            own.update(target_archive=cfg["target_archive"], reference_commit=REFERENCE_COMMIT)
            base._atomic_savez(args.output_dir / "numpy/u0_gradient.npz", q=np.asarray(q), gradient_q=np.asarray(gradient))
            base._atomic_json(args.output_dir / "reports/u0_check.json", own)
            if not own["passed"]:
                raise RuntimeError(f"STOP: u0 reference mismatch: {own['checks']}")
            summary["stage"] = "waiting_for_peer_u0"
            persist()
            summary["u0_pair_check"] = await_peer(args, own)
        if terminal:
            break
        current = np.asarray(q)
        raw, optimizer_state = optimizer.update(jnp.asarray(gradient), optimizer_state, q)
        q = jnp.clip(optax.apply_updates(q, raw), 0, 1)
        if not all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves((q, raw, optimizer_state))):
            raise RuntimeError(f"STOP: nonfinite Adam update u{u}")
        if u == 0:
            direction = initial_direction(control["basis_matrix"], gradient, current, np.asarray(q))
            base._atomic_json(args.output_dir / "reports/initial_direction.json", direction)
            wd.event("initial_direction", **direction)
        diagnostic, update_row = momentum_diagnostics(gradient, np.asarray(raw), current, np.asarray(q), optimizer_state[0])
        update_row.update(normalized._update_record(u, np.asarray(gradient),
                          normalized.projection_diagnostics(current, current + np.asarray(raw))))
        update_row["predicted_delta_loss"] = float(np.asarray(gradient, np.float64) @ (np.asarray(q, np.float64) - current))
        updates.append(update_row)
        base._atomic_csv(args.output_dir / "reports/updates.csv", updates, tuple(updates[0]))
        base._atomic_savez(args.output_dir / "numpy" / f"update_{u:02d}.npz",
                           from_update=np.asarray(u, np.int32), gradient_q=np.asarray(gradient),
                           adam_updates_q=np.asarray(raw), delta_q=np.asarray(q) - current,
                           q=current, next_q=np.asarray(q), **diagnostic)
        summary.update(completed_updates=u + 1, active_update=u + 1, stage="optimizing")
        persist()
        del result, aux
    if len(rows) != 51 or len(updates) != 50:
        raise RuntimeError("STOP: expected 51 evaluated states and 50 updates")
    summary.update(complete=True, software_valid=True, stage="complete")
    persist()
    wd.event("complete", best_update=best_update, best_loss=best_loss, final_loss=rows[-1]["total_loss"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--peer-output-dir", type=Path, required=True)
    parser.add_argument("--physical-gpu", type=int, choices=(0, 1), required=True)
    parser.add_argument("--beta1", type=float, choices=(.9, .5), required=True)
    parser.add_argument("--source-commit", required=True)
    args = parser.parse_args()
    args.input_dir, args.output_dir, args.peer_output_dir = [p.resolve() for p in
        (args.input_dir, args.output_dir, args.peer_output_dir)]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name in ("reports", "numpy/morphology", "checkpoints"):
        (args.output_dir / name).mkdir(parents=True)
    try:
        run(args)
    except Exception as exc:
        base._atomic_json(args.output_dir / "reports/runner_error.json",
                          dict(error=f"{type(exc).__name__}: {exc}", source_commit=args.source_commit))
        raise


if __name__ == "__main__":
    main()
