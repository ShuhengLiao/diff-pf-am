"""Fresh 150 W -> synthetic mirror design, 800 W B-spline bound, 50 updates."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from src.pf.tasks.stochastic_gradient import mirror_morphology_2um as mirror
from src.pf.tasks.stochastic_gradient import diagnose_600w200w_wd_forward_2um as reference
from src.pf.tasks.stochastic_gradient import run_local_wd_density_10step_2um as wd

base = wd.base
LEARNING_RATE = 0.1
ADAM = dict(b1=.9, b2=.999, eps=1.e-8)


class InitialNormalizedLoss(wd.LocalWassersteinDensity):
    """Freeze detached constants during the first actual-u0 image evaluation."""

    def __init__(self, target, normalization_path, *, density_enabled=True):
        self.normalization_path = normalization_path
        super().__init__(target, density_enabled=density_enabled)

    def evaluate_torch(self, boundary):
        raw_wd, density, components = self.raw_terms(boundary)
        if self.scales is None:
            self.freeze_scales(dict(wd0=float(raw_wd.detach()), density0=float(density.detach()) if self.density_enabled else 1.0))
            base._atomic_json(self.normalization_path, dict(scales=self.scales,
                source="first actual u0 image callback; detached before image backward", extra_pf_calls=0))
        wn, dn = raw_wd / self.scales["wd0"], density / self.scales["density0"]
        return wn + dn, dict(zip(self.names, (raw_wd, wn, density, dn, *components), strict=True))


def initial_direction(basis, gradient, q, next_q):
    direction = mirror.POWER_SCALE_W * np.asarray(basis, np.float64) @ (-np.asarray(gradient, np.float64))
    initial = np.asarray(mirror.power_from_q(basis, q))
    following = np.asarray(mirror.power_from_q(basis, next_q))
    def summary(values):
        front, back = float(values[:67].mean()), float(values[67:].mean())
        return dict(front=front, back=back, front_minus_back=front - back)
    return dict(report_only=True, gradient_q_l2=float(np.linalg.norm(np.asarray(gradient, np.float64))),
                predicted_units="W per unit step along minus gradient_q", predicted=summary(direction),
                predicted_full_power_direction=direction.tolist(), actual_u0_to_u1_W=summary(following - initial),
                actual_full_power_change_W=(following - initial).tolist(), power_u1_W=following.tolist())


def update_record(u, q, gradient, raw, next_q, adam_state):
    raw_next = q + raw
    arrays = dict(from_update=np.asarray(u, np.int32), q=q, next_q=next_q,
                  gradient_q=gradient, adam_updates_q=raw, delta_q=next_q - q,
                  adam_mu=np.asarray(adam_state.mu), adam_nu=np.asarray(adam_state.nu),
                  adam_count=np.asarray(adam_state.count))
    row = dict(from_update=u, to_update=u + 1, adam_count=int(adam_state.count),
               gradient_q_l2=float(np.linalg.norm(gradient.astype(np.float64))),
               clipped_low_count=int(np.count_nonzero(raw_next < 0)),
               clipped_high_count=int(np.count_nonzero(raw_next > 1)),
               post_at_zero_count=int(np.count_nonzero(next_q == 0)),
               post_at_one_count=int(np.count_nonzero(next_q == 1)))
    for name in ("gradient_q", "adam_updates_q", "delta_q", "adam_mu", "adam_nu"):
        row.update({f"{name}_{i:02d}": float(v) for i, v in enumerate(arrays[name], 1)})
    return arrays, row


def save_checkpoint(path, q, optimizer_state, u, loss, config):
    state = optimizer_state[0]
    fields = dict(q=np.asarray(q), adam_mu=np.asarray(state.mu), adam_nu=np.asarray(state.nu),
                  adam_count=np.asarray(state.count))
    schema = {k: dict(shape=list(v.shape), dtype=str(v.dtype)) for k, v in fields.items()}
    base._atomic_savez(path, schema_version=np.asarray(1, np.int32),
        checkpoint_kind=np.asarray("mirror_morphology_adam"), update=np.asarray(u, np.int32),
        loss=np.asarray(loss, np.float32), power_scale_W=np.asarray(mirror.POWER_SCALE_W, np.float32),
        c_equivalent_W=np.asarray(q) * np.float32(mirror.POWER_SCALE_W),
        configuration_json=np.asarray(json.dumps(base._jsonable(config))),
        field_schema_json=np.asarray(json.dumps(schema)), **fields)


def build_experiment(args, target, visual, *, num_coefficients=12):
    import jax
    import jax.numpy as jnp
    from src.pf.orientations import build_orientation_bank
    from src.pf.tasks.stochastic_gradient.run_hard_v2_fixed_bbox_different_init_50step_2um import build_different_init_problems
    from src.pf.ss316l_design.roi_vgg_design import roi_soft_boundary

    frozen = json.loads((args.input_dir / "forward/reports/run_config.json").read_text())
    if frozen["physics"] != reference.PHYSICS or frozen["roi"] != list(mirror.BBOX):
        raise RuntimeError("STOP: reference physics/ROI changed")
    for key, value in frozen["loss_settings"].items():
        if not visual.density_enabled and key in ("kind", "density_sizes_px", "density_padding"):
            continue
        if visual.metadata[key] != value:
            raise RuntimeError(f"STOP: visual setting changed: {key}")
    controls = mirror.basis_data(num_coefficients)
    with np.load(args.input_dir / "forward/controls/power_fit.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(mirror.basis_data()["basis_matrix"], saved["basis_matrix"].astype(np.float32))
        np.testing.assert_array_equal(controls["basis_tau"], saved["basis_tau"])
    candidate, _, provenance = build_different_init_problems(args.input_dir / "seed2_raster.tesr")
    for name in ("crn", "initial", "target"):
        actual = base._jsonable({k: v for k, v in provenance[name].items() if k != "path"})
        expected = {k: v for k, v in frozen["source_metadata"][name].items() if k != "path"}
        if actual != expected:
            raise RuntimeError(f"STOP: frozen candidate input changed: {name}")
    problem, primal, maximum = reference.build_forward(candidate)
    roi = np.zeros((50, 260), np.float32)
    z0, z1, x0, x1 = mirror.BBOX
    roi[z0:z1, x0:x1] = 1
    roi_device = jnp.asarray(roi)
    basis = jnp.asarray(controls["basis_matrix"])
    target_boundary = jnp.asarray(target["boundary"])

    def objective(q):
        power = mirror.power_from_q(basis, q)
        result = primal(power)
        eta_xz = result["eta"].reshape((*mirror.SHAPE, -1))[:, 50]
        boundary = roi_soft_boundary(eta_xz, roi_device, mirror.BBOX, beta=10.)
        if boundary.shape != target_boundary.shape:
            raise ValueError("Candidate and target WD image shapes differ")
        total, terms = visual.loss(boundary[None])
        return total, dict(**terms, eta=result["eta"], power_W=power, rectangular_boundary=boundary,
                           objective_boundary_mse=jnp.mean((boundary - target_boundary) ** 2),
                           fired=result["state"].fired, blocked=result["blocked"],
                           maximum_opportunities=result["maximum_opportunities"],
                           **{key: result[key] for key in reference.HEALTH})

    q0 = jnp.asarray(mirror.initial_q(num_coefficients))
    wd.event("building", physical_gpu=args.physical_gpu, power_scale_W=mirror.POWER_SCALE_W)
    forward = jax.jit(objective).lower(q0).compile()
    gradient = jax.jit(jax.value_and_grad(objective, has_aux=True)).lower(q0).compile()
    colors = np.asarray(build_orientation_bank(int(problem["config"].num_orientations), seed=1).ipf_z_colors)
    return dict(problem=problem, shape=mirror.SHAPE, controls=controls,
                forward_compiled=forward, gradient_compiled=gradient, full_maximum=maximum,
                source_metadata=provenance, colors=colors,
                liquidus_temperature=problem["config"].nucleation.liquidus_temperature)


def save_morphology(args, exp, state, eta, *, milestone, best):
    import jax
    maximum, seconds = base._run_compiled(exp["full_maximum"], state["power_W"])
    maximum = np.asarray(jax.device_get(maximum)).reshape(-1)
    eta = np.asarray(eta)
    parity = wd.geometry.temperature_parity(maximum.reshape(mirror.SHAPE)[:, 50], state["maximum_temperature_xz"])
    if not parity["passed"] or eta.shape != (int(np.prod(mirror.SHAPE)), len(exp["colors"])):
        raise RuntimeError("STOP: full morphology and evaluated state mismatch")
    if eta.dtype != np.float32 or maximum.dtype != np.float32 or not np.isfinite(eta).all():
        raise RuntimeError("STOP: full morphology dtype/finite mismatch")
    values = dict(state, eta=eta, maximum_temperature=maximum, colors=exp["colors"],
                  liquidus_temperature=np.asarray(exp["liquidus_temperature"]),
                  source_commit=np.asarray(args.source_commit),
                  eta_source=np.asarray("actual optimization forward"),
                  maximum_temperature_source=np.asarray("original thermal-only streaming maximum"))
    u = int(state["update"])
    destinations = []
    if milestone:
        role = "initial" if u == 0 else "final" if u == mirror.N_UPDATES else "candidate"
        destinations.append((f"u{u:02d}.npz", role, f"u{u}"))
    if best:
        destinations.append(("best.npz", "best", f"Best u{u}"))
    for name, role, label in destinations:
        path = args.output_dir / "numpy/morphology" / name
        base._atomic_savez(path, **values, state_role=np.asarray(role), label=np.asarray(label))
        with np.load(path, allow_pickle=False) as saved:
            for key in ("q", "power_W", "update", "adam_count", "shape_zyx"):
                np.testing.assert_array_equal(saved[key], state[key])
    wd.event("morphology_saved", update=u, milestone=milestone, best=best, thermal_seconds=seconds)


def run(args, *, num_coefficients=12, frozen_scales=None, startup_smoke=None):
    import jax
    import jax.numpy as jnp
    import optax
    import torch

    if jax.config.jax_enable_x64 or jax.devices()[0].platform != "gpu" or not jax.devices("cpu"):
        raise RuntimeError("STOP: FP32 GPU and CPU callback backend required")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.physical_gpu):
        raise RuntimeError("STOP: physical GPU selection mismatch")
    sketch_path = getattr(args, "sketch_target", None)
    if sketch_path is not None:
        from src.pf.tasks.stochastic_gradient.sketch_target_2um import load_target
        target_path = sketch_path
        target = load_target(target_path, mirror.BOUNDARY_SHAPE)
        if frozen_scales is not None or startup_smoke is not None:
            raise ValueError("Sketch uses actual-u0 normalization without an extra smoke")
    else:
        target_path = args.target_dir / "numpy/mirror_target.npz"
        target = mirror.read(target_path)
        mirror.validate_target(target)
    if frozen_scales is None:
        visual = InitialNormalizedLoss(target["boundary"][None], args.output_dir / "reports/normalization.json",
                                       density_enabled=sketch_path is None)
    else:
        visual = wd.LocalWassersteinDensity(target["boundary"][None], frozen_scales)
        base._atomic_json(args.output_dir / "reports/normalization.json", dict(scales=visual.scales,
            source="frozen 12D formal run configuration", reference_config=str(args.reference_config), extra_pf_calls=0))
    if sketch_path is not None:
        from src.pf.tasks.stochastic_gradient.sketch_target_2um import verify_wd_target
        verify_wd_target(visual, target_path, args.output_dir)
    config = dict(source_commit=args.source_commit,
        production_base_commit="0eae814db3faeea490a4376ce3c4ad75a6bd2715",
        target_archive=str(target_path),
        source_provenance=json.loads(str(target["provenance_json"])), target_kind="sketch PNG target" if sketch_path is not None else "synthetic morphology target",
        input_dir=str(args.input_dir), physical_gpu=args.physical_gpu, physics=reference.PHYSICS,
        initial=dict(seed=2, q=mirror.initial_q(num_coefficients).tolist(), power_W=mirror.INITIAL_POWER_W),
        controller=dict(dof=num_coefficients, bins=134, power_scale_W=mirror.POWER_SCALE_W, mapping="P=800*(B@q)", clip=[0., 1.]),
        optimizer=dict(name="Adam", beta1=ADAM["b1"], beta2=ADAM["b2"], epsilon=ADAM["eps"],
                       learning_rate_q=LEARNING_RATE, updates=mirror.N_UPDATES, fresh=True, retain_moments_after_clip=True),
        loss=dict(fixed_bbox=list(mirror.BBOX), boundary_beta=10., vertical_flip=True,
                  formula="WD/WD0" if sketch_path is not None else "WD/WD0 + density/density0", normalization=visual.scales), visual_loss=visual.metadata,
        morphology_updates=list(mirror.MILESTONES), best_definition="minimum total; earliest tie",
        independent_metrics=dict(boundary_mse="native 101x499 canvas", melt="hard ROI IoU/Dice, evaluation only"),
        environment={key: os.environ.get(key) for key in ("JAX_ENABLE_X64", "JAX_PLATFORMS", "CUDA_VISIBLE_DEVICES",
                     "XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_PYTHON_CLIENT_MEM_FRACTION", "TF_GPU_ALLOCATOR")},
        versions=dict(jax=jax.__version__, torch=torch.__version__, optax=optax.__version__))
    summary = dict(complete=False, software_valid=False, stage="building", evaluated_states=0,
                   completed_updates=0, active_update=0, pf_value_gradient_calls=0, terminal_forward_calls=0,
                   normalization_forward_calls=0, source_commit=args.source_commit)
    def persist():
        summary["updated_at_unix"] = time.time()
        base._atomic_json(args.output_dir / "reports/summary.json", summary)
    base._atomic_json(args.output_dir / "reports/run_config.json", config)
    persist()
    exp = build_experiment(args, target, visual, num_coefficients=num_coefficients)
    provenance = exp["source_metadata"]
    config["candidate_inputs"] = dict(seed2_initial=provenance["initial"],
                                     seed1_reference=provenance["target"], crn=provenance["crn"])
    base._atomic_savez(args.output_dir / "numpy/controller.npz", **exp["controls"],
                       power_scale_W=np.asarray(mirror.POWER_SCALE_W, np.float32))
    base._atomic_json(args.output_dir / "reports/run_config.json", config)
    if startup_smoke is not None:
        summary.update(stage="smoke", smoke_forward_calls=0, smoke_value_gradient_calls=0)
        persist()
        startup_smoke(args, exp, visual, summary, persist)
    thermal = wd.thermal_functions(exp)
    q = jnp.asarray(mirror.initial_q(num_coefficients))
    optimizer = optax.adam(LEARNING_RATE, **ADAM)
    optimizer_state = optimizer.init(q)
    if startup_smoke is not None:
        wd.event("formal_fresh_start", dof=num_coefficients, adam_count=int(optimizer_state[0].count),
                 q_min=float(q.min()), q_mean=float(q.mean()), q_max=float(q.max()))
    rows, updates = [], []
    best_loss, best_update = float("inf"), 0
    for u in range(mirror.N_UPDATES + 1):
        terminal = u == mirror.N_UPDATES
        summary.update(active_update=u, stage="terminal_forward" if terminal else "optimizing")
        summary["terminal_forward_calls" if terminal else "pf_value_gradient_calls"] += 1
        persist()
        wd.event("state_started", update=u, terminal=terminal)
        result, seconds = base._run_compiled(exp["forward_compiled"] if terminal else exp["gradient_compiled"], q)
        result = jax.device_get(result)
        if terminal:
            (value, aux), gradient = result, None
        else:
            (value, aux), gradient = result
        state, row = wd.capture(args, exp, visual, u, q, value, aux, seconds, thermal, gradient)
        np.testing.assert_allclose(state["power_W"], np.asarray(mirror.power_from_q(exp["controls"]["basis_matrix"], q)),
                                   rtol=0, atol=mirror.POWER_ATOL_W)
        row.update(mirror.independent_metrics(state["boundary"], state["maximum_temperature_xz"], target))
        if not all(v is None or np.isfinite(v) for v in (row[k] for k in
                   (*visual.names, "boundary_mse", "mirror_melt_iou", "mirror_melt_dice"))):
            raise RuntimeError(f"STOP: nonfinite state metrics u{u}")
        if state["power_W"].min() < -mirror.POWER_ATOL_W or state["power_W"].max() > mirror.POWER_SCALE_W + mirror.POWER_ATOL_W:
            raise RuntimeError("STOP: power mapping outside configured bounds")
        row.update(q_min=float(np.min(q)), q_mean=float(np.mean(q)), q_max=float(np.max(q)),
                   adam_count=int(optimizer_state[0].count), q_at_zero_count=int(np.count_nonzero(np.asarray(q) == 0)),
                   q_at_one_count=int(np.count_nonzero(np.asarray(q) == 1)),
                   power_at_zero_count=int(np.count_nonzero(state["power_W"] <= mirror.POWER_ATOL_W)),
                   power_at_upper_count=int(np.count_nonzero(state["power_W"] >= mirror.POWER_SCALE_W - mirror.POWER_ATOL_W)),
                   q_gradient_l2=None if terminal else float(np.linalg.norm(np.asarray(gradient, np.float64))),
                   gradient_evaluated=not terminal)
        state.update(adam_mu=np.asarray(optimizer_state[0].mu), adam_nu=np.asarray(optimizer_state[0].nu),
                     adam_count=np.asarray(optimizer_state[0].count),
                     power_scale_W=np.asarray(mirror.POWER_SCALE_W, np.float32),
                     gradient_evaluated=np.asarray(not terminal))
        if not terminal:
            state["gradient_q"] = np.asarray(gradient)
        for key in ("boundary_mse", "mirror_melt_iou", "mirror_melt_dice"):
            if row[key] is not None:
                state[key] = np.asarray(row[key], np.float64)
        if int(state["adam_count"]) != u:
            raise RuntimeError("STOP: state and Adam count disagree")
        if u == 0:
            np.testing.assert_array_equal(state["q"], mirror.initial_q(num_coefficients))
            np.testing.assert_allclose(state["power_W"], mirror.INITIAL_POWER_W, rtol=0, atol=mirror.POWER_ATOL_W)
            np.testing.assert_allclose([value, row["wd_normalized"], row["density_normalized"]], [1., 1., 0.] if sketch_path is not None else [2., 1., 1.], rtol=1.e-5, atol=1.e-6)
            config["loss"]["normalization"] = visual.scales
            config["visual_loss"] = visual.metadata
            base._atomic_json(args.output_dir / "reports/run_config.json", config)
            base._atomic_json(args.output_dir / "reports/u0_check.json", dict(passed=True, scales=visual.scales,
                power_W=state["power_W"].tolist(), gradient_q=np.asarray(gradient).tolist(),
                gradient_q_l2=row["q_gradient_l2"], total=float(value), pf_health={k:row[k] for k in reference.HEALTH}))
        base._atomic_savez(args.output_dir / f"numpy/u{u:02d}.npz", **state)
        is_best = float(value) < best_loss
        if is_best:
            best_loss, best_update = float(value), u
        if u in mirror.MILESTONES or is_best:
            save_morphology(args, exp, state, aux["eta"], milestone=u in mirror.MILESTONES, best=is_best)
        if is_best:
            save_checkpoint(args.output_dir / "checkpoints/best.npz", q, optimizer_state, u, value, config)
        save_checkpoint(args.output_dir / "checkpoints/latest.npz", q, optimizer_state, u, value, config)
        row.update(best_update_so_far=best_update, best_loss_so_far=best_loss)
        rows.append(row)
        base._atomic_csv(args.output_dir / "reports/states.csv", rows, tuple(rows[0]))
        summary.update(evaluated_states=len(rows), completed_updates=u, last_state=row,
                       best_update=best_update, best_loss=best_loss, software_valid=True)
        persist()
        wd.event("state", update=u, total=float(value), best_update=best_update, **{k:row[k] for k in
            ("wd_raw", "wd_normalized", "density_raw", "density_normalized", "q_gradient_l2",
             "P_min", "P_mean", "P_max", "q_min", "q_mean", "q_max", "P_front_mean", "P_back_mean",
             "mirror_melt_iou", "mirror_melt_dice", "boundary_mse", "power_at_zero_count", "power_at_upper_count")})
        if u == 1:
            direction_path = args.output_dir / "reports/initial_direction.json"
            direction = json.loads(direction_path.read_text())
            np.testing.assert_allclose(direction["power_u1_W"], state["power_W"], rtol=0, atol=mirror.POWER_ATOL_W)
            direction["verified_against_saved_u1"] = True
            base._atomic_json(direction_path, direction)
        if terminal:
            break
        current = np.asarray(q)
        raw, optimizer_state = optimizer.update(jnp.asarray(gradient), optimizer_state, q)
        q = jnp.clip(optax.apply_updates(q, raw), 0., 1.)
        if not all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves((q, raw, optimizer_state))):
            raise RuntimeError(f"STOP: nonfinite Adam update u{u}")
        arrays, update = update_record(u, current, np.asarray(gradient), np.asarray(raw), np.asarray(q), optimizer_state[0])
        base._atomic_savez(args.output_dir / f"numpy/update_{u:02d}.npz", **arrays)
        updates.append(update)
        base._atomic_csv(args.output_dir / "reports/updates.csv", updates, tuple(updates[0]))
        if u == 0:
            direction = initial_direction(exp["controls"]["basis_matrix"], gradient, current, np.asarray(q))
            base._atomic_json(args.output_dir / "reports/initial_direction.json", direction)
            wd.event("initial_direction", **direction)
        summary.update(completed_updates=u + 1, active_update=u + 1, stage="optimizing")
        persist()
        del result, aux
    if len(rows) != 51 or len(updates) != 50:
        raise RuntimeError("STOP: expected 51 states and 50 updates")
    summary.update(complete=True, software_valid=True, stage="complete")
    persist()
    wd.event("complete", best_update=best_update, best_loss=best_loss, final_loss=rows[-1]["total_loss"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    target_group = parser.add_mutually_exclusive_group(required=True)
    target_group.add_argument("--target-dir", type=Path)
    target_group.add_argument("--sketch-target", type=Path)
    parser.add_argument("--num-coefficients", type=int, choices=(12, 100), default=12)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--physical-gpu", type=int, choices=(0, 1), required=True)
    parser.add_argument("--source-commit", required=True)
    args = parser.parse_args()
    for name in ("input_dir", "target_dir", "sketch_target", "output_dir"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.resolve())
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name in ("reports", "numpy/morphology", "checkpoints"):
        (args.output_dir / name).mkdir(parents=True)
    try:
        run(args, num_coefficients=args.num_coefficients)
    except Exception as error:
        base._atomic_json(args.output_dir / "reports/runner_error.json",
                          dict(error=f"{type(error).__name__}: {error}", source_commit=args.source_commit))
        raise


if __name__ == "__main__":
    main()
