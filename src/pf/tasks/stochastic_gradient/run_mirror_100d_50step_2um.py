"""100D Mirror capacity A/B: frozen 12D loss, isolated smoke, fresh 50 updates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.pf.tasks.stochastic_gradient import mirror_morphology_2um as mirror
from src.pf.tasks.stochastic_gradient import run_mirror_morphology_design_2um as shared

N_CTRL = 100


def reference_scales(config, target):
    """Keep the source and objective of the selected formal 12D experiment."""
    expected_optimizer = dict(name="Adam", beta1=.9, beta2=.999, epsilon=1e-8,
        learning_rate_q=.1, updates=50, fresh=True, retain_moments_after_clip=True)
    if config["physics"] != shared.reference.PHYSICS or config["optimizer"] != expected_optimizer:
        raise RuntimeError("STOP: 12D reference physics/optimizer differ")
    if config["controller"] != dict(dof=12, bins=134, power_scale_W=800., mapping="P=800*(B@q)", clip=[0., 1.]):
        raise RuntimeError("STOP: unexpected 12D reference controller")
    if config["initial"]["seed"] != 2 or config["initial"]["power_W"] != 150.:
        raise RuntimeError("STOP: reference initialization differs")
    np.testing.assert_array_equal(config["initial"]["q"], mirror.initial_q())
    loss = config["loss"]
    if (loss["fixed_bbox"] != list(mirror.BBOX) or loss["boundary_beta"] != 10.
            or not loss["vertical_flip"] or loss["formula"] != "WD/WD0 + density/density0"):
        raise RuntimeError("STOP: reference observation/loss differs")
    if config["source_provenance"] != json.loads(str(target["provenance_json"])):
        raise RuntimeError("STOP: reference Source differs")
    return dict(loss["normalization"])


def controller_check():
    import jax
    import jax.numpy as jnp
    from src.pf.ss316l_design.roi_vgg_design import emission_schedule_from_process

    if len(jax.devices("gpu")) != 1:
        raise RuntimeError("STOP: exactly one visible JAX GPU required")
    controls = mirror.basis_data(N_CTRL)
    basis, q = controls["basis_matrix"], mirror.initial_q(N_CTRL)
    power = np.asarray(mirror.power_from_q(basis, jnp.asarray(q)))
    _, times, _, _ = emission_schedule_from_process(jnp.asarray(power), 134,
                                                   fixed_velocity_mm_per_s=700.)
    if basis.shape != (134, N_CTRL) or power.shape != np.asarray(times).shape or power.shape != (134,):
        raise RuntimeError("STOP: controller/time-grid dimensions differ")
    if not np.isfinite(basis).all() or not np.isfinite(power).all():
        raise RuntimeError("STOP: nonfinite controller mapping")
    np.testing.assert_allclose(power, 150., rtol=0, atol=mirror.POWER_ATOL_W)
    shared.wd.event("controller_check", dof=N_CTRL, basis_shape=list(basis.shape), mapping="P=800*(B@q)",
        implementation="diagnose_bspline_time_control_2um._build_basis(100), reused from sandwich d13d3cb",
        q_initial=.1875, P_min=float(power.min()), P_mean=float(power.mean()), P_max=float(power.max()),
        jax_devices=[str(d) for d in jax.devices("gpu")], torch_image_gradient_device="cpu")


def check_u0(value, aux, visual, gradient=None):
    q = mirror.initial_q(N_CTRL)
    row = shared.wd.shared.state_record(0, q, np.asarray(aux["power_W"]), float(value), aux, 0., visual)
    reasons = shared.wd.normalized._invalid_state_reasons(row, q, gradient)
    if reasons or not np.isfinite(np.asarray(aux["eta"])).all():
        raise RuntimeError(f"STOP: invalid smoke u0: {reasons}")
    if gradient is not None and (gradient.shape != (N_CTRL,) or not np.isfinite(gradient).all()):
        raise RuntimeError("STOP: invalid 100D production gradient")
    np.testing.assert_allclose(aux["power_W"], 150., rtol=0, atol=mirror.POWER_ATOL_W)
    np.testing.assert_allclose([value, aux["wd_normalized"], aux["density_normalized"]],
                               [2., 1., 1.], rtol=1e-5, atol=1e-6)


def trial_update(q, gradient, basis):
    import jax
    import jax.numpy as jnp
    import optax

    optimizer = optax.adam(shared.LEARNING_RATE, **shared.ADAM)
    raw, trial_state = optimizer.update(jnp.asarray(gradient), optimizer.init(q), q)
    trial_q = jnp.clip(optax.apply_updates(q, raw), 0., 1.)
    trial_power = mirror.power_from_q(basis, trial_q)
    if not all(np.isfinite(np.asarray(a)).all() for a in jax.tree_util.tree_leaves((trial_q, trial_power, trial_state))):
        raise RuntimeError("STOP: nonfinite smoke Adam trial")
    return trial_q, trial_power, trial_state


def smoke(args, exp, visual, summary, persist):
    import jax
    import jax.numpy as jnp

    if any(p.device.type != "cpu" for p in visual.model.parameters()) or any(t.device.type != "cpu" for t in visual.target_density):
        raise RuntimeError("STOP: WD/Torch image gradient must remain on CPU")
    q = jnp.asarray(mirror.initial_q(N_CTRL))
    summary["smoke_forward_calls"] += 1
    persist()
    shared.wd.event("smoke_forward_started")
    result, seconds = shared.base._run_compiled(exp["forward_compiled"], q)
    value, aux = jax.device_get(result)
    report = dict(passed=False, forward_seconds=seconds, total=float(value), scales=visual.scales,
        wd_raw=float(aux["wd_raw"]), density_raw=float(aux["density_raw"]),
        wd_normalized=float(aux["wd_normalized"]), density_normalized=float(aux["density_normalized"]))
    shared.base._atomic_json(args.output_dir / "reports/smoke.json", report)
    shared.wd.event("smoke_forward", **report)
    check_u0(value, aux, visual)
    del result, aux
    summary["smoke_value_gradient_calls"] += 1
    persist()
    shared.wd.event("smoke_backward_started")
    result, seconds = shared.base._run_compiled(exp["gradient_compiled"], q)
    (value, aux), gradient = jax.device_get(result)
    check_u0(value, aux, visual, gradient)
    trial_q, trial_power, trial_state = trial_update(q, gradient, exp["controls"]["basis_matrix"])
    shared.base._atomic_savez(args.output_dir / "numpy/smoke_trial.npz", q=np.asarray(q), gradient_q=gradient,
        trial_q=np.asarray(trial_q), trial_power_W=np.asarray(trial_power),
        trial_adam_mu=np.asarray(trial_state[0].mu), trial_adam_nu=np.asarray(trial_state[0].nu),
        trial_adam_count=np.asarray(trial_state[0].count))
    report.update(passed=True, backward_seconds=seconds, gradient_shape=list(gradient.shape),
        gradient_q_l2=float(np.linalg.norm(gradient.astype(np.float64))), trial_adam_count=int(trial_state[0].count),
        trial_P_min=float(trial_power.min()), trial_P_mean=float(trial_power.mean()), trial_P_max=float(trial_power.max()),
        formal_initial_adam_count=0, trial_discarded=True)
    shared.base._atomic_json(args.output_dir / "reports/smoke.json", report)
    shared.wd.event("smoke_complete", **report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input-dir", "target-dir", "output-dir", "reference-config"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--physical-gpu", type=int, choices=(0,), required=True)
    parser.add_argument("--source-commit", required=True)
    args = parser.parse_args()
    for name in ("input_dir", "target_dir", "output_dir", "reference_config"):
        setattr(args, name, getattr(args, name).resolve())
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name in ("reports", "numpy/morphology", "checkpoints"):
        (args.output_dir / name).mkdir(parents=True)
    try:
        target = mirror.read(args.target_dir / "numpy/mirror_target.npz")
        mirror.validate_target(target)
        config = json.loads(args.reference_config.read_text())
        scales = reference_scales(config, target)
        controller_check()
        shared.run(args, num_coefficients=N_CTRL, frozen_scales=scales, startup_smoke=smoke)
    except Exception as error:
        shared.base._atomic_json(args.output_dir / "reports/runner_error.json",
            dict(error=f"{type(error).__name__}: {error}", source_commit=args.source_commit))
        raise


if __name__ == "__main__":
    main()
