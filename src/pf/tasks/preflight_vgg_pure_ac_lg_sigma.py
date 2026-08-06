"""Validate the paired calibration on one fixed physical time grid."""

import argparse
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.calibration import ambbench_case0, vgg_bridge
from src.pf.calibration.lg_sigma_reparameterization import decode_lg_sigma
from src.pf.calibration.pure_ac_vgg import (
    BOUNDARY_BETA,
    BOUNDARY_RENDERER,
    HARD_BOUNDARY_DEFINITION,
    KAPPA_G_REF,
    M_G_REF,
    PURE_AC_TOTAL_TIME,
    SOFT_BOUNDARY_DEFINITION,
    boundary_native_shape,
    hard_boundary_from_eta,
    initial_q,
    make_dynamic_l0_isotropic_rhs,
    make_objective,
    measure_reference_width,
    parameters_from_q,
    reference_state_and_loss,
    soft_boundary_from_eta,
    time_step_for_n_steps,
)
from src.pf.config import ModelConfig


def _prepare_output(out_dir):
    out_dir = Path(out_dir)
    live_log = out_dir / "logs" / "preflight.log"
    if out_dir.exists():
        existing = [
            path
            for path in out_dir.rglob("*")
            if path.is_file() and path != live_log
        ]
        if existing:
            raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    reports_dir = out_dir / "reports"
    numpy_dir = out_dir / "numpy"
    logs_dir = out_dir / "logs"
    for directory in (reports_dir, numpy_dir, logs_dir):
        directory.mkdir(parents=True, exist_ok=True)
    return out_dir, reports_dir, numpy_dir


def _host_width_report(width):
    return {
        key: value
        for key, value in width.items()
        if key not in ("profile_x", "profile_eta")
    }


def _finite_tree(tree):
    leaves = jax.tree_util.tree_leaves(tree)
    return all(np.all(np.isfinite(np.asarray(leaf))) for leaf in leaves)


def _circle_initial_eta(grid_shape, dx, lg):
    nz, ny, nx = grid_shape
    if nz != 1:
        raise ValueError("shrinking-circle diagnostic requires nz=1")
    y, x = np.meshgrid(
        np.arange(ny, dtype=np.float32),
        np.arange(nx, dtype=np.float32),
        indexing="ij",
    )
    center_y = 0.5 * (ny - 1)
    center_x = 0.5 * (nx - 1)
    radius = 20.0 * dx
    distance = np.sqrt((x - center_x) ** 2 + (y - center_y) ** 2) * dx
    logistic_scale = lg / (2.0 * np.log(9.0))
    eta0 = 1.0 / (1.0 + np.exp((distance - radius) / logistic_scale))
    eta = np.stack((eta0, 1.0 - eta0), axis=-1)
    return jnp.asarray(eta.reshape((-1, 2)), dtype=jnp.float32)


def _shrinking_circle_diagnostic(base_config, *, lg_ref, n_steps):
    dx = float(base_config.spacing[0])
    config = ModelConfig(
        grid_shape=(1, 96, 96),
        spacing=(dx, dx, dx),
        dt=base_config.dt,
        num_orientations=2,
        material=base_config.material,
        nucleation=base_config.nucleation,
        anisotropy_epsilon=0.0,
    )
    rhs = make_dynamic_l0_isotropic_rhs(config)
    temperature = jnp.full((96 * 96,), 1500.0, dtype=jnp.float32)
    def integrate(eta, m_g, kappa_g, L0_eff):
        def outer(_, values):
            return values + config.dt * rhs(
                values,
                temperature,
                m_g,
                kappa_g,
                L0_eff,
            )

        return jax.lax.fori_loop(0, int(n_steps), outer, eta)

    integrate = jax.jit(integrate)
    rows = []
    for lg_over_dx in (4.0, float(lg_ref / dx), 8.0):
        decoded = decode_lg_sigma(
            jnp.log(jnp.asarray(lg_over_dx)),
            jnp.asarray(0.0),
            dx=dx,
            lg_ref=lg_ref,
            m_g_ref=M_G_REF,
            kappa_g_ref=KAPPA_G_REF,
            L0_ref=config.material.L0,
        )
        eta_initial = _circle_initial_eta(
            config.grid_shape, dx, float(decoded["lg"])
        )
        eta_final = integrate(
            eta_initial,
            decoded["m_g"],
            decoded["kappa_g"],
            decoded["L0_eff"],
        )
        eta_final.block_until_ready()
        initial_host = np.asarray(eta_initial)
        final_host = np.asarray(eta_final)
        initial_area = int(np.count_nonzero(initial_host[:, 0] > initial_host[:, 1]))
        final_area = int(np.count_nonzero(final_host[:, 0] > final_host[:, 1]))
        rows.append(
            {
                "lg_over_dx": lg_over_dx,
                "m_g": float(decoded["m_g"]),
                "kappa_g": float(decoded["kappa_g"]),
                "L0_eff": float(decoded["L0_eff"]),
                "initial_area_cells": initial_area,
                "final_area_cells": final_area,
                "area_change_cells": final_area - initial_area,
                "relative_area_change": (final_area - initial_area)
                / max(initial_area, 1),
                "finite": bool(np.all(np.isfinite(final_host))),
            }
        )
    return {
        "gate": False,
        "temperature_K": 1500.0,
        "grid_shape_zyx": list(config.grid_shape),
        "initial_radius_over_dx": 20.0,
        "n_steps": int(n_steps),
        "dt": config.dt,
        "total_time": int(n_steps) * config.dt,
        "time_integrator": "single_explicit_euler_update_per_time_step",
        "rows": rows,
    }


def run(namespace):
    out_dir, reports_dir, numpy_dir = _prepare_output(namespace.out_dir)
    started = time.time()
    dt = time_step_for_n_steps(namespace.n_steps)
    base_config = ambbench_case0.model_config(dt)._replace(anisotropy_epsilon=0.0)
    width = measure_reference_width(dx=base_config.spacing[0])
    np.savez(
        numpy_dir / "reference_interface_profile.npz",
        x=width["profile_x"],
        eta=width["profile_eta"],
        measured_lg=width["measured_lg"],
        coordinate_lg=width["coordinate_lg"],
    )
    width_report = _host_width_report(width)
    if not width_report["converged"]:
        report = {
            "complete": False,
            "failure": "reference_width_not_converged",
            "width_measurement": width_report,
        }
        (reports_dir / "preflight.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        raise SystemExit(1)

    vgg_bridge.configure(
        device=namespace.vgg_device,
        style_layers=("conv2_1", "conv3_1"),
        content_layers=("conv5_2",),
        style_weight=1.0,
        content_weight=0.05,
        use_feature_mask=True,
    )
    target = vgg_bridge.target_metadata()
    del target
    problem = ambbench_case0.build_case0_problem(
        n_steps=namespace.n_steps,
        chunk=namespace.chunk,
        dt=dt,
        total_time=PURE_AC_TOTAL_TIME,
    )
    config = problem["config"]._replace(anisotropy_epsilon=0.0)
    lg_ref = float(width_report["coordinate_lg"])
    q_points = [
        ("baseline", initial_q("lg_sigma", config=config, lg_ref=lg_ref)),
        ("lg4_sigma0p7", jnp.log(jnp.asarray([4.0, 0.7], dtype=jnp.float32))),
        ("lg4_sigma1p5", jnp.log(jnp.asarray([4.0, 1.5], dtype=jnp.float32))),
        ("lg8_sigma0p7", jnp.log(jnp.asarray([8.0, 0.7], dtype=jnp.float32))),
        ("lg8_sigma1p5", jnp.log(jnp.asarray([8.0, 1.5], dtype=jnp.float32))),
        (
            "observed_7500_step_failure",
            jnp.log(
                jnp.asarray(
                    [3.939256429672241, 1.4990109205245972],
                    dtype=jnp.float32,
                )
            ),
        ),
    ]
    reference = reference_state_and_loss(
        problem,
        vgg_bridge,
        n_steps=namespace.n_steps,
        chunk=namespace.chunk,
    )
    expected_boundary_shape = boundary_native_shape(config)
    if tuple(reference["soft_boundary"].shape) != expected_boundary_shape:
        raise ValueError(
            "soft boundary is not native edge-centered shape "
            f"{expected_boundary_shape}"
        )
    if tuple(reference["hard_boundary"].shape) != expected_boundary_shape:
        raise ValueError(
            "hard boundary is not native edge-centered shape "
            f"{expected_boundary_shape}"
        )
    functions = make_objective(
        problem,
        vgg_bridge,
        parameterization="lg_sigma",
        lg_ref=lg_ref,
        reference_vgg_loss=reference["vgg_loss"],
        n_steps=namespace.n_steps,
        chunk=namespace.chunk,
    )
    value_and_grad = jax.jit(
        jax.value_and_grad(functions["objective_with_aux"], has_aux=True)
    )
    validation = {
        "points": [],
        "all_finite": True,
        "reference_vgg_loss": float(reference["vgg_loss"]),
        "boundary_native_shape": list(expected_boundary_shape),
    }
    for name, q in q_points:
        (loss, aux), gradient = value_and_grad(q)
        jax.block_until_ready((loss, aux, gradient))
        finite = _finite_tree((loss, aux, gradient))
        row = {
            "name": name,
            "q": np.asarray(q).tolist(),
            "total_loss": float(np.asarray(loss)),
            "vgg_loss": float(np.asarray(aux["vgg_loss"])),
            "normalized_vgg_loss": float(
                np.asarray(aux["normalized_vgg_loss"])
            ),
            "oob_loss": float(np.asarray(aux["oob_loss"])),
            "gradient_q": np.asarray(gradient).tolist(),
            "lg_over_dx": float(np.asarray(aux["lg_over_dx"])),
            "sigma_scale": float(np.asarray(aux["sigma_scale"])),
            "finite": bool(finite),
        }
        validation["points"].append(row)
        validation["all_finite"] = validation["all_finite"] and finite
        print(json.dumps(row), flush=True)

    if not validation["all_finite"]:
        report = {
            "complete": False,
            "failure": "nonfinite_fixed_time_grid_validation",
            "n_steps": namespace.n_steps,
            "chunk": namespace.chunk,
            "total_time": PURE_AC_TOTAL_TIME,
            "dt": config.dt,
            "width_measurement": width_report,
            "fixed_time_grid_validation": validation,
        }
        (reports_dir / "preflight.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        raise SystemExit(1)

    selected_reference_loss = float(reference["vgg_loss"])
    del reference
    jax.clear_caches()
    raw_functions = make_objective(
        problem,
        vgg_bridge,
        parameterization="raw",
        lg_ref=lg_ref,
        reference_vgg_loss=selected_reference_loss,
        n_steps=namespace.n_steps,
        chunk=namespace.chunk,
    )
    new_functions = make_objective(
        problem,
        vgg_bridge,
        parameterization="lg_sigma",
        lg_ref=lg_ref,
        reference_vgg_loss=selected_reference_loss,
        n_steps=namespace.n_steps,
        chunk=namespace.chunk,
    )
    raw_q0 = initial_q("raw", config=config, lg_ref=lg_ref)
    new_q0 = initial_q("lg_sigma", config=config, lg_ref=lg_ref)
    raw_eta, _ = jax.jit(raw_functions["state_from_q"])(raw_q0)
    new_eta, _ = jax.jit(new_functions["state_from_q"])(new_q0)
    raw_eta.block_until_ready()
    new_eta.block_until_ready()
    state_max_abs_difference = float(jnp.max(jnp.abs(raw_eta - new_eta)))
    raw_soft = soft_boundary_from_eta(raw_eta, config=config)
    new_soft = soft_boundary_from_eta(new_eta, config=config)
    raw_hard = hard_boundary_from_eta(raw_eta, config=config)
    new_hard = hard_boundary_from_eta(new_eta, config=config)
    raw_vgg_loss = vgg_bridge.jax_forward_loss_only(raw_soft)
    new_vgg_loss = vgg_bridge.jax_forward_loss_only(new_soft)
    jax.block_until_ready(
        (raw_soft, new_soft, raw_hard, new_hard, raw_vgg_loss, new_vgg_loss)
    )
    soft_boundary_max_abs_difference = float(
        jnp.max(jnp.abs(raw_soft - new_soft))
    )
    hard_boundary_max_abs_difference = float(
        jnp.max(jnp.abs(raw_hard - new_hard))
    )
    vgg_loss_abs_difference = abs(float(raw_vgg_loss) - float(new_vgg_loss))
    raw_values = parameters_from_q(
        raw_q0,
        parameterization="raw",
        config=config,
        lg_ref=lg_ref,
    )
    new_values = parameters_from_q(
        new_q0,
        parameterization="lg_sigma",
        config=config,
        lg_ref=lg_ref,
    )
    parameter_relative_differences = {
        key: abs(float(raw_values[key]) - float(new_values[key]))
        / max(abs(float(raw_values[key])), 1e-30)
        for key in ("m_g", "kappa_g", "L0_eff")
    }
    baseline_equivalence = {
        "raw_q0": np.asarray(raw_q0).tolist(),
        "lg_sigma_q0": np.asarray(new_q0).tolist(),
        "parameter_relative_differences": parameter_relative_differences,
        "state_max_abs_difference": state_max_abs_difference,
        "soft_boundary_max_abs_difference": soft_boundary_max_abs_difference,
        "hard_boundary_max_abs_difference": hard_boundary_max_abs_difference,
        "vgg_loss_abs_difference": vgg_loss_abs_difference,
        "boundary_native_shape": list(raw_soft.shape),
        "pass": bool(
            max(parameter_relative_differences.values()) <= 1e-6
            and state_max_abs_difference <= 1e-6
            and soft_boundary_max_abs_difference <= 1e-6
            and hard_boundary_max_abs_difference <= 1e-6
            and vgg_loss_abs_difference <= 1e-6
            and tuple(raw_soft.shape) == boundary_native_shape(config)
        ),
    }
    circle_steps = int(round(namespace.circle_total_time / config.dt))
    circle = _shrinking_circle_diagnostic(
        config,
        lg_ref=lg_ref,
        n_steps=circle_steps,
    )
    report = {
        "complete": bool(baseline_equivalence["pass"]),
        "model": "pure_isotropic_allen_cahn_with_algebraic_zeta_T",
        "straight_through": False,
        "image_st": False,
        "boundary_renderer": BOUNDARY_RENDERER,
        "boundary_native_shape": list(boundary_native_shape(config)),
        "boundary_beta": BOUNDARY_BETA,
        "soft_boundary_definition": SOFT_BOUNDARY_DEFINITION,
        "hard_boundary_definition": HARD_BOUNDARY_DEFINITION,
        "native_boundary_resize_before_crop": False,
        "n_steps": namespace.n_steps,
        "chunk": namespace.chunk,
        "total_time": PURE_AC_TOTAL_TIME,
        "dt": config.dt,
        "time_integrator": "single_explicit_euler_update_per_time_step",
        "phase_field_updates": namespace.n_steps,
        "reference_vgg_loss": selected_reference_loss,
        "reference_vgg_loss_is_precomputed_constant": True,
        "width_measurement": width_report,
        "fixed_time_grid_validation": validation,
        "baseline_equivalence": baseline_equivalence,
        "shrinking_circle": circle,
        "vgg": vgg_bridge.config_metadata(),
        "elapsed_seconds": time.time() - started,
        "jax_backend": jax.default_backend(),
        "jax_devices": [str(device) for device in jax.devices()],
        "output_dir": str(out_dir),
    }
    report_path = reports_dir / "preflight.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if not report["complete"]:
        raise SystemExit(1)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-steps", type=int, default=10000)
    parser.add_argument("--chunk", type=int, default=100)
    parser.add_argument("--circle-total-time", type=float, default=4e-4)
    parser.add_argument(
        "--vgg-device", choices=("cpu", "cuda", "mps", "auto"), default="cuda"
    )
    namespace = parser.parse_args()
    run(namespace)


if __name__ == "__main__":
    main()
