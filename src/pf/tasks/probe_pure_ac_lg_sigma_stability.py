"""Locate the pure-AC stability boundary near the failed lg-sigma proposal."""

import argparse
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.calibration import ambbench_case0, vgg_bridge
from src.pf.calibration.pure_ac_vgg import (
    KAPPA_G_REF,
    M_G_REF,
    PURE_AC_TOTAL_TIME,
    make_dynamic_l0_isotropic_rhs,
    make_objective,
    parameters_from_q,
    time_step_for_n_steps,
)


DEFAULT_SCAN_POINTS = (
    ("corner_l4_s1p5", 4.0, 1.5),
    ("iter69_total_best", 3.9573333263397217, 1.4615787267684937),
    ("iter70_vgg_best", 3.9447171688079834, 1.479472279548645),
    ("iter71_failed", 3.939256429672241, 1.4990109205245972),
    ("l4p02_s1p499", 4.02, 1.4990109205245972),
    ("l4_s1p499", 4.0, 1.4990109205245972),
    ("l3p98_s1p499", 3.98, 1.4990109205245972),
    ("l3p96_s1p499", 3.96, 1.4990109205245972),
    ("l3p94_s1p499", 3.94, 1.4990109205245972),
    ("l3p92_s1p499", 3.92, 1.4990109205245972),
    ("l3p939_s1p46", 3.939256429672241, 1.46),
    ("l3p939_s1p48", 3.939256429672241, 1.48),
    ("l3p939_s1p49", 3.939256429672241, 1.49),
)


def _prepare_output(out_dir):
    out_dir = Path(out_dir)
    live_log = out_dir / "logs" / "probe.log"
    if out_dir.exists():
        existing = [
            path
            for path in out_dir.rglob("*")
            if path.is_file() and path != live_log
        ]
        if existing:
            raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    directories = {
        name: out_dir / name for name in ("logs", "reports", "numpy")
    }
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)
    return out_dir, directories


def make_diagnostic_rhs_components(config, dtype=jnp.float32):
    """Return the two additive terms of the production isotropic AC RHS."""
    nz, ny, nx = config.grid_shape
    num_orientations = config.num_orientations
    hx, hy, hz = config.spacing
    material = config.material

    def components(eta, temperature, m_g, kappa_g, L0_eff):
        eta = jnp.asarray(eta, dtype=dtype)
        temperature = jnp.reshape(temperature, (-1, 1))
        zeta = 0.5 * (
            1.0
            - jnp.tanh(
                1e2
                * (temperature / material.melting_temperature - 1.0)
            )
        )
        sum_squares = jnp.sum(eta**2, axis=1, keepdims=True)
        local_gradient = m_g * (
            eta**3
            - eta
            + 4.0 * eta * (sum_squares - eta**2)
            + 2.0 * (1.0 - zeta) ** 2 * eta
        )

        field = jnp.reshape(eta, (nz, ny, nx, num_orientations))
        minus_x = jnp.concatenate((field[:, :, :1], field[:, :, :-1]), axis=2)
        plus_x = jnp.concatenate((field[:, :, 1:], field[:, :, -1:]), axis=2)
        minus_y = jnp.concatenate((field[:, :1], field[:, :-1]), axis=1)
        plus_y = jnp.concatenate((field[:, 1:], field[:, -1:]), axis=1)
        minus_z = jnp.concatenate((field[:1], field[:-1]), axis=0)
        plus_z = jnp.concatenate((field[1:], field[-1:]), axis=0)
        laplacian = (
            (plus_x - 2.0 * field + minus_x) / hx**2
            + (plus_y - 2.0 * field + minus_y) / hy**2
            + (plus_z - 2.0 * field + minus_z) / hz**2
        ).reshape((-1, num_orientations))
        mobility = L0_eff * jnp.exp(
            -material.Qg / (temperature * material.gas_const)
        )
        local_rhs = -mobility * local_gradient
        gradient_rhs = mobility * kappa_g * laplacian
        return local_rhs, gradient_rhs, mobility.reshape(-1), zeta.reshape(-1)

    return components


def _finite_abs_max(values):
    absolute = jnp.abs(values)
    return jnp.max(jnp.where(jnp.isfinite(absolute), absolute, 0.0))


def _finite_min(values):
    return jnp.min(jnp.where(jnp.isfinite(values), values, jnp.inf))


def _finite_max(values):
    return jnp.max(jnp.where(jnp.isfinite(values), values, -jnp.inf))


def make_instrumented_simulator(problem, *, n_steps):
    """Run one explicit AC update per fixed time step and retain diagnostics."""
    n_steps = int(n_steps)
    config = problem["config"]._replace(anisotropy_epsilon=0.0)
    initial_eta = problem["initial_eta"]
    temperature_at_step = problem["temperature_at_step"]
    thermal_parameters = problem["thermal_parameters"]
    components = make_diagnostic_rhs_components(config, initial_eta.dtype)

    def simulate(m_g, kappa_g, L0_eff):
        temperature0 = jnp.reshape(
            temperature_at_step(0, thermal_parameters), (-1,)
        )

        def physical_step(carry, step_id):
            eta, temperature_prev, active = carry

            def advance(values):
                eta_value, temperature_value, _ = values
                local_rhs, gradient_rhs, mobility, _ = components(
                    eta_value, temperature_value, m_g, kappa_g, L0_eff
                )
                local_increment = config.dt * local_rhs
                gradient_increment = config.dt * gradient_rhs
                total_increment = local_increment + gradient_increment
                candidate = eta_value + total_increment
                finite = jnp.all(jnp.isfinite(candidate))
                fail_mask = ~jnp.isfinite(candidate)
                fail_flat = jnp.argmax(fail_mask.reshape(-1))
                max_increment_flat = jnp.argmax(
                    jnp.where(
                        jnp.isfinite(total_increment),
                        jnp.abs(total_increment),
                        -jnp.inf,
                    ).reshape(-1)
                )
                metrics = jnp.asarray(
                    [
                        _finite_abs_max(eta_value),
                        _finite_abs_max(candidate),
                        _finite_abs_max(local_increment),
                        _finite_abs_max(gradient_increment),
                        _finite_abs_max(total_increment),
                        _finite_max(jnp.sum(eta_value**2, axis=1)),
                        _finite_max(jnp.sum(candidate**2, axis=1)),
                        jnp.sum(fail_mask),
                        fail_flat,
                        max_increment_flat,
                        _finite_max(mobility),
                        0.0,
                        ~finite,
                        _finite_min(temperature_value),
                        _finite_max(temperature_value),
                    ],
                    dtype=jnp.float32,
                )
                accepted = jnp.where(finite, candidate, eta_value)
                return (accepted, temperature_value, finite), metrics

            def inactive(values):
                eta_value, temperature_value, _ = values
                metrics = jnp.asarray(
                    [
                        _finite_abs_max(eta_value),
                        _finite_abs_max(eta_value),
                        0.0,
                        0.0,
                        0.0,
                        _finite_max(jnp.sum(eta_value**2, axis=1)),
                        _finite_max(jnp.sum(eta_value**2, axis=1)),
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        _finite_min(temperature_value),
                        _finite_max(temperature_value),
                    ],
                    dtype=jnp.float32,
                )
                return values, metrics

            (eta_next, _, active_next), output = jax.lax.cond(
                active, advance, inactive, (eta, temperature_prev, active)
            )
            temperature_next = jnp.reshape(
                temperature_at_step(step_id + 1, thermal_parameters), (-1,)
            )
            return (eta_next, temperature_next, active_next), output

        (_, _, active_final), trace = jax.lax.scan(
            physical_step,
            (initial_eta, temperature0, jnp.asarray(True)),
            jnp.arange(n_steps, dtype=jnp.int32),
        )
        return trace, active_final

    return simulate


TRACE_NAMES = (
    "max_abs_eta_before",
    "max_abs_eta_candidate",
    "max_abs_local_increment",
    "max_abs_gradient_increment",
    "max_abs_total_increment",
    "max_q_before",
    "max_q_candidate",
    "nonfinite_candidate_count",
    "first_nonfinite_flat_index",
    "max_increment_flat_index",
    "max_mobility",
    "first_failed_substep_zero_based",
    "failed",
    "temperature_min_K",
    "temperature_max_K",
)


def _decode_flat_index(flat_index, config):
    flat_index = int(flat_index)
    orientation = flat_index % config.num_orientations
    cell_index = flat_index // config.num_orientations
    z, y, x = np.unravel_index(cell_index, config.grid_shape)
    return {
        "flat_index": flat_index,
        "cell_index": int(cell_index),
        "zyx": [int(z), int(y), int(x)],
        "orientation": int(orientation),
    }


def _trace_row(trace, index, config):
    row = {name: float(trace[index, column]) for column, name in enumerate(TRACE_NAMES)}
    row["physical_step_zero_based"] = int(index)
    row["completed_physical_steps"] = int(index + 1)
    row["first_nonfinite_location"] = _decode_flat_index(
        row["first_nonfinite_flat_index"], config
    )
    row["max_increment_location"] = _decode_flat_index(
        row["max_increment_flat_index"], config
    )
    return row


def _summarize_trace(trace, config):
    failed = np.flatnonzero(trace[:, TRACE_NAMES.index("failed")] > 0.5)
    first_failure = int(failed[0]) if failed.size else None
    last_active = first_failure if first_failure is not None else len(trace) - 1
    selected = set(range(0, min(len(trace), 10)))
    selected.update(range(249, len(trace), 250))
    if first_failure is not None:
        selected.update(range(max(0, first_failure - 5), first_failure + 1))
    selected.add(last_active)
    rows = [_trace_row(trace, index, config) for index in sorted(selected)]
    result = {
        "finite_full_horizon": first_failure is None,
        "first_nonfinite_physical_step_zero_based": first_failure,
        "completed_steps_before_failure": first_failure,
        "last_active_row": _trace_row(trace, last_active, config),
        "selected_trace_rows": rows,
    }
    if first_failure is not None and first_failure > 0:
        result["last_finite_row"] = _trace_row(trace, first_failure - 1, config)
        result["failure_row"] = _trace_row(trace, first_failure, config)
    return result


def _host_parameters(q, config, lg_ref):
    values = parameters_from_q(
        q,
        parameterization="lg_sigma",
        config=config,
        lg_ref=lg_ref,
    )
    return {key: float(np.asarray(value)) for key, value in values.items()}


def _forward_probe(
    problem,
    *,
    name,
    lg_over_dx,
    sigma_scale,
    lg_ref,
    n_steps,
    simulator=None,
):
    config = problem["config"]._replace(anisotropy_epsilon=0.0)
    q = jnp.log(jnp.asarray([lg_over_dx, sigma_scale], dtype=jnp.float32))
    parameters = _host_parameters(q, config, lg_ref)
    if simulator is None:
        simulator = jax.jit(
            make_instrumented_simulator(problem, n_steps=n_steps)
        )
    started = time.time()
    trace, active = simulator(
        jnp.asarray(parameters["m_g"], dtype=jnp.float32),
        jnp.asarray(parameters["kappa_g"], dtype=jnp.float32),
        jnp.asarray(parameters["L0_eff"], dtype=jnp.float32),
    )
    trace.block_until_ready()
    host_trace = np.asarray(trace, dtype=np.float64)
    summary = _summarize_trace(host_trace, config)
    summary.update(
        {
            "name": name,
            "lg_over_dx": float(lg_over_dx),
            "sigma_scale": float(sigma_scale),
            "time_integrator": "single_explicit_euler_update_per_time_step",
            "q": np.asarray(q, dtype=np.float64).tolist(),
            "parameters": parameters,
            "active_final": bool(np.asarray(active)),
            "elapsed_seconds": time.time() - started,
        }
    )
    return summary, host_trace


def _gradient_probe(
    problem,
    *,
    name,
    lg_over_dx,
    sigma_scale,
    lg_ref,
    reference_vgg_loss,
    n_steps,
    chunk,
):
    q = jnp.log(jnp.asarray([lg_over_dx, sigma_scale], dtype=jnp.float32))
    functions = make_objective(
        problem,
        vgg_bridge,
        parameterization="lg_sigma",
        lg_ref=lg_ref,
        reference_vgg_loss=reference_vgg_loss,
        n_steps=n_steps,
        chunk=chunk,
    )

    def terminal_mean_square(values):
        eta, _ = functions["state_from_q"](values)
        return jnp.mean(eta**2)

    started = time.time()
    state_value, state_gradient = jax.jit(
        jax.value_and_grad(terminal_mean_square)
    )(q)
    (total_loss, aux), objective_gradient = jax.jit(
        jax.value_and_grad(functions["objective_with_aux"], has_aux=True)
    )(q)
    jax.block_until_ready(
        (state_value, state_gradient, total_loss, aux, objective_gradient)
    )
    result = {
        "name": name,
        "lg_over_dx": float(lg_over_dx),
        "sigma_scale": float(sigma_scale),
        "time_integrator": "single_explicit_euler_update_per_time_step",
        "terminal_mean_square": float(np.asarray(state_value)),
        "terminal_mean_square_gradient": np.asarray(
            state_gradient, dtype=np.float64
        ).tolist(),
        "total_loss": float(np.asarray(total_loss)),
        "normalized_vgg_loss": float(np.asarray(aux["normalized_vgg_loss"])),
        "oob_loss": float(np.asarray(aux["oob_loss"])),
        "objective_gradient": np.asarray(
            objective_gradient, dtype=np.float64
        ).tolist(),
        "state_value_and_gradient_finite": bool(
            np.all(np.isfinite(np.asarray((state_value, *state_gradient))))
        ),
        "objective_value_and_gradient_finite": bool(
            np.isfinite(float(np.asarray(total_loss)))
            and np.all(np.isfinite(np.asarray(objective_gradient)))
        ),
        "elapsed_seconds": time.time() - started,
    }
    return result


def _rhs_equivalence_check(problem):
    config = problem["config"]._replace(anisotropy_epsilon=0.0)
    eta = problem["initial_eta"]
    temperature = jnp.reshape(
        problem["temperature_at_step"](0, problem["thermal_parameters"]), (-1,)
    )
    production = make_dynamic_l0_isotropic_rhs(config, eta.dtype)
    diagnostic = make_diagnostic_rhs_components(config, eta.dtype)
    expected = production(
        eta, temperature, M_G_REF, KAPPA_G_REF, config.material.L0
    )
    local_rhs, gradient_rhs, _, _ = diagnostic(
        eta, temperature, M_G_REF, KAPPA_G_REF, config.material.L0
    )
    difference = float(jnp.max(jnp.abs(expected - local_rhs - gradient_rhs)))
    scale = float(jnp.max(jnp.abs(expected)))
    return {
        "max_abs_difference": difference,
        "max_abs_production_rhs": scale,
        "relative_max_difference": difference / max(scale, 1e-30),
        "pass": difference <= max(1e-6, 2e-6 * scale),
    }


def run(namespace):
    out_dir, directories = _prepare_output(namespace.out_dir)
    preflight = json.loads(Path(namespace.preflight_report).read_text())
    calibration = json.loads(Path(namespace.calibration_report).read_text())
    if not preflight.get("complete"):
        raise RuntimeError("preflight report is not complete")
    if calibration.get("aborted_reason") != "nonfinite_loss_or_gradient":
        raise ValueError("calibration report does not contain the expected failure")
    if int(namespace.n_steps) != int(preflight["n_steps"]):
        raise ValueError("probe n_steps must match preflight")
    if int(namespace.chunk) != int(preflight["chunk"]):
        raise ValueError("probe chunk must match preflight")

    dt = time_step_for_n_steps(namespace.n_steps)
    problem = ambbench_case0.build_case0_problem(
        n_steps=namespace.n_steps,
        chunk=namespace.chunk,
        dt=dt,
        total_time=PURE_AC_TOTAL_TIME,
    )
    config = problem["config"]._replace(anisotropy_epsilon=0.0)
    lg_ref = float(preflight["width_measurement"]["coordinate_lg"])
    reference_vgg_loss = float(preflight["reference_vgg_loss"])
    rhs_check = _rhs_equivalence_check(problem)
    if not rhs_check["pass"]:
        raise RuntimeError("diagnostic RHS does not match production RHS")

    forward_rows = []
    traces = {}
    forward_simulator = jax.jit(
        make_instrumented_simulator(problem, n_steps=namespace.n_steps)
    )
    for name, lg_over_dx, sigma_scale in DEFAULT_SCAN_POINTS:
        row, trace = _forward_probe(
            problem,
            name=name,
            lg_over_dx=lg_over_dx,
            sigma_scale=sigma_scale,
            lg_ref=lg_ref,
            n_steps=namespace.n_steps,
            simulator=forward_simulator,
        )
        forward_rows.append(row)
        traces[name] = trace
        print(json.dumps({"stage": "forward", **row}), flush=True)

    failed_row = calibration["final"]["row"]
    failed_lg = float(failed_row["lg_over_dx"])
    failed_sigma = float(failed_row["sigma_scale"])
    np.savez_compressed(
        directories["numpy"] / "stability_traces.npz",
        trace_names=np.asarray(TRACE_NAMES),
        **traces,
    )

    vgg_bridge.configure(
        device=namespace.vgg_device,
        style_layers=("conv2_1", "conv3_1"),
        content_layers=("conv5_2",),
        style_weight=1.0,
        content_weight=0.05,
        use_feature_mask=True,
    )
    gradient_specs = (
        ("corner_l4_s1p5", 4.0, 1.5),
        ("iter70_vgg_best", 3.9447171688079834, 1.479472279548645),
        ("iter71_failed", failed_lg, failed_sigma),
    )
    gradient_rows = []
    for name, lg_over_dx, sigma_scale in gradient_specs:
        row = _gradient_probe(
            problem,
            name=name,
            lg_over_dx=lg_over_dx,
            sigma_scale=sigma_scale,
            lg_ref=lg_ref,
            reference_vgg_loss=reference_vgg_loss,
            n_steps=namespace.n_steps,
            chunk=namespace.chunk,
        )
        gradient_rows.append(row)
        print(json.dumps({"stage": "gradient", **row}), flush=True)
        jax.clear_caches()

    report = {
        "complete": True,
        "probe": "pure_ac_lg_sigma_explicit_stability",
        "model": "pure_isotropic_allen_cahn_with_algebraic_zeta_T",
        "n_steps": namespace.n_steps,
        "chunk": namespace.chunk,
        "total_time": PURE_AC_TOTAL_TIME,
        "grid_shape_zyx": list(config.grid_shape),
        "dt": config.dt,
        "time_integrator": "single_explicit_euler_update_per_time_step",
        "reference_vgg_loss": reference_vgg_loss,
        "reference_lg_over_dx": lg_ref / config.spacing[0],
        "failed_calibration_iteration": failed_row["iteration"],
        "failed_calibration_q": failed_row["q"],
        "failed_calibration_parameters": {
            key: failed_row[key]
            for key in (
                "lg_over_dx",
                "sigma_scale",
                "m_g",
                "kappa_g",
                "L0_eff",
                "m_g_scale",
                "kappa_g_scale",
            )
        },
        "rhs_equivalence": rhs_check,
        "forward_rows": forward_rows,
        "gradient_rows": gradient_rows,
        "outputs": {
            "traces_npz": str(directories["numpy"] / "stability_traces.npz")
        },
        "jax_backend": jax.default_backend(),
        "jax_devices": [str(device) for device in jax.devices()],
        "out_dir": str(out_dir),
    }
    report_path = directories["reports"] / "stability_probe.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"report": str(report_path), **report}, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--preflight-report", required=True)
    parser.add_argument("--calibration-report", required=True)
    parser.add_argument("--n-steps", type=int, default=10000)
    parser.add_argument("--chunk", type=int, default=100)
    parser.add_argument(
        "--vgg-device", choices=("cpu", "cuda", "mps", "auto"), default="cuda"
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
