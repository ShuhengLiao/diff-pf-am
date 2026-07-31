"""Isolated speed and GPU-memory probe for the reduced VGG design chain.

The public CLI is an orchestrator.  Each benchmark runs in a fresh subprocess
so that compiled JAX executables, PyTorch's caching allocator, and target VGG
features from one measurement cannot contaminate the next one.
"""

import argparse
import csv
import gc
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from functools import partial
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as onp

from src.allen_cahn import make_get_T, make_rhs
from src.checkpoint import remat_scan
from src.pf.shsh_design import config as problem_config
from src.pf.shsh_design.problem import (
    _regular_cell_centroids,
    build_forward_problem,
    initialize_mlp,
    mlp_power,
)
from src.pf.vgg_design import boundaries, config, experiment, vgg_bridge


VARIANTS = {
    "baseline": {
        "thermal": "dense",
        "local_gradient": "autodiff",
        "laplacian": "stack",
        "chunk": 50,
    },
    "analytic_rhs": {
        "thermal": "dense",
        "local_gradient": "analytic",
        "laplacian": "stack",
        "chunk": 50,
    },
    "direct_laplacian": {
        "thermal": "dense",
        "local_gradient": "autodiff",
        "laplacian": "direct",
        "chunk": 50,
    },
    "analytic_direct": {
        "thermal": "dense",
        "local_gradient": "analytic",
        "laplacian": "direct",
        "chunk": 50,
    },
    "separable_thermal": {
        "thermal": "separable",
        "local_gradient": "autodiff",
        "laplacian": "stack",
        "chunk": 50,
    },
    "separable_analytic_direct": {
        "thermal": "separable",
        "local_gradient": "analytic",
        "laplacian": "direct",
        "chunk": 50,
    },
    "chunk25": {
        "thermal": "dense",
        "local_gradient": "autodiff",
        "laplacian": "stack",
        "chunk": 25,
    },
    "chunk70": {
        "thermal": "dense",
        "local_gradient": "autodiff",
        "laplacian": "stack",
        "chunk": 70,
    },
    "chunk100": {
        "thermal": "dense",
        "local_gradient": "autodiff",
        "laplacian": "stack",
        "chunk": 100,
    },
}
SCAN_STRATEGIES = (
    "nested_default",
    "nested_cse_false",
    "nested_unroll2",
    "nested_unroll3",
    "nested_unroll4",
    "nested_unroll5",
    "nested_unroll6",
    "nested_unroll7",
    "nested_unroll10",
    "chunk_only",
    "step_only",
)


def _json_value(value):
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, (onp.integer,)):
        return int(value)
    if isinstance(value, (onp.floating,)):
        return float(value)
    if isinstance(value, (onp.bool_,)):
        return bool(value)
    return value


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(_json_value(value), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _load_probe_roi(output_dir):
    assets = json.loads(
        (Path(output_dir) / "reports" / "assets.json").read_text(
            encoding="utf-8"
        )
    )
    roi = tuple(int(value) for value in assets["roi"])
    if len(roi) != 4:
        raise ValueError(f"invalid ROI in assets report: {roi}")
    return roi


def _compiled_memory_stats(compiled):
    stats = compiled.memory_analysis()
    if stats is None:
        return None
    names = (
        "generated_code_size_in_bytes",
        "argument_size_in_bytes",
        "output_size_in_bytes",
        "alias_size_in_bytes",
        "temp_size_in_bytes",
        "host_generated_code_size_in_bytes",
        "host_argument_size_in_bytes",
        "host_output_size_in_bytes",
        "host_alias_size_in_bytes",
        "host_temp_size_in_bytes",
    )
    return {name: int(getattr(stats, name)) for name in names}


def _block(value):
    jax.block_until_ready(value)
    return value


def _time_compiled(compiled, arguments, repeats, after_warmup=None):
    started = time.perf_counter()
    output = _block(compiled(*arguments))
    warmup_seconds = time.perf_counter() - started
    if after_warmup is not None:
        after_warmup()
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        output = _block(compiled(*arguments))
        samples.append(time.perf_counter() - started)
    return output, {
        "warmup_seconds": warmup_seconds,
        "samples_seconds": samples,
        "median_seconds": statistics.median(samples),
        "minimum_seconds": min(samples),
        "maximum_seconds": max(samples),
    }


def _compile_and_time(function, arguments, repeats, after_warmup=None):
    lowered = jax.jit(function).lower(*arguments)
    started = time.perf_counter()
    compiled = lowered.compile()
    compile_seconds = time.perf_counter() - started
    output, timing = _time_compiled(
        compiled,
        arguments,
        repeats,
        after_warmup=after_warmup,
    )
    report = {
        "compile_seconds": compile_seconds,
        "memory_analysis": _compiled_memory_stats(compiled),
        "timing": timing,
    }
    return output, report, compiled, lowered


def _sample_gpu(gpu_index, stop_event, samples):
    command = [
        "nvidia-smi",
        f"--id={gpu_index}",
        "--query-gpu=memory.used,utilization.gpu,power.draw,clocks.sm",
        "--format=csv,noheader,nounits",
    ]
    while not stop_event.is_set():
        try:
            output = subprocess.check_output(
                command,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            values = [float(value.strip()) for value in output.split(",")]
            if len(values) == 4:
                samples.append(
                    {
                        "time": time.time(),
                        "memory_used_mib": values[0],
                        "utilization_percent": values[1],
                        "power_watts": values[2],
                        "sm_clock_mhz": values[3],
                    }
                )
        except (FileNotFoundError, subprocess.CalledProcessError, ValueError):
            return
        stop_event.wait(0.1)


def _start_gpu_sampler(gpu_index):
    samples = []
    stop_event = threading.Event()
    thread = threading.Thread(
        target=_sample_gpu,
        args=(gpu_index, stop_event, samples),
        daemon=True,
    )
    thread.start()
    return stop_event, thread, samples


def _gpu_total_memory_mib(gpu_index):
    command = [
        "nvidia-smi",
        f"--id={gpu_index}",
        "--query-gpu=memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        return float(
            subprocess.check_output(
                command,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
    except (FileNotFoundError, subprocess.CalledProcessError, ValueError):
        return None


def _stop_gpu_sampler(stop_event, thread, samples):
    stop_event.set()
    thread.join(timeout=2.0)
    if not samples:
        return None
    return {
        "sample_count": len(samples),
        "minimum_memory_used_mib": min(
            row["memory_used_mib"] for row in samples
        ),
        "peak_memory_used_mib": max(
            row["memory_used_mib"] for row in samples
        ),
        "peak_utilization_percent": max(
            row["utilization_percent"] for row in samples
        ),
        "peak_power_watts": max(row["power_watts"] for row in samples),
        "minimum_sm_clock_mhz": min(
            row["sm_clock_mhz"] for row in samples
        ),
        "peak_sm_clock_mhz": max(row["sm_clock_mhz"] for row in samples),
    }


def _host_tree_vector(tree):
    leaves = [
        onp.asarray(jax.device_get(value), dtype=onp.float64).reshape(-1)
        for value in jax.tree_util.tree_leaves(tree)
    ]
    return onp.concatenate(leaves) if leaves else onp.empty(0, onp.float64)


def _make_dense_temperature():
    centroids = _regular_cell_centroids()
    thermal = make_get_T(
        centroids,
        problem_config.POWER_MAX,
        problem_config.VELOCITY,
        alpha=problem_config.ALPHA,
        rho=problem_config.RHO,
        cp=problem_config.CP,
        total_time=problem_config.TOTAL_TIME,
        t_off=problem_config.T_OFF,
        dt=problem_config.DT,
        integral_steps=problem_config.INTEGRAL_STEPS,
        z_surface=problem_config.DOMAIN_HEIGHT,
        y_track=0.5 * problem_config.DOMAIN_WIDTH,
        x_start=problem_config.X_START,
        T0=problem_config.T_AMBIENT,
        axes=problem_config.GOLDAK_AXES,
    )

    def get_temperature(step, power_schedule):
        return thermal(
            step * problem_config.DT,
            problem_config.POWER_FRACTION,
            0.0,
            0.0,
            power_schedule,
        )

    return get_temperature


def make_separable_temperature():
    """Factor the fixed-axis Goldak kernel into ``(z,y) @ x`` terms."""
    x = (
        (jnp.arange(problem_config.NX, dtype=jnp.float32) + 0.5)
        * problem_config.DOMAIN_LENGTH
        / problem_config.NX
    )
    y = (
        (jnp.arange(problem_config.NY, dtype=jnp.float32) + 0.5)
        * problem_config.DOMAIN_WIDTH
        / problem_config.NY
    )
    z = (
        (jnp.arange(problem_config.NZ, dtype=jnp.float32) + 0.5)
        * problem_config.DOMAIN_HEIGHT
        / problem_config.NZ
    )
    relative_times = jnp.linspace(
        -problem_config.TOTAL_TIME,
        0.0,
        problem_config.INTEGRAL_STEPS,
        endpoint=False,
        dtype=jnp.float32,
    )
    lag = -relative_times
    axis_x, axis_y, axis_z = problem_config.GOLDAK_AXES
    psi_x = 12.0 * problem_config.ALPHA * lag + axis_x**2
    psi_y = 12.0 * problem_config.ALPHA * lag + axis_y**2
    psi_z = 12.0 * problem_config.ALPHA * lag + axis_z**2
    denominator = jnp.sqrt(psi_x * psi_y * psi_z)
    y_kernel = jnp.exp(
        -3.0
        * (0.5 * problem_config.DOMAIN_WIDTH - y[:, None]) ** 2
        / psi_y[None, :]
    )
    z_kernel = jnp.exp(
        -3.0
        * (problem_config.DOMAIN_HEIGHT - z[:, None]) ** 2
        / psi_z[None, :]
    )
    zy_kernel = (
        z_kernel[:, None, :]
        * y_kernel[None, :, :]
        / denominator[None, None, :]
    ).reshape(
        problem_config.NZ * problem_config.NY,
        problem_config.INTEGRAL_STEPS,
    )
    coefficient = 2.0 / (
        problem_config.RHO
        * problem_config.CP
        * (jnp.pi / 3.0) ** 1.5
    )
    integration_dt = (
        problem_config.TOTAL_TIME / problem_config.INTEGRAL_STEPS
    )

    def get_temperature(step, power_schedule):
        time_value = step * problem_config.DT
        emission_times = time_value + relative_times
        laser_x = (
            problem_config.X_START
            + (emission_times + problem_config.DT / 2.0)
            * problem_config.VELOCITY
        )
        laser_on = (
            ((emission_times + problem_config.DT / 2.0) > 0.0)
            & (
                (emission_times + problem_config.DT / 2.0)
                <= problem_config.T_OFF
            )
        ).astype(jnp.float32)
        power = jnp.interp(
            emission_times / problem_config.DT,
            jnp.arange(power_schedule.shape[0], dtype=jnp.float32),
            power_schedule,
        )
        x_kernel = jnp.exp(
            -3.0
            * (laser_x[None, :] - x[:, None]) ** 2
            / psi_x[None, :]
        )
        weighted_x = (
            x_kernel
            * (
                problem_config.POWER_FRACTION
                * power
                * laser_on
            )[None, :]
        )
        integral = jnp.matmul(
            zy_kernel,
            weighted_x.T,
            precision=jax.lax.Precision.HIGHEST,
        )
        temperature = (
            problem_config.T_AMBIENT
            + coefficient * integration_dt * integral
        ).reshape(-1)
        return jnp.minimum(temperature, 2000.0)[:, None]

    return get_temperature


def make_profile_rhs(local_gradient, laplacian):
    """Build probe alternatives for the two algebraic RHS hotspots."""
    shape = (
        problem_config.NZ,
        problem_config.NY,
        problem_config.NX,
        problem_config.NUM_ORIENTATIONS,
    )
    h_x = problem_config.DOMAIN_LENGTH / problem_config.NX
    h_y = problem_config.DOMAIN_WIDTH / problem_config.NY
    h_z = problem_config.DOMAIN_HEIGHT / problem_config.NZ

    if local_gradient not in ("autodiff", "analytic"):
        raise ValueError(f"unknown local gradient {local_gradient}")
    if laplacian not in ("stack", "direct"):
        raise ValueError(f"unknown Laplacian {laplacian}")

    def rhs(eta, temperature, m_g, kappa_g):
        zeta = 0.5 * (
            1.0
            - jnp.tanh(
                1.0e2 * (temperature / problem_config.T_MELT - 1.0)
            )
        )
        if local_gradient == "autodiff":

            def local_energy(values):
                squared_sum = jnp.sum(values**2, axis=1)
                first = jnp.sum(values**4 / 4.0 - values**2 / 2.0)
                second = (
                    jnp.sum(squared_sum**2) - jnp.sum(values**4)
                )
                third = jnp.sum(
                    (1.0 - zeta.reshape(-1)) ** 2
                    * squared_sum.reshape(-1)
                )
                return m_g * (first + second + third)

            local = jax.grad(local_energy)(eta)
        else:
            squared_sum = jnp.sum(eta**2, axis=1, keepdims=True)
            liquid_weight = (1.0 - zeta) ** 2
            local = m_g * (
                eta**3
                - eta
                + 4.0 * eta * squared_sum
                - 4.0 * eta**3
                + 2.0 * liquid_weight * eta
            )

        values = eta.reshape(shape)
        negative_x = jnp.concatenate(
            (values[:, :, :1, :], values[:, :, :-1, :]),
            axis=2,
        )
        positive_x = jnp.concatenate(
            (values[:, :, 1:, :], values[:, :, -1:, :]),
            axis=2,
        )
        negative_y = jnp.concatenate(
            (values[:, :1, :, :], values[:, :-1, :, :]),
            axis=1,
        )
        positive_y = jnp.concatenate(
            (values[:, 1:, :, :], values[:, -1:, :, :]),
            axis=1,
        )
        negative_z = jnp.concatenate(
            (values[:1, :, :, :], values[:-1, :, :, :]),
            axis=0,
        )
        positive_z = jnp.concatenate(
            (values[1:, :, :, :], values[-1:, :, :, :]),
            axis=0,
        )
        x_term = (positive_x - 2.0 * values + negative_x) / h_x**2
        y_term = (positive_y - 2.0 * values + negative_y) / h_y**2
        z_term = (positive_z - 2.0 * values + negative_z) / h_z**2
        if laplacian == "stack":
            gradient = -jnp.stack(
                (x_term, y_term, z_term),
                axis=-1,
            ) * kappa_g
            gradient = jnp.sum(
                gradient.reshape(
                    -1,
                    problem_config.NUM_ORIENTATIONS,
                    3,
                ),
                axis=-1,
            )
        else:
            gradient = (
                -kappa_g * (x_term + y_term + z_term)
            ).reshape(-1, problem_config.NUM_ORIENTATIONS)

        mobility = problem_config.L0 * jnp.exp(
            -problem_config.QG
            / (temperature * problem_config.GAS_CONSTANT)
        )
        return -mobility * (local + gradient)

    return rhs


def _make_simulator(variant, initial_eta):
    settings = VARIANTS[variant]
    temperature = (
        _make_dense_temperature()
        if settings["thermal"] == "dense"
        else make_separable_temperature()
    )
    if (
        settings["local_gradient"] == "autodiff"
        and settings["laplacian"] == "stack"
    ):
        rhs = make_rhs(
            (
                problem_config.NZ,
                problem_config.NY,
                problem_config.NX,
                problem_config.NUM_ORIENTATIONS,
            ),
            (
                problem_config.DOMAIN_LENGTH / problem_config.NX,
                problem_config.DOMAIN_WIDTH / problem_config.NY,
                problem_config.DOMAIN_HEIGHT / problem_config.NZ,
            ),
            L0=problem_config.L0,
            Qg=problem_config.QG,
            gas_const=problem_config.GAS_CONSTANT,
            T_melt=problem_config.T_MELT,
        )
    else:
        rhs = make_profile_rhs(
            settings["local_gradient"],
            settings["laplacian"],
        )

    def simulate(power_schedule):
        def step(eta, step_index):
            rate = rhs(
                eta,
                temperature(step_index, power_schedule),
                problem_config.M_G,
                problem_config.KAPPA_G,
            )
            return eta + problem_config.DT * rate

        return remat_scan(
            step,
            initial_eta,
            problem_config.NUM_STEPS,
            settings["chunk"],
        )

    return simulate


def _make_scan_strategy_simulator(
    strategy,
    initial_eta,
    rhs_mode="production",
):
    """Change only rematerialization/unrolling around the baseline PF step."""
    temperature = _make_dense_temperature()
    if rhs_mode == "production":
        rhs = make_rhs(
            (
                problem_config.NZ,
                problem_config.NY,
                problem_config.NX,
                problem_config.NUM_ORIENTATIONS,
            ),
            (
                problem_config.DOMAIN_LENGTH / problem_config.NX,
                problem_config.DOMAIN_WIDTH / problem_config.NY,
                problem_config.DOMAIN_HEIGHT / problem_config.NZ,
            ),
            L0=problem_config.L0,
            Qg=problem_config.QG,
            gas_const=problem_config.GAS_CONSTANT,
            T_melt=problem_config.T_MELT,
        )
    elif rhs_mode == "stack_reference":
        rhs = make_profile_rhs("autodiff", "stack")
    elif rhs_mode == "direct_factor":
        rhs = make_profile_rhs("autodiff", "direct")
    else:
        raise ValueError(f"unknown RHS mode {rhs_mode}")

    def simulate(power_schedule):
        def raw_step(eta, step_index):
            rate = rhs(
                eta,
                temperature(step_index, power_schedule),
                problem_config.M_G,
                problem_config.KAPPA_G,
            )
            return eta + problem_config.DT * rate

        if strategy.startswith("nested_"):
            unroll = (
                int(strategy.removeprefix("nested_unroll"))
                if strategy.startswith("nested_unroll")
                else 1
            )
            prevent_cse = strategy != "nested_cse_false"

            @partial(jax.checkpoint, prevent_cse=prevent_cse)
            def one(eta, step_index):
                return raw_step(eta, step_index), None

            @partial(jax.checkpoint, prevent_cse=prevent_cse)
            def chunk_function(eta, first_step):
                eta, _ = jax.lax.scan(
                    one,
                    eta,
                    first_step
                    + jnp.arange(problem_config.CHECKPOINT_CHUNK),
                    unroll=unroll,
                )
                return eta, None

            eta, _ = jax.lax.scan(
                chunk_function,
                initial_eta,
                jnp.arange(
                    0,
                    problem_config.NUM_STEPS,
                    problem_config.CHECKPOINT_CHUNK,
                ),
            )
            return eta

        if strategy == "chunk_only":

            def one(eta, step_index):
                return raw_step(eta, step_index), None

            @jax.checkpoint
            def chunk_function(eta, first_step):
                eta, _ = jax.lax.scan(
                    one,
                    eta,
                    first_step
                    + jnp.arange(problem_config.CHECKPOINT_CHUNK),
                )
                return eta, None

            eta, _ = jax.lax.scan(
                chunk_function,
                initial_eta,
                jnp.arange(
                    0,
                    problem_config.NUM_STEPS,
                    problem_config.CHECKPOINT_CHUNK,
                ),
            )
            return eta

        if strategy == "step_only":

            @jax.checkpoint
            def one(eta, step_index):
                return raw_step(eta, step_index), None

            eta, _ = jax.lax.scan(
                one,
                initial_eta,
                jnp.arange(problem_config.NUM_STEPS),
            )
            return eta

        raise ValueError(f"unknown scan strategy {strategy}")

    return simulate


def _surrogate_loss(simulate, parameters, time_grid, roi):
    power = mlp_power(parameters, time_grid)
    eta = simulate(power)
    soft = boundaries.soft_xz_boundaries(eta, roi, 10.0)
    return jnp.mean(soft**2)


def _run_asset_worker(output_dir, physical_gpu):
    stop_event, thread, samples = _start_gpu_sampler(physical_gpu)
    started = time.perf_counter()
    try:
        target = experiment.prepare_target()
        target_path = output_dir / "numpy" / "target_boundaries.npy"
        onp.save(
            target_path,
            onp.asarray(target.hard_boundaries, dtype=onp.float32),
        )
        report = {
            "worker": "assets",
            "seconds": time.perf_counter() - started,
            "roi": list(target.roi),
            "target_shape": list(target.hard_boundaries.shape),
            "target_path": str(target_path),
        }
    finally:
        gpu = _stop_gpu_sampler(stop_event, thread, samples)
    report["gpu_sampling"] = gpu
    _write_json(output_dir / "reports" / "assets.json", report)
    print(json.dumps(report, sort_keys=True), flush=True)


def _run_jax_worker(output_dir, physical_gpu, repeats, variant):
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant}")
    stop_event, thread, samples = _start_gpu_sampler(physical_gpu)
    report = {
        "worker": "jax_variant",
        "variant": variant,
        "settings": VARIANTS[variant],
        "jax_backend": jax.default_backend(),
        "jax_devices": [str(device) for device in jax.devices()],
    }
    try:
        problem = build_forward_problem(1)
        parameters = initialize_mlp(jax.random.PRNGKey(0))
        simulate = _make_simulator(variant, problem.initial_eta)
        roi = _load_probe_roi(output_dir)

        def forward(values):
            return simulate(mlp_power(values, problem.time_grid))

        forward_output, forward_report, compiled, lowered = (
            _compile_and_time(
                forward,
                (parameters,),
                repeats,
            )
        )
        eta_host = onp.asarray(forward_output, dtype=onp.float32)
        onp.save(
            output_dir / "numpy" / f"{variant}_eta.npy",
            eta_host,
        )
        report["forward"] = forward_report
        report["eta_all_finite"] = bool(onp.isfinite(eta_host).all())
        report["eta_minimum"] = float(eta_host.min())
        report["eta_maximum"] = float(eta_host.max())
        report["eta_l2_norm"] = float(
            onp.linalg.norm(eta_host.astype(onp.float64))
        )
        del forward_output, compiled, lowered
        jax.clear_caches()

        def value_and_gradient(values):
            return jax.value_and_grad(
                lambda current: _surrogate_loss(
                    simulate,
                    current,
                    problem.time_grid,
                    roi,
                )
            )(values)

        output, gradient_report, compiled, lowered = _compile_and_time(
            value_and_gradient,
            (parameters,),
            repeats,
        )
        loss, gradient = output
        gradient_host = _host_tree_vector(gradient)
        onp.savez_compressed(
            output_dir / "numpy" / f"{variant}_gradient.npz",
            gradient=gradient_host,
        )
        report["value_and_gradient"] = gradient_report
        report["surrogate_loss"] = float(onp.asarray(loss))
        report["gradient_all_finite"] = bool(
            onp.isfinite(gradient_host).all()
        )
        report["gradient_nonzero_count"] = int(
            onp.count_nonzero(gradient_host)
        )
        report["gradient_l2_norm"] = float(
            onp.linalg.norm(gradient_host)
        )
        del output, gradient, compiled, lowered
        jax.clear_caches()
    finally:
        gpu = _stop_gpu_sampler(stop_event, thread, samples)
    report["gpu_sampling"] = gpu
    report_path = output_dir / "reports" / f"jax_{variant}.json"
    _write_json(report_path, report)
    print(json.dumps(report, sort_keys=True), flush=True)


def _run_scan_worker(
    output_dir,
    physical_gpu,
    repeats,
    strategy,
    rhs_mode="production",
):
    if strategy not in SCAN_STRATEGIES:
        raise ValueError(f"unknown scan strategy {strategy}")
    stop_event, thread, samples = _start_gpu_sampler(physical_gpu)
    total_memory_mib = _gpu_total_memory_mib(physical_gpu)
    # XLA temp estimates exclude CUDA contexts, code, arguments, and Torch.
    runtime_temp_limit_mib = (
        0.6 * total_memory_mib
        if total_memory_mib is not None
        else 16000.0
    )
    report = {
        "worker": "scan_strategy",
        "strategy": strategy,
        "rhs_mode": rhs_mode,
        "gpu_total_memory_mib": total_memory_mib,
        "runtime_temp_limit_mib": runtime_temp_limit_mib,
        "jax_backend": jax.default_backend(),
        "jax_devices": [str(device) for device in jax.devices()],
    }
    try:
        problem = build_forward_problem(1)
        parameters = initialize_mlp(jax.random.PRNGKey(0))
        simulate = _make_scan_strategy_simulator(
            strategy,
            problem.initial_eta,
            rhs_mode=rhs_mode,
        )
        roi = _load_probe_roi(output_dir)

        def forward(values):
            return simulate(mlp_power(values, problem.time_grid))

        output, forward_report, compiled, lowered = _compile_and_time(
            forward,
            (parameters,),
            repeats,
        )
        eta_host = onp.asarray(output, dtype=onp.float32)
        onp.save(
            output_dir
            / "numpy"
            / f"scan_{strategy}_{rhs_mode}_eta.npy",
            eta_host,
        )
        report["forward"] = forward_report
        report["eta_all_finite"] = bool(onp.isfinite(eta_host).all())
        del output, compiled, lowered
        jax.clear_caches()

        transformed = jax.value_and_grad(
            lambda values: _surrogate_loss(
                simulate,
                values,
                problem.time_grid,
                roi,
            )
        )
        lowered = jax.jit(transformed).lower(parameters)
        started = time.perf_counter()
        compiled = lowered.compile()
        compile_seconds = time.perf_counter() - started
        memory = _compiled_memory_stats(compiled)
        planned_temp_mib = memory["temp_size_in_bytes"] / 2**20
        value_and_gradient = {
            "compile_seconds": compile_seconds,
            "memory_analysis": memory,
            "planned_temp_mib": planned_temp_mib,
        }
        if planned_temp_mib > report["runtime_temp_limit_mib"]:
            value_and_gradient["status"] = "skipped_planned_memory"
        else:
            output, timing = _time_compiled(
                compiled,
                (parameters,),
                repeats,
            )
            loss, gradient = output
            gradient_host = _host_tree_vector(gradient)
            onp.savez_compressed(
                output_dir
                / "numpy"
                / f"scan_{strategy}_{rhs_mode}_gradient.npz",
                gradient=gradient_host,
            )
            value_and_gradient.update(
                {
                    "status": "ok",
                    "timing": timing,
                    "surrogate_loss": float(onp.asarray(loss)),
                    "gradient_l2_norm": float(
                        onp.linalg.norm(gradient_host)
                    ),
                    "gradient_all_finite": bool(
                        onp.isfinite(gradient_host).all()
                    ),
                    "gradient_nonzero_count": int(
                        onp.count_nonzero(gradient_host)
                    ),
                }
            )
            del output, gradient
        report["value_and_gradient"] = value_and_gradient
        del compiled, lowered
        jax.clear_caches()
    finally:
        gpu = _stop_gpu_sampler(stop_event, thread, samples)
    report["gpu_sampling"] = gpu
    report_path = (
        output_dir
        / "reports"
        / f"scan_{strategy}_{rhs_mode}.json"
    )
    _write_json(report_path, report)
    print(json.dumps(report, sort_keys=True), flush=True)


def _torch_memory_snapshot(torch):
    if not torch.cuda.is_available():
        return None
    return {
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
    }


def _run_vgg_worker(output_dir, physical_gpu, repeats, microbatches):
    target = onp.load(
        output_dir / "numpy" / "target_boundaries.npy"
    ).astype(onp.float32)
    candidate = onp.clip(0.2 + 0.6 * target, 0.0, 1.0)
    stop_event, thread, samples = _start_gpu_sampler(physical_gpu)
    rows = []
    try:
        for microbatch in microbatches:
            vgg_bridge.configure(
                target,
                device="cuda",
                microbatch=microbatch,
            )
            started = time.perf_counter()
            try:
                cold_result = vgg_bridge.loss_and_grad_np(candidate)
                cold_seconds = time.perf_counter() - started
                torch = sys.modules["torch"]
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                resident = _torch_memory_snapshot(torch)
                timing_samples = []
                result = cold_result
                for _ in range(repeats):
                    started = time.perf_counter()
                    result = vgg_bridge.loss_and_grad_np(candidate)
                    torch.cuda.synchronize()
                    timing_samples.append(time.perf_counter() - started)
                peak = _torch_memory_snapshot(torch)
                gradient = onp.asarray(
                    result["gradient"],
                    dtype=onp.float64,
                )
                row = {
                    "microbatch": int(microbatch),
                    "status": "ok",
                    "cold_seconds": cold_seconds,
                    "samples_seconds": timing_samples,
                    "median_seconds": statistics.median(timing_samples),
                    "minimum_seconds": min(timing_samples),
                    "maximum_seconds": max(timing_samples),
                    "total": float(result["total"]),
                    "style": float(result["style"]),
                    "content": float(result["content"]),
                    "gradient_l2_norm": float(onp.linalg.norm(gradient)),
                    "gradient_all_finite": bool(
                        onp.isfinite(gradient).all()
                    ),
                    "resident_after_cache": resident,
                    "steady_state_peak": peak,
                    "metadata": vgg_bridge.metadata(),
                }
            except RuntimeError as error:
                if not vgg_bridge.is_cuda_out_of_memory(error):
                    raise
                row = {
                    "microbatch": int(microbatch),
                    "status": "cuda_oom",
                    "error": str(error),
                }
            rows.append(row)
            print(json.dumps(row, sort_keys=True), flush=True)
            vgg_bridge.clear_runtime_cache()
            gc.collect()
    finally:
        gpu = _stop_gpu_sampler(stop_event, thread, samples)
    report = {
        "worker": "vgg_microbatch",
        "candidate_shape": list(candidate.shape),
        "rows": rows,
        "gpu_sampling": gpu,
    }
    _write_json(output_dir / "reports" / "vgg_microbatch.json", report)


def _run_callback_worker(output_dir, physical_gpu, repeats):
    target = onp.load(
        output_dir / "numpy" / "target_boundaries.npy"
    ).astype(onp.float32)
    values = jnp.asarray(0.2 + 0.6 * target, dtype=jnp.float32)

    def host_loss_and_gradient(host_values):
        array = onp.asarray(host_values, dtype=onp.float32)
        scale = onp.float32(1.0 / array.size)
        return (
            onp.asarray(onp.sum(array * array) * scale, onp.float32),
            onp.asarray(2.0 * array * scale, onp.float32),
        )

    def callback_value_and_gradient(array):
        specs = (
            jax.ShapeDtypeStruct((), jnp.float32),
            jax.ShapeDtypeStruct(array.shape, jnp.float32),
        )
        return jax.pure_callback(
            host_loss_and_gradient,
            specs,
            array,
        )

    @jax.custom_vjp
    def callback_loss(array):
        value, _ = callback_value_and_gradient(array)
        return value

    def callback_forward(array):
        value, gradient = callback_value_and_gradient(array)
        return value, gradient

    def callback_backward(gradient, cotangent):
        return (cotangent * gradient,)

    callback_loss.defvjp(callback_forward, callback_backward)
    benchmark_repeats = max(10, repeats * 3)
    stop_event, thread, samples = _start_gpu_sampler(physical_gpu)
    report = {"worker": "callback_roundtrip"}
    try:
        functions = {
            "pure_jax": jax.value_and_grad(
                lambda array: jnp.mean(array**2)
            ),
            "host_callback": jax.value_and_grad(callback_loss),
        }
        for name, function in functions.items():
            output, result, compiled, lowered = _compile_and_time(
                function,
                (values,),
                benchmark_repeats,
            )
            loss, gradient = output
            gradient_host = onp.asarray(gradient, dtype=onp.float64)
            result.update(
                {
                    "loss": float(onp.asarray(loss)),
                    "gradient_l2_norm": float(
                        onp.linalg.norm(gradient_host)
                    ),
                    "gradient_all_finite": bool(
                        onp.isfinite(gradient_host).all()
                    ),
                }
            )
            report[name] = result
            del output, gradient, compiled, lowered
            jax.clear_caches()
    finally:
        gpu = _stop_gpu_sampler(stop_event, thread, samples)
    report["gpu_sampling"] = gpu
    _write_json(output_dir / "reports" / "callback_roundtrip.json", report)
    print(json.dumps(report, sort_keys=True), flush=True)


def _run_kernel_worker(output_dir, physical_gpu, repeats):
    problem = build_forward_problem(1)
    parameters = initialize_mlp(jax.random.PRNGKey(0))
    power = mlp_power(parameters, problem.time_grid)
    eta = problem.initial_eta
    roi = _load_probe_roi(output_dir)
    step_index = jnp.asarray(
        problem_config.NUM_STEPS // 2,
        dtype=jnp.int32,
    )
    benchmark_repeats = max(5, repeats)
    stop_event, thread, samples = _start_gpu_sampler(physical_gpu)
    report = {"worker": "isolated_kernels"}
    try:
        thermal_functions = {
            "dense": _make_dense_temperature(),
            "separable": make_separable_temperature(),
        }
        report["thermal"] = {}
        dense_temperature = None
        for name, function in thermal_functions.items():
            forward_output, forward, compiled, lowered = _compile_and_time(
                function,
                (step_index, power),
                benchmark_repeats,
            )
            if name == "dense":
                dense_temperature = forward_output
            temperature_host = onp.asarray(
                forward_output,
                dtype=onp.float64,
            )
            del compiled, lowered
            jax.clear_caches()

            gradient_function = jax.value_and_grad(
                lambda schedule: jnp.mean(
                    function(step_index, schedule) ** 2
                )
            )
            output, value_and_gradient, compiled, lowered = (
                _compile_and_time(
                    gradient_function,
                    (power,),
                    benchmark_repeats,
                )
            )
            loss, gradient = output
            gradient_host = onp.asarray(gradient, dtype=onp.float64)
            report["thermal"][name] = {
                "forward": forward,
                "value_and_gradient": value_and_gradient,
                "temperature_minimum": float(temperature_host.min()),
                "temperature_maximum": float(temperature_host.max()),
                "loss": float(onp.asarray(loss)),
                "gradient_l2_norm": float(
                    onp.linalg.norm(gradient_host)
                ),
            }
            del output, gradient, compiled, lowered
            jax.clear_caches()

        report["rhs"] = {}
        rhs_variants = {
            "baseline": make_rhs(
                (
                    problem_config.NZ,
                    problem_config.NY,
                    problem_config.NX,
                    problem_config.NUM_ORIENTATIONS,
                ),
                (
                    problem_config.DOMAIN_LENGTH / problem_config.NX,
                    problem_config.DOMAIN_WIDTH / problem_config.NY,
                    problem_config.DOMAIN_HEIGHT / problem_config.NZ,
                ),
                L0=problem_config.L0,
                Qg=problem_config.QG,
                gas_const=problem_config.GAS_CONSTANT,
                T_melt=problem_config.T_MELT,
            ),
            "analytic_rhs": make_profile_rhs("analytic", "stack"),
            "direct_laplacian": make_profile_rhs("autodiff", "direct"),
            "analytic_direct": make_profile_rhs("analytic", "direct"),
        }
        for name, function in rhs_variants.items():
            rhs_arguments = (
                eta,
                dense_temperature,
                problem_config.M_G,
                problem_config.KAPPA_G,
            )
            forward_output, forward, compiled, lowered = _compile_and_time(
                function,
                rhs_arguments,
                benchmark_repeats,
            )
            rhs_host = onp.asarray(forward_output, dtype=onp.float64)
            del compiled, lowered
            jax.clear_caches()

            gradient_function = jax.value_and_grad(
                lambda values: jnp.mean(
                    function(
                        values,
                        dense_temperature,
                        problem_config.M_G,
                        problem_config.KAPPA_G,
                    )
                    ** 2
                )
            )
            output, value_and_gradient, compiled, lowered = (
                _compile_and_time(
                    gradient_function,
                    (eta,),
                    benchmark_repeats,
                )
            )
            loss, gradient = output
            gradient_host = onp.asarray(gradient, dtype=onp.float64)
            report["rhs"][name] = {
                "forward": forward,
                "value_and_gradient": value_and_gradient,
                "rhs_l2_norm": float(onp.linalg.norm(rhs_host)),
                "loss": float(onp.asarray(loss)),
                "gradient_l2_norm": float(
                    onp.linalg.norm(gradient_host)
                ),
            }
            del output, gradient, compiled, lowered
            jax.clear_caches()

        boundary_function = jax.value_and_grad(
            lambda values: jnp.mean(
                boundaries.soft_xz_boundaries(
                    values,
                    roi,
                    10.0,
                )
                ** 2
            )
        )
        output, boundary_report, compiled, lowered = _compile_and_time(
            boundary_function,
            (eta,),
            benchmark_repeats,
        )
        loss, gradient = output
        report["boundary_value_and_gradient"] = {
            **boundary_report,
            "loss": float(onp.asarray(loss)),
            "gradient_l2_norm": float(
                onp.linalg.norm(
                    onp.asarray(gradient, dtype=onp.float64)
                )
            ),
        }
        del output, gradient, compiled, lowered
        jax.clear_caches()
    finally:
        gpu = _stop_gpu_sampler(stop_event, thread, samples)
    report["gpu_sampling"] = gpu
    _write_json(output_dir / "reports" / "isolated_kernels.json", report)
    print(json.dumps(report, sort_keys=True), flush=True)


def _run_full_worker(output_dir, physical_gpu, repeats):
    target = onp.load(
        output_dir / "numpy" / "target_boundaries.npy"
    ).astype(onp.float32)
    vgg_bridge.configure(
        target,
        device="cuda",
        microbatch=config.DEFAULT_MICROBATCH,
    )
    problem = build_forward_problem(1)
    parameters = initialize_mlp(jax.random.PRNGKey(0))
    roi = _load_probe_roi(output_dir)
    loss_function = experiment.make_loss_function(problem, roi)
    transformed = jax.value_and_grad(loss_function, has_aux=True)
    beta = jnp.asarray(10.0, dtype=jnp.float32)
    stop_event, thread, samples = _start_gpu_sampler(physical_gpu)
    report = {"worker": "full_vgg_value_and_gradient"}
    try:
        torch_holder = {}

        def reset_torch_peak():
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                torch_holder["resident"] = _torch_memory_snapshot(torch)

        output, compiled_report, compiled, lowered = _compile_and_time(
            transformed,
            (parameters, beta),
            repeats,
            after_warmup=reset_torch_peak,
        )
        (loss, (style, content)), gradient = output
        gradient_host = _host_tree_vector(gradient)
        torch = sys.modules.get("torch")
        torch_peak = (
            _torch_memory_snapshot(torch)
            if torch is not None and torch.cuda.is_available()
            else None
        )
        report.update(
            {
                "compiled": compiled_report,
                "total": float(onp.asarray(loss)),
                "style": float(onp.asarray(style)),
                "content": float(onp.asarray(content)),
                "gradient_l2_norm": float(
                    onp.linalg.norm(gradient_host)
                ),
                "gradient_all_finite": bool(
                    onp.isfinite(gradient_host).all()
                ),
                "gradient_nonzero_count": int(
                    onp.count_nonzero(gradient_host)
                ),
                "torch_resident_after_warmup": torch_holder.get(
                    "resident"
                ),
                "torch_steady_state_peak": torch_peak,
                "vgg": vgg_bridge.metadata(),
            }
        )
        del output, gradient, compiled, lowered
        jax.clear_caches()
    finally:
        gpu = _stop_gpu_sampler(stop_event, thread, samples)
    report["gpu_sampling"] = gpu
    _write_json(output_dir / "reports" / "full_vgg.json", report)
    print(json.dumps(report, sort_keys=True), flush=True)


def _run_full_scan_worker(
    output_dir,
    physical_gpu,
    repeats,
    strategy,
    microbatch,
    rhs_mode="production",
):
    if strategy not in SCAN_STRATEGIES:
        raise ValueError(f"unknown scan strategy {strategy}")
    target = onp.load(
        output_dir / "numpy" / "target_boundaries.npy"
    ).astype(onp.float32)
    vgg_bridge.configure(
        target,
        device="cuda",
        microbatch=microbatch,
    )
    problem = build_forward_problem(1)
    parameters = initialize_mlp(jax.random.PRNGKey(0))
    roi = _load_probe_roi(output_dir)
    simulate = _make_scan_strategy_simulator(
        strategy,
        problem.initial_eta,
        rhs_mode=rhs_mode,
    )

    def loss_function(values, beta):
        power = mlp_power(values, problem.time_grid)
        eta = simulate(power)
        soft = boundaries.soft_xz_boundaries(
            eta,
            roi,
            beta,
        )
        return vgg_bridge.vgg_loss_with_aux(soft)

    transformed = jax.value_and_grad(loss_function, has_aux=True)
    beta = jnp.asarray(10.0, dtype=jnp.float32)
    stop_event, thread, samples = _start_gpu_sampler(physical_gpu)
    report = {
        "worker": "full_vgg_scan_strategy",
        "strategy": strategy,
        "microbatch": int(microbatch),
        "rhs_mode": rhs_mode,
    }
    try:
        lowered = jax.jit(transformed).lower(parameters, beta)
        started = time.perf_counter()
        compiled = lowered.compile()
        compile_seconds = time.perf_counter() - started
        memory = _compiled_memory_stats(compiled)
        compiled_report = {
            "compile_seconds": compile_seconds,
            "memory_analysis": memory,
        }
        try:
            output, timing = _time_compiled(
                compiled,
                (parameters, beta),
                repeats,
            )
            (loss, (style, content)), gradient = output
            gradient_host = _host_tree_vector(gradient)
            onp.savez_compressed(
                output_dir
                / "numpy"
                / (
                    f"full_scan_{strategy}_{rhs_mode}_"
                    f"mb{microbatch}_gradient.npz"
                ),
                gradient=gradient_host,
            )
            torch = sys.modules.get("torch")
            compiled_report["timing"] = timing
            report.update(
                {
                    "status": "ok",
                    "compiled": compiled_report,
                    "total": float(onp.asarray(loss)),
                    "style": float(onp.asarray(style)),
                    "content": float(onp.asarray(content)),
                    "gradient_l2_norm": float(
                        onp.linalg.norm(gradient_host)
                    ),
                    "gradient_all_finite": bool(
                        onp.isfinite(gradient_host).all()
                    ),
                    "torch_memory": (
                        _torch_memory_snapshot(torch)
                        if torch is not None and torch.cuda.is_available()
                        else None
                    ),
                    "vgg": vgg_bridge.metadata(),
                }
            )
            del output, gradient
        except Exception as error:
            report.update(
                {
                    "status": "runtime_error",
                    "compiled": compiled_report,
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            )
        del compiled, lowered
        jax.clear_caches()
    finally:
        gpu = _stop_gpu_sampler(stop_event, thread, samples)
        vgg_bridge.clear_runtime_cache()
    report["gpu_sampling"] = gpu
    report_path = (
        output_dir
        / "reports"
        / f"full_scan_{strategy}_{rhs_mode}_mb{microbatch}.json"
    )
    _write_json(report_path, report)
    print(json.dumps(report, sort_keys=True), flush=True)


def _relative_error(candidate, reference):
    numerator = onp.linalg.norm(candidate - reference)
    denominator = max(onp.linalg.norm(reference), onp.finfo(onp.float64).tiny)
    return float(numerator / denominator)


def _summarize(output_dir):
    reports_dir = output_dir / "reports"
    baseline_report = json.loads(
        (reports_dir / "jax_baseline.json").read_text(encoding="utf-8")
    )
    baseline_eta = onp.load(output_dir / "numpy" / "baseline_eta.npy")
    with onp.load(
        output_dir / "numpy" / "baseline_gradient.npz"
    ) as values:
        baseline_gradient = values["gradient"]
    baseline_forward = baseline_report["forward"]["timing"]["median_seconds"]
    baseline_vag = baseline_report["value_and_gradient"]["timing"][
        "median_seconds"
    ]
    roi = _load_probe_roi(output_dir)

    rows = []
    for variant in VARIANTS:
        report = json.loads(
            (reports_dir / f"jax_{variant}.json").read_text(
                encoding="utf-8"
            )
        )
        eta = onp.load(output_dir / "numpy" / f"{variant}_eta.npy")
        with onp.load(
            output_dir / "numpy" / f"{variant}_gradient.npz"
        ) as values:
            gradient = values["gradient"]
        forward_seconds = report["forward"]["timing"]["median_seconds"]
        vag_seconds = report["value_and_gradient"]["timing"][
            "median_seconds"
        ]
        dot = float(onp.vdot(gradient, baseline_gradient))
        norm_product = float(
            onp.linalg.norm(gradient)
            * onp.linalg.norm(baseline_gradient)
        )
        temp_bytes = report["value_and_gradient"]["memory_analysis"][
            "temp_size_in_bytes"
        ]
        rows.append(
            {
                "variant": variant,
                "thermal": report["settings"]["thermal"],
                "local_gradient": report["settings"]["local_gradient"],
                "laplacian": report["settings"]["laplacian"],
                "chunk": report["settings"]["chunk"],
                "forward_seconds": forward_seconds,
                "forward_speedup": baseline_forward / forward_seconds,
                "value_and_gradient_seconds": vag_seconds,
                "value_and_gradient_speedup": baseline_vag / vag_seconds,
                "value_and_gradient_temp_mib": temp_bytes / 2**20,
                "eta_max_abs_error": float(
                    onp.max(onp.abs(eta - baseline_eta))
                ),
                "eta_relative_l2_error": _relative_error(
                    eta.astype(onp.float64),
                    baseline_eta.astype(onp.float64),
                ),
                "gradient_relative_l2_error": _relative_error(
                    gradient,
                    baseline_gradient,
                ),
                "gradient_cosine": (
                    dot / norm_product if norm_product > 0.0 else 0.0
                ),
                "surrogate_loss": report["surrogate_loss"],
                "gradient_l2_norm": report["gradient_l2_norm"],
                "external_peak_gpu_mib": report["gpu_sampling"][
                    "peak_memory_used_mib"
                ],
            }
        )

    csv_path = reports_dir / "jax_variant_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    full = json.loads(
        (reports_dir / "full_vgg.json").read_text(encoding="utf-8")
    )
    vgg = json.loads(
        (reports_dir / "vgg_microbatch.json").read_text(encoding="utf-8")
    )
    callback = json.loads(
        (reports_dir / "callback_roundtrip.json").read_text(
            encoding="utf-8"
        )
    )
    kernels = json.loads(
        (reports_dir / "isolated_kernels.json").read_text(encoding="utf-8")
    )
    scan_rows = []
    for path in sorted(reports_dir.glob("scan_*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        value_and_gradient = report["value_and_gradient"]
        row = {
            "strategy": report["strategy"],
            "status": value_and_gradient["status"],
            "forward_seconds": report["forward"]["timing"][
                "median_seconds"
            ],
            "planned_temp_mib": value_and_gradient["planned_temp_mib"],
            "external_peak_gpu_mib": report["gpu_sampling"][
                "peak_memory_used_mib"
            ],
        }
        if value_and_gradient["status"] == "ok":
            seconds = value_and_gradient["timing"]["median_seconds"]
            row.update(
                {
                    "value_and_gradient_seconds": seconds,
                    "speedup_over_nested_default": (
                        baseline_vag / seconds
                    ),
                    "surrogate_loss": value_and_gradient[
                        "surrogate_loss"
                    ],
                    "gradient_l2_norm": value_and_gradient[
                        "gradient_l2_norm"
                    ],
                }
            )
            gradient_path = (
                output_dir
                / "numpy"
                / (
                    f"scan_{report['strategy']}_"
                    f"{report.get('rhs_mode', 'production')}_gradient.npz"
                )
            )
            legacy_gradient_path = (
                output_dir
                / "numpy"
                / f"scan_{report['strategy']}_gradient.npz"
            )
            if not gradient_path.is_file():
                gradient_path = legacy_gradient_path
            if gradient_path.is_file():
                with onp.load(gradient_path) as values:
                    gradient = values["gradient"]
                row["gradient_relative_l2_error"] = _relative_error(
                    gradient,
                    baseline_gradient,
                )
        scan_rows.append(row)
    if scan_rows:
        fieldnames = sorted(
            {key for row in scan_rows for key in row}
        )
        with (reports_dir / "scan_strategy_summary.csv").open(
            "w",
            newline="",
            encoding="utf-8",
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(scan_rows)

    full_scan_rows = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(reports_dir.glob("full_scan_*.json"))
    ]
    summary = {
        "scope": {
            "grid": [
                problem_config.NZ,
                problem_config.NY,
                problem_config.NX,
            ],
            "orientations": problem_config.NUM_ORIENTATIONS,
            "phase_field_steps": problem_config.NUM_STEPS,
            "integral_steps": problem_config.INTEGRAL_STEPS,
            "roi": list(roi),
            "boundary_shape": [
                problem_config.NY,
                43,
                193,
            ],
            "vgg_input_shape": list(config.VGG_INPUT_SHAPE),
        },
        "jax_variants": rows,
        "full_vgg": full,
        "vgg_microbatch": vgg,
        "callback_roundtrip": callback,
        "isolated_kernels": kernels,
        "scan_strategies": scan_rows,
        "full_vgg_scan_strategies": full_scan_rows,
    }
    _write_json(reports_dir / "summary.json", summary)
    return summary


def _run_worker(args):
    output_dir = args.output_dir.resolve()
    if args.worker == "assets":
        _run_asset_worker(output_dir, args.physical_gpu)
    elif args.worker.startswith("jax:"):
        _run_jax_worker(
            output_dir,
            args.physical_gpu,
            args.repeats,
            args.worker.split(":", 1)[1],
        )
    elif args.worker.startswith("scan:"):
        parts = args.worker.split(":")
        if len(parts) == 2:
            _, strategy = parts
            rhs_mode = "production"
        elif len(parts) == 3:
            _, strategy, rhs_mode = parts
        else:
            raise ValueError(f"invalid scan worker {args.worker}")
        _run_scan_worker(
            output_dir,
            args.physical_gpu,
            args.repeats,
            strategy,
            rhs_mode=rhs_mode,
        )
    elif args.worker == "vgg":
        _run_vgg_worker(
            output_dir,
            args.physical_gpu,
            args.repeats,
            args.microbatches,
        )
    elif args.worker == "callback":
        _run_callback_worker(
            output_dir,
            args.physical_gpu,
            args.repeats,
        )
    elif args.worker == "kernels":
        _run_kernel_worker(
            output_dir,
            args.physical_gpu,
            args.repeats,
        )
    elif args.worker == "full":
        _run_full_worker(
            output_dir,
            args.physical_gpu,
            args.repeats,
        )
    elif args.worker.startswith("fullscan:"):
        parts = args.worker.split(":")
        if len(parts) == 3:
            _, strategy, microbatch = parts
            rhs_mode = "production"
        elif len(parts) == 4:
            _, strategy, microbatch, rhs_mode = parts
        else:
            raise ValueError(f"invalid fullscan worker {args.worker}")
        _run_full_scan_worker(
            output_dir,
            args.physical_gpu,
            args.repeats,
            strategy,
            int(microbatch),
            rhs_mode=rhs_mode,
        )
    else:
        raise ValueError(f"unknown worker {args.worker}")


def _run_subprocess(module, output_dir, args, worker):
    command = [
        sys.executable,
        "-m",
        module,
        "--output-dir",
        str(output_dir),
        "--physical-gpu",
        str(args.physical_gpu),
        "--repeats",
        str(args.repeats),
        "--worker",
        worker,
    ]
    if worker == "vgg":
        command.extend(
            [
                "--microbatches",
                *[str(value) for value in args.microbatches],
            ]
        )
    print("RUN " + " ".join(command), flush=True)
    subprocess.run(command, check=True)


def _run_orchestrator(args):
    output_dir = args.output_dir.resolve()
    experiment.assert_output_available(output_dir)
    for relative in ("reports", "numpy"):
        (output_dir / relative).mkdir(parents=True, exist_ok=True)

    config_report = {
        "command": sys.argv,
        "environment": {
            name: os.environ.get(name)
            for name in (
                "CUDA_VISIBLE_DEVICES",
                "XLA_PYTHON_CLIENT_PREALLOCATE",
                "XLA_PYTHON_CLIENT_MEM_FRACTION",
                "TF_GPU_ALLOCATOR",
            )
        },
        "physical_gpu": args.physical_gpu,
        "repeats": args.repeats,
        "microbatches": args.microbatches,
        "variants": VARIANTS,
        "python": sys.version,
        "jax": jax.__version__,
        "started_unix": time.time(),
    }
    _write_json(output_dir / "reports" / "config.json", config_report)
    module = "src.pf.vgg_design.profile_performance"
    _run_subprocess(module, output_dir, args, "assets")
    _run_subprocess(module, output_dir, args, "kernels")
    for variant in VARIANTS:
        _run_subprocess(module, output_dir, args, f"jax:{variant}")
    _run_subprocess(module, output_dir, args, "callback")
    _run_subprocess(module, output_dir, args, "vgg")
    _run_subprocess(module, output_dir, args, "full")
    for strategy in SCAN_STRATEGIES:
        _run_subprocess(module, output_dir, args, f"scan:{strategy}")
    _run_subprocess(
        module,
        output_dir,
        args,
        f"fullscan:nested_unroll5:{config.DEFAULT_MICROBATCH}",
    )
    summary = _summarize(output_dir)
    config_report["finished_unix"] = time.time()
    config_report["elapsed_seconds"] = (
        config_report["finished_unix"] - config_report["started_unix"]
    )
    _write_json(output_dir / "reports" / "config.json", config_report)
    print(
        json.dumps(
            {
                "status": "complete",
                "output_dir": str(output_dir),
                "elapsed_seconds": config_report["elapsed_seconds"],
                "variants": len(summary["jax_variants"]),
            },
            sort_keys=True,
        ),
        flush=True,
    )


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--physical-gpu", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--microbatches",
        type=int,
        nargs="+",
        default=(1, 2, 4, 8, 16, 32),
    )
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    values = parser.parse_args()
    if values.repeats < 1:
        parser.error("--repeats must be positive")
    if any(value < 1 for value in values.microbatches):
        parser.error("--microbatches must be positive")
    return values


def main():
    args = _parse_args()
    if args.worker:
        _run_worker(args)
    else:
        _run_orchestrator(args)


if __name__ == "__main__":
    main()
