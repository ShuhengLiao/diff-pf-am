"""Calibrate eta, phi1 and phi2 on case 0, then evaluate cases 0--4."""
import argparse
import json
import os
from pathlib import Path
import time

from diffpf.tasks.thermal_calibration import settings as s


def build_calculation(centroids):
    import jax
    import jax.numpy as jnp
    from diffpf.common.materials import IN718 as material
    from diffpf.common.thermal import make_get_T

    temperatures = {case: make_get_T(
        centroids, power, velocity, alpha=material["thermal_diffusivity"],
        rho=material["density"], cp=material["heat_capacity"],
        total_time=s.TOTAL_TIME, t_off=s.T_OFF, dt=s.DT,
        integral_steps=s.INTEGRAL_STEPS, z_surface=s.DOMAIN_MM,
        T0=material["ambient_temperature"], T_cap=s.TEMPERATURE_CAP)
        for case, (power, velocity) in s.CASES.items()}

    def melt(temperature):
        field = 0.5 * (1 + jnp.tanh(100 * (temperature / material["solidus_temperature"] - 1)))
        return field.reshape(s.SHAPE_ZYX).max(axis=-1)

    def objective(parameters, target):
        temperature = temperatures[0](s.T_EVAL, *parameters)
        prediction = melt(temperature)
        field = temperature.reshape(s.SHAPE_ZYX)
        bottom, side = field[0, 50, 50], field[-1, 0, 50]
        data_loss = jnp.sum((target - prediction)**2) / jnp.sum(target**2)
        penalty = 1e5 * (jax.nn.relu(bottom - material["solidus_temperature"]) +
                         jax.nn.relu(side - material["solidus_temperature"]))
        return data_loss + penalty

    return temperatures, melt, objective


def run(args):
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    from diffpf.common.grid import cell_centers
    from diffpf.common.io import (read_npz, save_npz, write_json, write_csv,
                                 verify_inputs, runtime_metadata, require_fp32, json_value)

    require_fp32()
    inputs = verify_inputs(args.input_dir)
    experiment = json_value(dict(inputs=inputs,
        settings={key: value for key, value in vars(s).items() if key.isupper()}))
    target = np.load(args.input_dir / "exp0.npy", allow_pickle=False)
    if target.shape != (100, 100) or not np.isfinite(target).all():
        raise ValueError("Expected the frozen 100 x 100 experimental section")
    centroids = cell_centers((s.DOMAIN_MM,) * 3, s.SHAPE_ZYX)
    temperatures, melt, objective = build_calculation(centroids)
    vg = jax.jit(jax.value_and_grad(objective))
    parameters = jnp.array(s.INITIAL_PARAMETERS)
    optimizer = optax.adam(s.LEARNING_RATE)
    state = optimizer.init(parameters)
    start_update = 0
    if args.restart:
        saved = read_npz(args.restart)
        if int(saved["schema_version"]) != 1 or str(saved["task"]) != "thermal":
            raise ValueError("Unsupported thermal checkpoint")
        if str(saved["input_sha256"]) != inputs["exp0.npy"]["sha256"]:
            raise ValueError("Restart experimental input differs")
        if json.loads(str(saved["experiment_json"])) != experiment:
            raise ValueError("Restart scientific settings or inputs differ")
        for name in ("parameters", "adam_mu", "adam_nu"):
            if saved[name].shape != (3,) or saved[name].dtype != np.float32:
                raise ValueError(f"Invalid checkpoint field {name}")
        parameters = jnp.asarray(saved["parameters"])
        state = (state[0]._replace(count=jnp.asarray(saved["adam_count"]),
                                  mu=jnp.asarray(saved["adam_mu"]),
                                  nu=jnp.asarray(saved["adam_nu"])), *state[1:])
        start_update = int(saved["update"])
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    (out / "checkpoints").mkdir()
    config = dict(task="thermal", input_files=inputs, initial_parameters=s.INITIAL_PARAMETERS,
                  learning_rate=s.LEARNING_RATE, max_updates=args.max_updates,
                  starting_update=start_update, optimizer_history_restored=bool(args.restart),
                  runtime=runtime_metadata(("jax", "jaxlib", "numpy", "optax")),
                  settings={k: v for k, v in vars(s).items() if k.isupper()})
    write_json(out / "config.json", config)
    rows, parameter_history, losses = [], [], []
    started = time.monotonic()
    target_jax = jnp.asarray(target)
    for local_step in range(args.max_updates + 1):
        value, gradient = jax.device_get(vg(parameters, target_jax))
        if not np.isfinite(value) or not np.isfinite(gradient).all():
            raise FloatingPointError("Nonfinite thermal value or gradient")
        step = start_update + local_step
        if args.restart and local_step == 0:
            np.testing.assert_allclose(value, saved["value"], rtol=1e-6, atol=1e-7)
            np.testing.assert_allclose(gradient, saved["gradient"], rtol=1e-4, atol=1e-7)
        p = np.asarray(parameters)
        row = dict(update=step, loss=float(value), eta=float(p[0]), phi1=float(p[1]),
                   phi2=float(p[2]), gradient_eta=float(gradient[0]),
                   gradient_phi1=float(gradient[1]), gradient_phi2=float(gradient[2]),
                   wall_seconds=time.monotonic() - started)
        rows.append(row)
        parameter_history.append(p.copy())
        losses.append(float(value))
        write_csv(out / "history.csv", rows)
        save_npz(out / "checkpoints/final.npz", schema_version=np.int32(1), task=np.array("thermal"),
                 update=np.int32(step), parameters=p, value=np.float32(value),
                 gradient=gradient, adam_count=np.asarray(state[0].count),
                 adam_mu=np.asarray(state[0].mu), adam_nu=np.asarray(state[0].nu),
                 experiment_json=np.array(json.dumps(experiment, sort_keys=True)),
                 input_sha256=np.array(inputs["exp0.npy"]["sha256"]))
        print(f"update={step} loss={float(value):.9g} parameters={p.tolist()}", flush=True)
        if local_step < args.max_updates:
            updates, state = optimizer.update(jnp.asarray(gradient), state)
            parameters = optax.apply_updates(parameters, updates)
    save_npz(out / "history.npz", parameters=np.stack(parameter_history), losses=np.array(losses),
             initial_prediction=np.asarray(melt(temperatures[0](s.T_EVAL, *parameter_history[0]))),
             final_prediction=np.asarray(melt(temperatures[0](s.T_EVAL, *parameters))),
             experiment=np.asarray(target_jax))
    write_json(out / "thermal_parameters.json", dict(parameter_names=["eta", "phi1", "phi2"],
                                                     parameters=np.asarray(parameters).tolist()))
    # The paper uses a time maximum for held-out geometry, not the calibration snapshot.
    from diffpf.common.materials import IN718
    case_rows = []
    times = np.linspace(*s.PREDICTION_TIMES[:2], s.PREDICTION_TIMES[2])
    for case, (power, speed) in s.CASES.items():
        # Retain the original eager prediction and max-of-soft-masks order.
        predict = lambda t: temperatures[case](t, *parameters)
        maximum = np.zeros(np.prod(s.SHAPE_ZYX), dtype=np.float32)
        accumulated = np.zeros_like(maximum)
        for t in times:
            field = np.asarray(predict(float(t)))[:, 0]
            maximum = np.maximum(maximum, field)
            accumulated = np.maximum(accumulated,
                0.5 * (1 + np.tanh(100 * (field / IN718["solidus_temperature"] - 1))))
        mask = accumulated.reshape(s.SHAPE_ZYX).max(axis=-1)
        experiment = np.load(args.input_dir / f"exp{case}.npy", allow_pickle=False).astype(np.float32)
        save_npz(out / f"case{case}.npz", experiment=experiment, prediction=mask,
                 maximum_temperature=maximum.reshape(s.SHAPE_ZYX).max(axis=-1),
                 parameters=np.asarray(parameters), power_W=np.float32(power), speed_mm_s=np.float32(speed))
        row = dict(case=case, power_W=power, speed_mm_s=speed)
        for role, image in (("prediction", mask), ("experiment", experiment)):
            row.update({f"depth_{role}_um": float(image.sum(axis=0).max() * 2),
                        f"width_{role}_um": float(image.sum(axis=1).max() * 2),
                        f"area_{role}_um2": float(image.sum() * 4)})
        case_rows.append(row)
    write_csv(out / "geometry.csv", case_rows)
    write_json(out / "summary.json", dict(completed=True, final_loss=losses[-1],
               final_parameters=np.asarray(parameters), accepted_updates=args.max_updates,
               elapsed_seconds=time.monotonic() - started))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-updates", type=int, default=s.MAX_UPDATES)
    parser.add_argument("--restart", type=Path)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    args = parser.parse_args()
    if args.max_updates < 0:
        parser.error("--max-updates must be nonnegative")
    os.environ["JAX_PLATFORMS"] = "cpu" if args.device == "cpu" else "cuda"
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    run(args)


if __name__ == "__main__":
    main()
