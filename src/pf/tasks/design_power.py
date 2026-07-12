"""Example 2 power design through anisotropic phase field and cube27 nucleation."""
import argparse
import json
import os
import pickle
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as np
import numpy as onp
import optax

from src.arguments import args
from src.neper_mesh import neper_domain
from src.pf.allen_cahn import initialization
from src.pf.config import MaterialConfig, ModelConfig, ModelParameters
from src.pf.solver import make_simulator
from src.pf_sim.allen_cahn import make_get_T


L, W, H = 0.6, 0.2, 0.1
NX, NY, NZ = 300, 100, 50
N_GRAINS = 12000
NUM_ORIENTATIONS = 20
DT = 2e-7
TOTAL_TIME = 7e-4
T_OFF = 5e-4
N_STEPS = 3500
VELOCITY = 1000.0
X_START = 0.05
HEAT_AXES = (0.05, 0.05, 0.07)
POWER_FRACTION = 0.4
ALPHA, RHO, CP = 5.2, 8.08e-6, 770.0
MELTING_TEMPERATURE = 1723.0
INTEGRAL_STEPS = 50
P_MIN, P_MAX = 100.0, 300.0
T_AMBIENT = 300.0
DEFAULT_PARAMETERS = ModelParameters(m_g=2.4e-4, kappa_g=2.77e-9, rate_scale=1e-3)
DEFAULT_OUT_DIR = Path("data/local_results/pf/power_design")


def configure_legacy_mesh_arguments():
    args.case = "pf_ex2"
    args.num_oris = NUM_ORIENTATIONS
    args.num_grains = N_GRAINS
    args.domain_length = L
    args.domain_width = W
    args.domain_height = H
    args.dt = DT
    args.T_melt = MELTING_TEMPERATURE
    args.T_ambient = T_AMBIENT
    args.dim = 3


def power_ground_truth(time_grid):
    x = time_grid / T_OFF
    shape = 0.25 * np.sin(10.0 * x + 1.0) + 0.2 * np.sin(18.0 * x + 5.0) + 0.5
    return P_MIN + (P_MAX - P_MIN) * shape


def init_mlp(key, layers=(1, 50, 50, 1)):
    keys = jax.random.split(key, len(layers) - 1)
    return [
        (
            jax.random.normal(layer_key, (layers[i], layers[i + 1]))
            * np.sqrt(2.0 / layers[i]),
            np.zeros((layers[i + 1],)),
        )
        for i, layer_key in enumerate(keys)
    ]


def mlp_power(parameters, time_grid):
    values = time_grid[:, None] / T_OFF
    for weights, bias in parameters[:-1]:
        values = np.tanh(values @ weights + bias)
    weights, bias = parameters[-1]
    return P_MIN + (P_MAX - P_MIN) * jax.nn.sigmoid(
        (values @ weights + bias)[:, 0]
    )


def model_config():
    return ModelConfig(
        grid_shape=(NZ, NY, NX),
        spacing=(L / NX, W / NY, H / NZ),
        dt=DT,
        num_orientations=NUM_ORIENTATIONS,
        material=MaterialConfig(
            L0=3.5e12,
            Qg=1.4e5,
            gas_const=8.3,
            melting_temperature=MELTING_TEMPERATURE,
        ),
    )


def build_problem():
    configure_legacy_mesh_arguments()
    poly = neper_domain(
        "ex2_full", N_GRAINS, L, W, H, NX, NY, NZ, seed=1, regenerate=False
    )
    centroids = onp.asarray(poly.mesh.cell_centers().points)
    initial_eta = initialization(poly.mesh.cell_data["ori_inds"], NUM_ORIENTATIONS)
    temperature_model = make_get_T(
        centroids,
        P_MAX,
        VELOCITY,
        alpha=ALPHA,
        rho=RHO,
        cp=CP,
        total_time=TOTAL_TIME,
        t_off=T_OFF,
        dt=DT,
        integral_steps=INTEGRAL_STEPS,
        z_surface=H,
        y_track=0.5 * W,
        x_start=X_START,
        T0=T_AMBIENT,
        axes=HEAT_AXES,
    )

    def temperature_at_step(step, power_schedule):
        return temperature_model(
            step * DT, POWER_FRACTION, 0.0, 0.0, power_schedule
        )

    simulate = make_simulator(temperature_at_step, N_STEPS, model_config(), chunk=50)
    return poly, initial_eta, simulate


def make_loss(initial_eta, simulate, target_onehot, seed, physical_parameters):
    rng_key = jax.random.PRNGKey(seed)
    time_grid = np.arange(N_STEPS + 1, dtype=np.float32) * DT

    def loss_fn(mlp_parameters):
        power = mlp_power(mlp_parameters, time_grid)
        final_state = simulate(initial_eta, power, physical_parameters, rng_key)
        return optax.softmax_cross_entropy(
            final_state.eta * 1e5, target_onehot
        ).mean()

    return loss_fn


def build_target(initial_eta, simulate, seed, physical_parameters=DEFAULT_PARAMETERS):
    time_grid = np.arange(N_STEPS + 1, dtype=np.float32) * DT
    target_state = simulate(
        initial_eta,
        power_ground_truth(time_grid),
        physical_parameters,
        jax.random.PRNGKey(seed),
    )
    target_ids = np.argmax(target_state.eta, axis=1)
    return jax.nn.one_hot(target_ids, NUM_ORIENTATIONS, dtype=initial_eta.dtype)


def _save_checkpoint(out_dir, iteration, parameters, optimizer_state, losses):
    numpy_dir = out_dir / "numpy"
    numpy_dir.mkdir(parents=True, exist_ok=True)
    with (numpy_dir / "optimizer_latest.pkl").open("wb") as stream:
        pickle.dump(
            {
                "iteration": iteration,
                "parameters": jax.device_get(parameters),
                "optimizer_state": jax.device_get(optimizer_state),
            },
            stream,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    onp.save(numpy_dir / "loss_history.npy", onp.asarray(losses))


def run(n_iterations=300, seed=0, out_dir=DEFAULT_OUT_DIR):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _, initial_eta, simulate = build_problem()
    target = build_target(initial_eta, simulate, seed)
    loss_fn = make_loss(initial_eta, simulate, target, seed, DEFAULT_PARAMETERS)
    parameters = init_mlp(jax.random.PRNGKey(0))
    optimizer = optax.adam(1e-2)
    optimizer_state = optimizer.init(parameters)
    value_and_grad = jax.jit(jax.value_and_grad(loss_fn))
    losses = []
    start = time.time()
    for iteration in range(n_iterations):
        loss, gradient = value_and_grad(parameters)
        updates, optimizer_state = optimizer.update(
            gradient, optimizer_state, parameters
        )
        parameters = optax.apply_updates(parameters, updates)
        losses.append(float(loss))
        print(f"iteration={iteration:04d} loss={float(loss):.9e}", flush=True)
        if iteration % 20 == 0 or iteration == n_iterations - 1:
            _save_checkpoint(out_dir, iteration, parameters, optimizer_state, losses)
    report = {
        "parameters_calibrated": False,
        "m_g": DEFAULT_PARAMETERS.m_g,
        "kappa_g": DEFAULT_PARAMETERS.kappa_g,
        "rate_scale": DEFAULT_PARAMETERS.rate_scale,
        "grid_shape": [NZ, NY, NX],
        "n_steps": N_STEPS,
        "iterations": n_iterations,
        "seed": seed,
        "final_loss": losses[-1],
        "elapsed_seconds": time.time() - start,
    }
    (out_dir / "reports").mkdir(exist_ok=True)
    with (out_dir / "reports" / "design_report.json").open("w") as stream:
        json.dump(report, stream, indent=2)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iters", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    namespace = parser.parse_args()
    run(namespace.iters, namespace.seed, namespace.out_dir)


if __name__ == "__main__":
    main()
