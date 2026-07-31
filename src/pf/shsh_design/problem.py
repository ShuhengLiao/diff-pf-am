"""Reduced isotropic Allen--Cahn forward problem and power parameterization."""

from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as onp

from src.allen_cahn import (
    make_get_T,
    make_rhs,
)
from src.arguments import args
from src.checkpoint import remat_scan
from src.pf.shsh_design import config
from src.pf.shsh_design.shsh import orientation_basis


class ForwardProblem(NamedTuple):
    case: str
    seed: int
    initial_eta: jax.Array
    basis: jax.Array
    quaternions: onp.ndarray
    time_grid: jax.Array
    ground_truth_power: jax.Array
    get_temperature: object
    simulate: object


def configure_arguments(case):
    args.case = case
    args.num_oris = config.NUM_ORIENTATIONS
    args.num_grains = config.NUM_GRAINS
    args.domain_length = config.DOMAIN_LENGTH
    args.domain_width = config.DOMAIN_WIDTH
    args.domain_height = config.DOMAIN_HEIGHT
    args.dt = config.DT
    args.T_melt = config.T_MELT
    args.T_ambient = config.T_AMBIENT
    args.dim = 3


def ground_truth_power(time_grid):
    x = time_grid / config.T_OFF
    shape = (
        0.25 * jnp.sin(10.0 * x + 1.0)
        + 0.2 * jnp.sin(18.0 * x + 5.0)
        + 0.5
    )
    return config.POWER_MIN + config.POWER_RANGE * shape


def initialize_mlp(key, layers=(1, 50, 50, 1)):
    keys = jax.random.split(key, len(layers) - 1)
    parameters = []
    for layer, layer_key in enumerate(keys):
        fan_in, fan_out = layers[layer], layers[layer + 1]
        weights = (
            jax.random.normal(layer_key, (fan_in, fan_out))
            * jnp.sqrt(2.0 / fan_in)
        )
        parameters.append((weights, jnp.zeros((fan_out,), weights.dtype)))
    return parameters


def mlp_power(parameters, time_grid):
    activations = time_grid[:, None] / config.T_OFF
    for weights, bias in parameters[:-1]:
        activations = jnp.tanh(activations @ weights + bias)
    weights, bias = parameters[-1]
    unit_power = jax.nn.sigmoid((activations @ weights + bias)[:, 0])
    return config.POWER_MIN + config.POWER_RANGE * unit_power


def _load_tesr_grain_ids(path):
    tokens = Path(path).read_text(encoding="utf-8").replace("\n", " ").split()
    general_index = tokens.index("**general")
    dimension = int(tokens[general_index + 1])
    if dimension != 3:
        raise ValueError(f"expected a 3D tessellation, got dimension {dimension}")
    grid_shape = tuple(
        int(value) for value in tokens[general_index + 2 : general_index + 5]
    )
    expected_shape = (config.NX, config.NY, config.NZ)
    if grid_shape != expected_shape:
        raise ValueError(
            f"tessellation grid {grid_shape} does not match {expected_shape}"
        )
    data_index = tokens.index("**data")
    end_index = tokens.index("***end")
    grain_ids = []
    for token in tokens[data_index + 1 : end_index]:
        if token.lstrip("+-").isdigit():
            grain_ids.append(int(token))
    grain_ids = onp.asarray(grain_ids, dtype=onp.int64)
    expected_cells = config.NX * config.NY * config.NZ
    if grain_ids.size != expected_cells:
        raise ValueError(
            f"tessellation has {grain_ids.size} cells, expected {expected_cells}"
        )
    return grain_ids


def _regular_cell_centroids():
    x = (onp.arange(config.NX) + 0.5) * config.DOMAIN_LENGTH / config.NX
    y = (onp.arange(config.NY) + 0.5) * config.DOMAIN_WIDTH / config.NY
    z = (onp.arange(config.NZ) + 0.5) * config.DOMAIN_HEIGHT / config.NZ
    z_grid, y_grid, x_grid = onp.meshgrid(z, y, x, indexing="ij")
    return onp.stack(
        (x_grid.reshape(-1), y_grid.reshape(-1), z_grid.reshape(-1)),
        axis=-1,
    )


def _initial_orientation_indices(grain_ids):
    random_state = onp.random.RandomState(0)
    grain_orientations = random_state.randint(
        config.NUM_ORIENTATIONS, size=int(grain_ids.max())
    )
    return grain_orientations[grain_ids - 1]


def build_forward_problem(seed):
    case = f"shsh_design_seed{seed}"
    configure_arguments(case)
    grain_ids = _load_tesr_grain_ids(
        Path("data/neper") / case / "raster.tesr"
    )
    orientation_indices = _initial_orientation_indices(grain_ids)
    initial_eta = jax.nn.one_hot(
        jnp.asarray(orientation_indices),
        config.NUM_ORIENTATIONS,
        dtype=jnp.float32,
    )
    centroids = _regular_cell_centroids()
    quaternion_path = Path("data/neper/shsh_design_orientations.npy")
    quaternions = onp.load(quaternion_path)
    basis = orientation_basis(quaternions, initial_eta.dtype)

    thermal = make_get_T(
        centroids,
        config.POWER_MAX,
        config.VELOCITY,
        alpha=config.ALPHA,
        rho=config.RHO,
        cp=config.CP,
        total_time=config.TOTAL_TIME,
        t_off=config.T_OFF,
        dt=config.DT,
        integral_steps=config.INTEGRAL_STEPS,
        z_surface=config.DOMAIN_HEIGHT,
        y_track=0.5 * config.DOMAIN_WIDTH,
        x_start=config.X_START,
        T0=config.T_AMBIENT,
        axes=config.GOLDAK_AXES,
    )

    def get_temperature(step, power_schedule):
        return thermal(
            step * config.DT,
            config.POWER_FRACTION,
            0.0,
            0.0,
            power_schedule,
        )

    isotropic_rhs = make_rhs(
        (config.NZ, config.NY, config.NX, config.NUM_ORIENTATIONS),
        (
            config.DOMAIN_LENGTH / config.NX,
            config.DOMAIN_WIDTH / config.NY,
            config.DOMAIN_HEIGHT / config.NZ,
        ),
        L0=config.L0,
        Qg=config.QG,
        gas_const=config.GAS_CONSTANT,
        T_melt=config.T_MELT,
    )

    def simulate(power_schedule):
        def step(eta, step_index):
            temperature = get_temperature(step_index, power_schedule)
            rate = isotropic_rhs(
                eta, temperature, config.M_G, config.KAPPA_G
            )
            return eta + config.DT * rate

        return remat_scan(
            step,
            initial_eta,
            config.NUM_STEPS,
            config.CHECKPOINT_CHUNK,
        )

    time_grid = jnp.arange(config.NUM_STEPS + 1) * config.DT
    return ForwardProblem(
        case=case,
        seed=seed,
        initial_eta=initial_eta,
        basis=basis,
        quaternions=quaternions,
        time_grid=time_grid,
        ground_truth_power=ground_truth_power(time_grid),
        get_temperature=get_temperature,
        simulate=simulate,
    )


def target_melt_roi(problem, stride=20):
    """Build the fixed rectangular x-z ROI from the target melt history."""
    melted = onp.zeros(
        (config.NZ, config.NY, config.NX), dtype=onp.bool_
    )
    temperature_at_step = jax.jit(
        lambda step: problem.get_temperature(
            step, problem.ground_truth_power
        )[:, 0]
    )
    for step in range(0, config.NUM_STEPS + 1, stride):
        temperature = onp.asarray(temperature_at_step(step))
        melted |= temperature.reshape(
            config.NZ, config.NY, config.NX
        ) >= config.T_MELT

    projection = onp.any(melted, axis=1)
    occupied_z, occupied_x = onp.nonzero(projection)
    if occupied_z.size == 0:
        return (0, config.NZ, 0, config.NX), melted

    z_start = max(0, int(occupied_z.min()) - config.ROI_PADDING)
    z_stop = min(config.NZ, int(occupied_z.max()) + config.ROI_PADDING + 1)
    x_start = max(0, int(occupied_x.min()) - config.ROI_PADDING)
    x_stop = min(config.NX, int(occupied_x.max()) + config.ROI_PADDING + 1)
    minimum_size = config.CORRELATION_SIZE
    if z_stop - z_start < minimum_size:
        missing = minimum_size - (z_stop - z_start)
        z_start = max(0, z_start - (missing + 1) // 2)
        z_stop = min(config.NZ, z_start + minimum_size)
        z_start = max(0, z_stop - minimum_size)
    if x_stop - x_start < minimum_size:
        missing = minimum_size - (x_stop - x_start)
        x_start = max(0, x_start - (missing + 1) // 2)
        x_stop = min(config.NX, x_start + minimum_size)
        x_start = max(0, x_stop - minimum_size)
    return (z_start, z_stop, x_start, x_stop), melted
