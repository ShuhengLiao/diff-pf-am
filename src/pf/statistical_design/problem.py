"""Reduced phase-field forward model without VGG or SHSH dependencies."""

import hashlib
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as onp

from src.pf.shsh_design import config
from src.pf.statistical_design.config import POWER_CONTROL_POINTS


class ReducedStatisticalProblem(NamedTuple):
    time_grid: jax.Array
    ground_truth_power: jax.Array
    get_temperature: object
    simulate_one: object
    simulate_batch: object
    num_steps: int


class MeltCoverage(NamedTuple):
    by_x: jax.Array
    total: jax.Array
    field: jax.Array


def configure_arguments(case="statistical_design"):
    from src.arguments import args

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
    position = time_grid / config.T_OFF
    shape = (
        0.25 * jnp.sin(10.0 * position + 1.0)
        + 0.2 * jnp.sin(18.0 * position + 5.0)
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


def power_control_times(time_grid, count=POWER_CONTROL_POINTS):
    """Return controls over the laser-on interval, excluding pure cooling time."""
    if int(count) < 2:
        raise ValueError("at least two power control points are required")
    time_grid = jnp.asarray(time_grid)
    active_stop = jnp.minimum(
        time_grid[-1], jnp.asarray(config.T_OFF, dtype=time_grid.dtype)
    )
    return jnp.linspace(time_grid[0], active_stop, int(count))


def interpolate_power_controls(control_values, time_grid):
    """Piecewise-linearly interpolate bounded power control values."""
    control_values = jnp.asarray(control_values)
    time_grid = jnp.asarray(time_grid, dtype=control_values.dtype)
    control_times = power_control_times(time_grid, control_values.size)
    return jnp.interp(time_grid, control_times, control_values)


def power_control_values(control_logits):
    """Map unconstrained optimizer variables to physical power controls."""
    control_logits = jnp.asarray(control_logits)
    return config.POWER_MIN + config.POWER_RANGE * jax.nn.sigmoid(control_logits)


def power_control_logits(control_values, epsilon=1.0e-6):
    """Map bounded physical controls back to unconstrained optimizer variables."""
    control_values = jnp.asarray(control_values)
    unit = (control_values - config.POWER_MIN) / config.POWER_RANGE
    unit = jnp.clip(unit, epsilon, 1.0 - epsilon)
    return jnp.log(unit) - jnp.log1p(-unit)


def power_from_control_logits(control_logits, time_grid):
    return interpolate_power_controls(power_control_values(control_logits), time_grid)


def initialize_power_controls(key, count=POWER_CONTROL_POINTS):
    """Cold-start bounded laser-on controls close to 200 W."""
    return 0.05 * jax.random.normal(key, (int(count),), dtype=jnp.float32)


def target_power_control_values(time_grid, count=POWER_CONTROL_POINTS):
    """Sample the original synthetic target at the shared control times."""
    return ground_truth_power(power_control_times(time_grid, count))


def eight_control_target_power(time_grid):
    """Synthetic target lying exactly in the active eight-control search space."""
    return interpolate_power_controls(
        target_power_control_values(time_grid), time_grid
    )


def _regular_cell_centroids():
    x = (onp.arange(config.NX) + 0.5) * config.DOMAIN_LENGTH / config.NX
    y = (onp.arange(config.NY) + 0.5) * config.DOMAIN_WIDTH / config.NY
    z = (onp.arange(config.NZ) + 0.5) * config.DOMAIN_HEIGHT / config.NZ
    z_grid, y_grid, x_grid = onp.meshgrid(z, y, x, indexing="ij")
    return onp.stack(
        (x_grid.reshape(-1), y_grid.reshape(-1), z_grid.reshape(-1)), axis=-1
    )


def _load_grain_ids(path):
    tokens = Path(path).read_text(encoding="utf-8").replace("\n", " ").split()
    general = tokens.index("**general")
    shape = tuple(int(value) for value in tokens[general + 2 : general + 5])
    if shape != (config.NX, config.NY, config.NZ):
        raise ValueError(f"tessellation grid {shape} does not match reduced grid")
    first = tokens.index("**data") + 1
    last = tokens.index("***end")
    grain_ids = onp.asarray(
        [int(token) for token in tokens[first:last] if token.lstrip("+-").isdigit()],
        dtype=onp.int64,
    )
    expected = config.NX * config.NY * config.NZ
    if grain_ids.size != expected:
        raise ValueError(f"tessellation has {grain_ids.size} cells, expected {expected}")
    return grain_ids


def load_initial_eta(seed):
    path = Path("data/neper") / f"shsh_design_seed{int(seed)}" / "raster.tesr"
    grain_ids = _load_grain_ids(path)
    random_state = onp.random.RandomState(0)
    grain_orientations = random_state.randint(
        config.NUM_ORIENTATIONS, size=int(grain_ids.max())
    )
    indices = grain_orientations[grain_ids - 1].reshape(
        config.NZ, config.NY, config.NX
    )
    return jax.nn.one_hot(
        jnp.asarray(indices), config.NUM_ORIENTATIONS, dtype=jnp.float32
    )


def tesr_sha256(seed):
    path = Path("data/neper") / f"shsh_design_seed{int(seed)}" / "raster.tesr"
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_reduced_problem(*, num_steps=config.NUM_STEPS, checkpoint_chunk=None):
    """Build the common thermal/PF operator; initial eta is supplied per call."""
    from src.allen_cahn import make_get_T, make_rhs
    from src.checkpoint import remat_scan

    configure_arguments()
    num_steps = int(num_steps)
    if checkpoint_chunk is None:
        checkpoint_chunk = config.CHECKPOINT_CHUNK
    checkpoint_chunk = int(checkpoint_chunk)
    if num_steps < 1 or checkpoint_chunk < 1 or num_steps % checkpoint_chunk:
        raise ValueError("num_steps must be positive and divisible by checkpoint_chunk")
    centroids = _regular_cell_centroids()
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

    rhs = make_rhs(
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

    def simulate_one(initial_eta, power_schedule):
        initial_eta = jnp.asarray(initial_eta)
        flat = initial_eta.reshape(-1, config.NUM_ORIENTATIONS)

        def step(eta, step_index):
            temperature = get_temperature(step_index, power_schedule)
            return eta + config.DT * rhs(
                eta, temperature, config.M_G, config.KAPPA_G
            )

        final = remat_scan(step, flat, num_steps, checkpoint_chunk)
        return final.reshape(
            config.NZ, config.NY, config.NX, config.NUM_ORIENTATIONS
        )

    def simulate_batch(initial_eta_batch, power_schedule):
        return jax.vmap(lambda eta: simulate_one(eta, power_schedule))(
            initial_eta_batch
        )

    time_grid = jnp.arange(num_steps + 1) * config.DT
    return ReducedStatisticalProblem(
        time_grid=time_grid,
        ground_truth_power=ground_truth_power(time_grid),
        get_temperature=get_temperature,
        simulate_one=simulate_one,
        simulate_batch=simulate_batch,
        num_steps=num_steps,
    )


def _pool_x(values, number_of_bins):
    length = values.shape[-1]
    indices = jnp.minimum(
        jnp.arange(length) * number_of_bins // length, number_of_bins - 1
    )
    membership = jax.nn.one_hot(indices, number_of_bins, dtype=values.dtype)
    return jnp.einsum("x,xb->b", values, membership) / (
        jnp.sum(membership, axis=0) + 1.0e-8
    )


def differentiable_melt_coverage(
    problem,
    power_schedule,
    roi,
    *,
    x_bins=16,
    stride=20,
    temperature_tau=20.0,
):
    """Soft union of melt occupancy over a static set of sampled times."""
    sample_count = (problem.num_steps + int(stride) - 1) // int(stride) + 1
    initial = jnp.zeros((config.NZ * config.NY * config.NX,), power_schedule.dtype)

    def accumulate(index, union):
        step = jnp.minimum(index * int(stride), problem.num_steps)
        temperature = problem.get_temperature(step, power_schedule)[:, 0]
        melted = jax.nn.sigmoid((temperature - config.T_MELT) / temperature_tau)
        return 1.0 - (1.0 - union) * (1.0 - melted)

    field = jax.lax.fori_loop(0, sample_count, accumulate, initial).reshape(
        config.NZ, config.NY, config.NX
    )
    z_start, z_stop, x_start, x_stop = roi
    cropped = field[z_start:z_stop, :, x_start:x_stop]
    profile = jnp.mean(cropped, axis=(0, 1))
    return MeltCoverage(
        by_x=_pool_x(profile, x_bins),
        total=jnp.mean(cropped),
        field=field,
    )


def hard_melt_roi(problem, power_schedule, *, stride=20, padding=config.ROI_PADDING):
    """Host-side static ROI construction used before tracing the design loss."""
    melted = onp.zeros((config.NZ, config.NY, config.NX), dtype=bool)
    evaluate = jax.jit(lambda step: problem.get_temperature(step, power_schedule)[:, 0])
    for step in range(0, problem.num_steps + 1, int(stride)):
        temperature = onp.asarray(evaluate(step)).reshape(config.NZ, config.NY, config.NX)
        melted |= temperature >= config.T_MELT
    occupied_z, occupied_x = onp.nonzero(onp.any(melted, axis=1))
    if occupied_z.size == 0:
        return (0, config.NZ, 0, config.NX), melted
    z_start = max(0, int(occupied_z.min()) - int(padding))
    z_stop = min(config.NZ, int(occupied_z.max()) + int(padding) + 1)
    x_start = max(0, int(occupied_x.min()) - int(padding))
    x_stop = min(config.NX, int(occupied_x.max()) + int(padding) + 1)
    minimum = max(16, config.CORRELATION_SIZE)
    if z_stop - z_start < minimum:
        missing = minimum - (z_stop - z_start)
        z_start = max(0, z_start - (missing + 1) // 2)
        z_stop = min(config.NZ, z_start + minimum)
        z_start = max(0, z_stop - minimum)
    if x_stop - x_start < minimum:
        missing = minimum - (x_stop - x_start)
        x_start = max(0, x_start - (missing + 1) // 2)
        x_stop = min(config.NX, x_start + minimum)
        x_start = max(0, x_stop - minimum)
    return (z_start, z_stop, x_start, x_stop), melted
