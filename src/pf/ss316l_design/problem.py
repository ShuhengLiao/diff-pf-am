"""Build the isolated SS316L single-track design problem."""
from pathlib import Path

import numpy as np

from src.neper_mesh import parse_tesr
from src.pf.allen_cahn import initialization
from src.pf.gaussian_nucleation.compact_sphere.bank import (
    build_compact_sphere_bank,
    summarize_compact_sphere_bank,
)
from src.pf.gaussian_nucleation.compact_sphere.config import (
    CompactSphereConfig,
    CompactSphereParameters,
)
from src.pf.gaussian_nucleation.compact_sphere.solver import (
    make_compact_sphere_simulator,
)
from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    build_compact_sphere_stencil,
)
from src.pf.gaussian_nucleation.config import (
    GaussianMaterialConfig,
    GaussianModelConfig,
    GaussianNucleationConfig,
)
from src.pf.ss316l_design.parameters import (
    DOMAIN_MM,
    DT_S,
    FULL_GRID_SHAPE_ZYX,
    GAUSSIAN_BANK_SEED,
    GAUSSIAN_FIXED,
    LASER_POWER_W,
    LIQUIDUS_TEMPERATURE_K,
    N_STEPS,
    NUM_ORIENTATIONS,
    PARENT_DENSITY_M3,
    REDUCED_GRID_SHAPE_ZYX,
    SCAN_VELOCITY_MM_PER_S,
    SIM_TO_REAL_CODE_EFFECTIVE,
    SOLIDUS_TEMPERATURE_K,
    SPHERE_FIXED,
    parameter_set,
)
from src.pf.ss316l_design.thermal import make_temperature_at_step


TESR_PATH = Path("data/neper/ex2_full/raster.tesr")


def _full_grain_ids():
    grid_xyz, grain_ids = parse_tesr(TESR_PATH)
    expected_xyz = tuple(reversed(FULL_GRID_SHAPE_ZYX))
    if tuple(grid_xyz) != expected_xyz:
        raise RuntimeError(
            f"{TESR_PATH} grid {grid_xyz} does not match {expected_xyz}"
        )
    return grain_ids.reshape(FULL_GRID_SHAPE_ZYX)


def _sample_indices(source_size, target_size):
    return np.minimum(
        (np.arange(target_size) + 0.5) * source_size // target_size,
        source_size - 1,
    ).astype(np.int32)


def _grain_and_orientation_fields(grid):
    full_grains = _full_grain_ids()
    if grid == "full":
        grain_grid = full_grains
    elif grid == "reduced":
        z = _sample_indices(full_grains.shape[0], REDUCED_GRID_SHAPE_ZYX[0])
        y = _sample_indices(full_grains.shape[1], REDUCED_GRID_SHAPE_ZYX[1])
        x = _sample_indices(full_grains.shape[2], REDUCED_GRID_SHAPE_ZYX[2])
        grain_grid = full_grains[np.ix_(z, y, x)]
    else:
        raise ValueError("grid must be 'full' or 'reduced'")
    rng = np.random.RandomState(0)
    grain_orientation = rng.randint(
        NUM_ORIENTATIONS, size=int(np.max(full_grains))
    )
    orientation_grid = grain_orientation[grain_grid - 1]
    return (
        grain_grid.reshape(-1).astype(np.int32),
        orientation_grid.reshape(-1).astype(np.int32),
    )


def _cell_centers(shape_zyx):
    nz, ny, nx = shape_zyx
    length, width, height = DOMAIN_MM
    hx, hy, hz = length / nx, width / ny, height / nz
    z, y, x = np.indices(shape_zyx)
    return np.stack(
        (
            (x.reshape(-1) + 0.5) * hx,
            (y.reshape(-1) + 0.5) * hy,
            (z.reshape(-1) + 0.5) * hz,
        ),
        axis=1,
    )


def _model_config(parameter_name, shape_zyx):
    values = parameter_set(parameter_name)["effective_ac"]
    length, width, height = DOMAIN_MM
    nz, ny, nx = shape_zyx
    return GaussianModelConfig(
        grid_shape=tuple(shape_zyx),
        spacing=(length / nx, width / ny, height / nz),
        dt=DT_S,
        num_orientations=NUM_ORIENTATIONS,
        material=GaussianMaterialConfig(
            L0=values["L0_mm3_per_J_s"],
            Qg=values["Qg_J_per_mol"],
            gas_const=values["gas_const_J_per_mol_K"],
            melting_temperature=LIQUIDUS_TEMPERATURE_K,
        ),
        nucleation=GaussianNucleationConfig(
            liquidus_temperature=LIQUIDUS_TEMPERATURE_K,
            solidus_temperature=SOLIDUS_TEMPERATURE_K,
            site_density_m3=PARENT_DENSITY_M3,
            mean_undercooling=GAUSSIAN_FIXED["mean_undercooling_K"],
            std_undercooling=GAUSSIAN_FIXED["std_undercooling_K"],
            activation_tau=SPHERE_FIXED["activation_tau_K"],
            tau_q=SPHERE_FIXED["q_tau"],
            q_arm_max=SPHERE_FIXED["q_arm_max"],
            q_nucleation_max=SPHERE_FIXED["q_nucleation_max"],
            q_capture_min=SPHERE_FIXED["q_capture_min"],
        ),
        anisotropy_epsilon=0.0,
    )


def _sphere_config(radius_um):
    return CompactSphereConfig(radius_um=float(radius_um), **SPHERE_FIXED)


def _physical_parameters(parameter_name):
    values = parameter_set(parameter_name)["effective_ac"]
    return CompactSphereParameters(
        m_g=values["m_g_J_per_mm3"],
        kappa_g=values["kappa_g_J_per_mm"],
        kinetic_scale=GAUSSIAN_FIXED["kinetic_scale"],
        mean_undercooling_K=GAUSSIAN_FIXED["mean_undercooling_K"],
        std_undercooling_K=GAUSSIAN_FIXED["std_undercooling_K"],
        anisotropy_epsilon=0.0,
    )


def _temperature_function(centroids):
    return make_temperature_at_step(centroids, SCAN_VELOCITY_MM_PER_S)


def build_phase1_case(parameter_name, density_m3, radius_um, grid="full"):
    """Build one fixed-grid SS316L compact-sphere problem."""
    if not 0.0 <= float(density_m3) <= PARENT_DENSITY_M3:
        raise ValueError("density_m3 must lie in [0, 1.5e14]")
    shape = FULL_GRID_SHAPE_ZYX if grid == "full" else REDUCED_GRID_SHAPE_ZYX
    if grid not in ("full", "reduced"):
        raise ValueError("grid must be 'full' or 'reduced'")
    grain_ids, orientations = _grain_and_orientation_fields(grid)
    centroids = _cell_centers(shape)
    config = _model_config(parameter_name, shape)
    sphere = _sphere_config(radius_um)
    parameters = _physical_parameters(parameter_name)
    initial_eta = initialization(orientations, NUM_ORIENTATIONS)
    bank = build_compact_sphere_bank(
        config,
        sphere,
        orientations,
        float(density_m3),
        GAUSSIAN_BANK_SEED,
        reference_proposal_density_m3=PARENT_DENSITY_M3,
    )
    stencil = build_compact_sphere_stencil(config, bank, sphere)
    temperature_at_step = _temperature_function(centroids)
    simulate = make_compact_sphere_simulator(
        temperature_at_step,
        N_STEPS,
        config,
        bank,
        sphere,
        chunk=50,
    )
    return {
        "parameter_name": parameter_name,
        "parameter_set": parameter_set(parameter_name),
        "grid": grid,
        "config": config,
        "sphere_config": sphere,
        "parameters": parameters,
        "grain_ids": grain_ids,
        "initial_orientation_indices": orientations,
        "initial_eta": initial_eta,
        "centroids": centroids,
        "bank": bank,
        "bank_summary": summarize_compact_sphere_bank(bank),
        "stencil": stencil,
        "temperature_at_step": temperature_at_step,
        "simulate": simulate,
        "n_steps": N_STEPS,
        "power_W": LASER_POWER_W,
        "scan_velocity_mm_per_s": SCAN_VELOCITY_MM_PER_S,
    }


def build_grid_case(
    power_W,
    scan_velocity_mm_per_s,
    bank_seed,
    density_m3=PARENT_DENSITY_M3,
    *,
    grid="full",
    radius_um=None,
    reference_density_m3=None,
):
    """Build one phase-two fixed-track SS316L grid-search problem."""
    from src.pf.ss316l_design.grid_config import (
        RADIUS_UM,
        laser_on_time_s,
        simulation_steps,
        simulation_time_s,
        thermal_integral_steps,
    )

    power_W = float(power_W)
    velocity = float(scan_velocity_mm_per_s)
    density = float(density_m3)
    reference_density = float(
        PARENT_DENSITY_M3
        if reference_density_m3 is None
        else reference_density_m3
    )
    if power_W <= 0.0:
        raise ValueError("power_W must be positive")
    if velocity <= 0.0:
        raise ValueError("scan_velocity_mm_per_s must be positive")
    if not 0.0 <= density <= reference_density:
        raise ValueError("density_m3 must lie in [0, reference_density_m3]")
    if grid not in ("full", "reduced"):
        raise ValueError("grid must be 'full' or 'reduced'")

    shape = FULL_GRID_SHAPE_ZYX if grid == "full" else REDUCED_GRID_SHAPE_ZYX
    grain_ids, orientations = _grain_and_orientation_fields(grid)
    centroids = _cell_centers(shape)
    config = _model_config(SIM_TO_REAL_CODE_EFFECTIVE, shape)
    sphere = _sphere_config(RADIUS_UM if radius_um is None else radius_um)
    parameters = _physical_parameters(SIM_TO_REAL_CODE_EFFECTIVE)
    initial_eta = initialization(orientations, NUM_ORIENTATIONS)
    bank = build_compact_sphere_bank(
        config,
        sphere,
        orientations,
        density,
        int(bank_seed),
        reference_proposal_density_m3=reference_density,
    )
    stencil = build_compact_sphere_stencil(config, bank, sphere)
    on_time = laser_on_time_s(velocity)
    integral_count = thermal_integral_steps(velocity)
    n_steps = simulation_steps(velocity)
    temperature_at_step = make_temperature_at_step(
        centroids,
        velocity,
        laser_on_time_s=on_time,
        integral_steps=integral_count,
    )
    simulate = make_compact_sphere_simulator(
        temperature_at_step,
        n_steps,
        config,
        bank,
        sphere,
        chunk=50,
    )
    return {
        "parameter_name": SIM_TO_REAL_CODE_EFFECTIVE,
        "parameter_set": parameter_set(SIM_TO_REAL_CODE_EFFECTIVE),
        "grid": grid,
        "config": config,
        "sphere_config": sphere,
        "parameters": parameters,
        "grain_ids": grain_ids,
        "initial_orientation_indices": orientations,
        "initial_eta": initial_eta,
        "centroids": centroids,
        "bank": bank,
        "bank_summary": summarize_compact_sphere_bank(bank),
        "stencil": stencil,
        "temperature_at_step": temperature_at_step,
        "simulate": simulate,
        "n_steps": n_steps,
        "power_W": power_W,
        "scan_velocity_mm_per_s": velocity,
        "laser_on_time_s": on_time,
        "thermal_integral_steps": integral_count,
        "simulation_time_s": simulation_time_s(velocity),
        "bank_seed": int(bank_seed),
        "reference_density_m3": reference_density,
    }
