"""AM-Bench Case 0 builder for compact-sphere nucleation."""
import numpy as np

from src.arguments import args
from src.neper_mesh import neper_domain
from src.pf.allen_cahn import initialization
from src.pf.gaussian_nucleation.ambbench_case0 import (
    CASE,
    DT,
    L,
    LIQUIDUS_TEMPERATURE,
    N_GRAINS,
    N_STEPS,
    NUM_ORIENTATIONS,
    NX,
    NY,
    NZ,
    POWER,
    SOLIDUS_TEMPERATURE,
    T_AMBIENT,
    THERMAL_PARAMETERS,
    TOTAL_TIME,
    VELOCITY,
)
from src.pf.gaussian_nucleation.bank import cell_volume_m3
from src.pf.gaussian_nucleation.compact_sphere.bank import (
    build_compact_sphere_bank,
    summarize_compact_sphere_bank,
)
from src.pf.gaussian_nucleation.compact_sphere.config import (
    CompactSphereConfig,
)
from src.pf.gaussian_nucleation.compact_sphere.solver import (
    make_compact_sphere_simulator,
)
from src.pf.gaussian_nucleation.compact_sphere.thermal import (
    make_gauss_legendre_temperature,
)
from src.pf.gaussian_nucleation.config import (
    GaussianMaterialConfig,
    GaussianModelConfig,
    GaussianNucleationConfig,
)


def configure_mesh_arguments(
    case=CASE,
    n_grains=N_GRAINS,
    domain_length_mm=L,
    domain_width_mm=L,
    domain_height_mm=L,
):
    args.case = case
    args.num_grains = n_grains
    args.num_oris = NUM_ORIENTATIONS
    args.domain_length = domain_length_mm
    args.domain_width = domain_width_mm
    args.domain_height = domain_height_mm
    args.dt = DT
    args.T_melt = SOLIDUS_TEMPERATURE
    args.T_ambient = T_AMBIENT
    args.dim = 3


def compact_sphere_case0_config(
    domain_length_mm=L,
    domain_width_mm=L,
    domain_height_mm=L,
    nx=NX,
    ny=NY,
    nz=NZ,
):
    return GaussianModelConfig(
        grid_shape=(nz, ny, nx),
        spacing=(
            domain_length_mm / nx,
            domain_width_mm / ny,
            domain_height_mm / nz,
        ),
        dt=DT,
        num_orientations=NUM_ORIENTATIONS,
        material=GaussianMaterialConfig(
            L0=3.5e12,
            Qg=1.4e5,
            gas_const=8.314,
            melting_temperature=SOLIDUS_TEMPERATURE,
        ),
        nucleation=GaussianNucleationConfig(
            liquidus_temperature=LIQUIDUS_TEMPERATURE,
            solidus_temperature=SOLIDUS_TEMPERATURE,
        ),
        anisotropy_epsilon=0.0,
    )


def build_compact_sphere_case0_problem(
    n_steps=N_STEPS,
    chunk=50,
    bank_seed=0,
    proposal_density_m3=7.0e13,
    sphere_config=CompactSphereConfig(),
    case=CASE,
    n_grains=N_GRAINS,
    domain_length_mm=L,
    domain_width_mm=L,
    domain_height_mm=L,
    nx=NX,
    ny=NY,
    nz=NZ,
    x_start_mm=-0.1,
    y_track_mm=None,
    regenerate_mesh=False,
):
    n_steps = int(n_steps)
    chunk = int(chunk)
    if n_steps <= 0 or chunk <= 0 or n_steps % chunk != 0:
        raise ValueError("positive chunk must divide n_steps")

    configure_mesh_arguments(
        case=case,
        n_grains=n_grains,
        domain_length_mm=domain_length_mm,
        domain_width_mm=domain_width_mm,
        domain_height_mm=domain_height_mm,
    )
    poly = neper_domain(
        case,
        n_grains,
        domain_length_mm,
        domain_width_mm,
        domain_height_mm,
        nx,
        ny,
        nz,
        seed=1,
        regenerate=regenerate_mesh,
    )
    centroids = np.asarray(poly.mesh.cell_centers().points)
    initial_orientation_indices = np.asarray(
        poly.mesh.cell_data["ori_inds"], dtype=np.int32
    )
    initial_eta = initialization(
        initial_orientation_indices, NUM_ORIENTATIONS
    )
    temperature_model = make_gauss_legendre_temperature(
        centroids,
        POWER,
        VELOCITY,
        alpha=3.2,
        rho=8.19e-6,
        cp=435.0,
        total_time=TOTAL_TIME,
        t_off=TOTAL_TIME,
        dt=DT,
        z_surface=domain_height_mm,
        quadrature_order=32,
        y_track=(
            domain_width_mm / 2.0
            if y_track_mm is None
            else y_track_mm
        ),
        x_start=x_start_mm,
        ambient_temperature=T_AMBIENT,
    )

    def temperature_at_step(step, thermal_parameters):
        efficiency, phi1, phi2 = thermal_parameters
        return temperature_model(step * DT, efficiency, phi1, phi2)

    model_config = compact_sphere_case0_config(
        domain_length_mm=domain_length_mm,
        domain_width_mm=domain_width_mm,
        domain_height_mm=domain_height_mm,
        nx=nx,
        ny=ny,
        nz=nz,
    )
    bank = build_compact_sphere_bank(
        model_config,
        sphere_config,
        initial_orientation_indices,
        proposal_density_m3,
        bank_seed,
    )
    simulate = make_compact_sphere_simulator(
        temperature_at_step,
        n_steps,
        model_config,
        bank,
        sphere_config,
        chunk=chunk,
    )
    return {
        "poly": poly,
        "centroids": centroids,
        "initial_orientation_indices": initial_orientation_indices,
        "initial_eta": initial_eta,
        "thermal_parameters": THERMAL_PARAMETERS,
        "temperature_at_step": temperature_at_step,
        "simulate": simulate,
        "config": model_config,
        "sphere_config": sphere_config,
        "bank": bank,
        "bank_summary": summarize_compact_sphere_bank(bank),
        "cell_volume_m3": cell_volume_m3(model_config),
        "melt_pool_mask": (
            np.load("data/ambench/melt_pool/exp0.npy").astype(np.float32)
            if (nz, ny, nx) == (NZ, NY, NX)
            else None
        ),
        "n_steps": n_steps,
        "chunk": chunk,
    }
