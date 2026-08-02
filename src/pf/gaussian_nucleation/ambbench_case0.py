"""Build AM-Bench case 0 with the independent Gaussian nucleation solver."""
import numpy as onp

from src.allen_cahn import make_get_T
from src.arguments import args
from src.neper_mesh import neper_domain
from src.pf.allen_cahn import initialization
from src.pf.gaussian_nucleation.bank import (
    build_gaussian_bank,
    summarize_gaussian_bank,
)
from src.pf.gaussian_nucleation.config import (
    GaussianMaterialConfig,
    GaussianModelConfig,
    GaussianNucleationConfig,
)
from src.pf.gaussian_nucleation.solver import make_gaussian_simulator


L = 0.2
NX = NY = NZ = 100
NUM_ORIENTATIONS = 30
N_GRAINS = 64000
DT = 2e-7
TOTAL_TIME = 1.5e-3
N_STEPS = 7500
POWER = 285.0
VELOCITY = 960.0
THERMAL_PARAMETERS = (0.5125790, 0.2331401, 0.7133917)
SOLIDUS_TEMPERATURE = 1533.0
LIQUIDUS_TEMPERATURE = 1609.0
T_AMBIENT = 300.0
CASE = "full1"


def configure_mesh_arguments():
    args.case = CASE
    args.num_grains = N_GRAINS
    args.num_oris = NUM_ORIENTATIONS
    args.domain_length = L
    args.domain_width = L
    args.domain_height = L
    args.dt = DT
    args.T_melt = SOLIDUS_TEMPERATURE
    args.T_ambient = T_AMBIENT
    args.dim = 3


def gaussian_case0_config():
    return GaussianModelConfig(
        grid_shape=(NZ, NY, NX),
        spacing=(L / NX, L / NY, L / NZ),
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
        anisotropy_epsilon=1.0,
    )


def build_gaussian_case0_problem(
    n_steps=N_STEPS,
    chunk=75,
    bank_seed=0,
    implantation="single_cell",
    diffuse_sphere_config=None,
):
    n_steps = int(n_steps)
    chunk = int(chunk)
    if n_steps <= 0 or chunk <= 0:
        raise ValueError("n_steps and chunk must be positive")
    if n_steps % chunk != 0:
        raise ValueError(f"n_steps {n_steps} must be divisible by chunk {chunk}")

    configure_mesh_arguments()
    poly = neper_domain(
        CASE, N_GRAINS, L, L, L, NX, NY, NZ, seed=1, regenerate=False
    )
    centroids = onp.asarray(poly.mesh.cell_centers().points)
    initial_eta = initialization(
        poly.mesh.cell_data["ori_inds"], NUM_ORIENTATIONS
    )
    temperature_model = make_get_T(
        centroids,
        POWER,
        VELOCITY,
        alpha=3.2,
        rho=8.19e-6,
        cp=435.0,
        total_time=TOTAL_TIME,
        t_off=TOTAL_TIME,
        dt=DT,
        integral_steps=50,
        z_surface=L,
        T0=T_AMBIENT,
    )

    def temperature_at_step(step, thermal_parameters):
        efficiency, phi1, phi2 = thermal_parameters
        return temperature_model(step * DT, efficiency, phi1, phi2)

    config = gaussian_case0_config()
    bank = build_gaussian_bank(config, bank_seed)
    simulate = make_gaussian_simulator(
        temperature_at_step,
        n_steps=n_steps,
        config=config,
        bank=bank,
        implantation=implantation,
        chunk=chunk,
        diffuse_sphere_config=diffuse_sphere_config,
    )
    return {
        "poly": poly,
        "centroids": centroids,
        "initial_eta": initial_eta,
        "thermal_parameters": THERMAL_PARAMETERS,
        "temperature_at_step": temperature_at_step,
        "simulate": simulate,
        "config": config,
        "bank": bank,
        "bank_summary": summarize_gaussian_bank(bank, config),
        "implantation": implantation,
        "diffuse_sphere_config": diffuse_sphere_config,
        "melt_pool_mask": onp.load(
            "data/ambench/melt_pool/exp0.npy"
        ).astype(onp.float32),
        "n_steps": n_steps,
        "chunk": chunk,
    }
