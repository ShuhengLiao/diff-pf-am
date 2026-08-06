"""Build the AM-Bench case-0 problem on the shared phase-field solver."""
import numpy as onp

from src.allen_cahn import make_get_T
from src.arguments import args
from src.neper_mesh import neper_domain
from src.pf.allen_cahn import initialization
from src.pf.config import MaterialConfig, ModelConfig, NucleationConfig
from src.pf.solver import make_simulator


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
MELTING_TEMPERATURE = SOLIDUS_TEMPERATURE
T_AMBIENT = 300.0
CASE = "full1"


def configure_mesh_arguments(dt=DT):
    args.case = CASE
    args.num_grains = N_GRAINS
    args.num_oris = NUM_ORIENTATIONS
    args.domain_length = L
    args.domain_width = L
    args.domain_height = L
    args.dt = float(dt)
    args.T_melt = SOLIDUS_TEMPERATURE
    args.T_ambient = T_AMBIENT
    args.dim = 3


def model_config(dt=DT):
    return ModelConfig(
        grid_shape=(NZ, NY, NX),
        spacing=(L / NX, L / NY, L / NZ),
        dt=float(dt),
        num_orientations=NUM_ORIENTATIONS,
        material=MaterialConfig(
            L0=3.5e12,
            Qg=1.4e5,
            gas_const=8.314,
            melting_temperature=SOLIDUS_TEMPERATURE,
        ),
        nucleation=NucleationConfig(
            liquidus_temperature=LIQUIDUS_TEMPERATURE,
        ),
        anisotropy_epsilon=1.0,
    )


def build_case0_problem(
    n_steps=N_STEPS,
    chunk=75,
    *,
    dt=DT,
    total_time=TOTAL_TIME,
):
    n_steps = int(n_steps)
    chunk = int(chunk)
    dt = float(dt)
    total_time = float(total_time)
    if n_steps <= 0 or chunk <= 0 or dt <= 0.0 or total_time <= 0.0:
        raise ValueError("n_steps, chunk, dt, and total_time must be positive")
    if n_steps % chunk != 0:
        raise ValueError(f"n_steps {n_steps} must be divisible by chunk {chunk}")

    configure_mesh_arguments(dt)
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
        total_time=total_time,
        t_off=total_time,
        dt=dt,
        integral_steps=50,
        z_surface=L,
        T0=T_AMBIENT,
    )

    def temperature_at_step(step, thermal_parameters):
        efficiency, phi1, phi2 = thermal_parameters
        return temperature_model(step * dt, efficiency, phi1, phi2)

    config = model_config(dt)
    simulate = make_simulator(
        temperature_at_step, n_steps=n_steps, config=config, chunk=chunk
    )
    return {
        "poly": poly,
        "centroids": centroids,
        "initial_eta": initial_eta,
        "thermal_parameters": THERMAL_PARAMETERS,
        "temperature_at_step": temperature_at_step,
        "simulate": simulate,
        "config": config,
        "melt_pool_mask": onp.load("data/ambench/melt_pool/exp0.npy").astype(onp.float32),
        "n_steps": n_steps,
        "chunk": chunk,
        "total_time": total_time,
    }
