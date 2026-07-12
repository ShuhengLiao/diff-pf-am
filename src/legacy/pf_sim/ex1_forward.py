"""AM-Bench phase-field calibration forward built on ``src.pf_sim.core``."""
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
from types import SimpleNamespace

import jax.numpy as np
import numpy as onp

from src.legacy.pf_sim import core
from src.legacy.pf_sim.allen_cahn import make_get_T as ac_make_get_T
from src.legacy.pf_sim.allen_cahn import make_rhs as ac_make_rhs


L = 0.2
Nx = Ny = Nz = 100
N_GRAINS = 64000
NUM_ORIS = 30
DEFAULT_NX = DEFAULT_NY = DEFAULT_NZ = 100
DEFAULT_N_GRAINS = 64000
DEFAULT_NUM_ORIS = 30
DT = 2e-7
TOTAL_TIME = 1.5e-3
T_OFF = 1.5e-3
T_MELT = 1533.
RHO, CP, ALPHA = 8.19e-6, 435., 3.2
QG, L0, GAS = 1.4e5, 3.5e12, 8.314
M_G_BASE, KAPPA_G_BASE = 2.4e-4, 2.77e-9
INTEGRAL_STEPS = 50
THERMAL = (0.5125790, 0.2331401, 0.7133917)
CASE = "full1"
CASES = {0: (285., 960.), 1: (285., 1200.), 2: (285., 800.), 3: (325., 960.), 4: (245., 960.)}
T0 = 300.


def _set_params(num_grains=N_GRAINS, num_oris=NUM_ORIS, length=L):
    core.set_case_args(CASE, num_grains, num_oris, length, length, length, DT, T_MELT, T0)


def _configure_grid(grid_shape=None, num_oris=None):
    global Nx, Ny, Nz, NUM_ORIS, N_GRAINS
    if grid_shape is None:
        Nx, Ny, Nz = DEFAULT_NX, DEFAULT_NY, DEFAULT_NZ
        N_GRAINS = DEFAULT_N_GRAINS
    else:
        Nz, Ny, Nx = [int(v) for v in grid_shape]
        N_GRAINS = int(Nx * Ny * Nz)
    NUM_ORIS = DEFAULT_NUM_ORIS if num_oris is None else int(num_oris)


def build_ex1_forward(
    case_index=0,
    n_steps=None,
    chunk=75,
    regenerate=False,
    prepared=None,
    grid_shape=None,
    num_oris=None,
    nucleation_overrides=None,
    diff_nucleation_seed=0,
    diff_nucleation_config=None,
):
    """Build the AM-Bench calibration forward.

    ``simulate(params)`` preserves the existing calibration input convention:
    ``params = [m_g_scale, kappa_g_scale, eff, phi1, phi2]``.
    """
    _configure_grid(grid_shape, num_oris)
    _set_params(N_GRAINS, NUM_ORIS, L)
    n_steps = int(round(TOTAL_TIME / DT)) if n_steps is None else int(n_steps)
    P, V = CASES[int(case_index)]
    poly, centroids, y0 = core.build_mesh(
        CASE,
        N_GRAINS,
        L,
        L,
        L,
        Nx,
        Ny,
        Nz,
        seed=1,
        regenerate=regenerate,
        prepared=prepared,
    )
    gt = ac_make_get_T(
        centroids,
        P,
        V,
        alpha=ALPHA,
        rho=RHO,
        cp=CP,
        total_time=TOTAL_TIME,
        t_off=T_OFF,
        dt=DT,
        integral_steps=INTEGRAL_STEPS,
        z_surface=L,
        T0=T0,
    )
    ac_rhs = ac_make_rhs(
        (Nz, Ny, Nx, NUM_ORIS),
        (L / Nx, L / Ny, L / Nz),
        L0=L0,
        Qg=QG,
        gas_const=GAS,
        T_melt=T_MELT,
    )

    def get_T_step(step, params):
        return gt(step * DT, params[2], params[3], params[4])

    def rhs_with_T(eta, T, params):
        return ac_rhs(eta, T, M_G_BASE * params[0], KAPPA_G_BASE * params[1])

    simulate = core.make_differentiable_forward(y0, get_T_step, rhs_with_T, n_steps, DT, chunk)
    nc_args = core.make_nucleation_args(
        T_MELT,
        DT,
        (L / Nx, L / Ny, L / Nz),
        nucleation_overrides,
    )
    simulate_diff_nucleation, diff_nucleation_noise, diff_nucleation_config = (
        core.build_diff_nucleation_forward(
            y0,
            get_T_step,
            rhs_with_T,
            n_steps,
            DT,
            nc_args,
            NUM_ORIS,
            (Nz, Ny, Nx),
            seed=diff_nucleation_seed,
            chunk=chunk,
            config=diff_nucleation_config,
        )
    )

    def run_nucleation(params, seed=0, enable_nucleation=True):
        return core.run_nucleation_forward(
            y0,
            get_T_step,
            rhs_with_T,
            np.asarray(params),
            n_steps,
            DT,
            nc_args,
            NUM_ORIS,
            (Nz, Ny, Nx),
            seed=seed,
            enable_nucleation=enable_nucleation,
        )

    return SimpleNamespace(
        case="ex1",
        case_index=int(case_index),
        poly=poly,
        centroids=centroids,
        y0=y0,
        simulate=simulate,
        simulate_diff_nucleation=simulate_diff_nucleation,
        diff_nucleation_noise=diff_nucleation_noise,
        diff_nucleation_config=diff_nucleation_config,
        run_nucleation=run_nucleation,
        get_T_step=get_T_step,
        rhs_with_T=rhs_with_T,
        nc_args=nc_args,
        n_steps=n_steps,
        dt=DT,
        grid_shape=(Nz, Ny, Nx),
        num_oris=NUM_ORIS,
        spacing=(L / Nx, L / Ny, L / Nz),
        thermal=THERMAL,
    )


def main():
    parser = argparse.ArgumentParser(description="Run the pf_sim AM-Bench calibration forward.")
    parser.add_argument("--case-index", type=int, default=0, choices=sorted(CASES))
    parser.add_argument("--n-steps", type=int, default=1)
    parser.add_argument("--chunk", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--nucleation", action="store_true")
    parser.add_argument("--out-dir", default="data/local_results/pf_sim/ex1_forward")
    ns = parser.parse_args()

    forward = build_ex1_forward(ns.case_index, n_steps=ns.n_steps, chunk=ns.chunk)
    params = np.asarray([1., 1., *THERMAL])
    os.makedirs(os.path.join(ns.out_dir, "numpy"), exist_ok=True)
    if ns.nucleation:
        result = forward.run_nucleation(params, seed=ns.seed)
        eta = result.eta_final
        print(
            f"ex1 forward with nucleation: cells={eta.shape[0]} steps={ns.n_steps} "
            f"seeds={int(onp.asarray(result.seed_any).sum())}"
        )
    else:
        eta = forward.simulate(params)
        eta.block_until_ready()
        print(f"ex1 forward: cells={eta.shape[0]} steps={ns.n_steps}")
    onp.save(os.path.join(ns.out_dir, "numpy", "eta_final.npy"), onp.asarray(eta))


if __name__ == "__main__":
    main()
