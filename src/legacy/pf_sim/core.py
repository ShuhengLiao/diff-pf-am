"""Shared forward assembly for phase-field experiments under ``src.pf_sim``."""
import time
from types import SimpleNamespace

import jax
import jax.numpy as np
import numpy as onp

from src.arguments import args
from src.checkpoint import remat_scan
from src.neper_mesh import neper_domain
from src.legacy.pf_sim.allen_cahn import initialization
from src.legacy.pf_sim.diff_nucleation import (
    DEFAULT_DIFF_NUCLEATION_CONFIG,
    make_diff_nucleation_noise,
    make_differentiable_nucleation_forward,
)
from src.legacy.pf_sim.nucleation import apply_nucleation


N_ATOM_REFERENCE_EFFECTIVE_SITE_PREFACTOR = 1.25e12
NUCLEATION_SOURCES = {
    "sigma_p": "0.385 J/m2 from Yang/Wang/Yan 2021 npj Computational Materials PF model; "
               "same value as c_pfor_am reference 0.385e-12 J/um2.",
    "Qd": "140 kJ/mol from related PF nucleation parameter table for SS316L/nanoparticle model; "
          "candidate value, not confirmed as IN718-specific.",
    "theta": "4 deg from related PF nucleation parameter table; marked tunable in that source.",
    "Lm": "1.7e9 J/m3 from IN718 latent heat 209 J/g and density 8.1 g/cm3 in Knapp et al. EBAM work; "
          "alternate IN718 latent heat candidate: 227000 J/kg.",
    "N_atom": "1.25e12 from local reference_codes/nc_params.yaml. That source labels N_atom as a "
              "liquid-solid-interface quantity [number/m2], while this inherited formula multiplies dx^3; "
              "use only as an empirical effective site prefactor, not a calibrated volume atom density.",
}


def sqrt_chunk(n_steps):
    return next((c for c in range(int(n_steps**0.5), 0, -1) if n_steps % c == 0), 1)


def set_case_args(case, num_grains, num_oris, length, width, height, dt, t_melt, t_ambient):
    args.case = case
    args.num_grains = int(num_grains)
    args.num_oris = int(num_oris)
    args.domain_length = float(length)
    args.domain_width = float(width)
    args.domain_height = float(height)
    args.dt = float(dt)
    args.T_melt = float(t_melt)
    args.T_ambient = float(t_ambient)
    args.dim = 3


def build_mesh(case, num_grains, length, width, height, nx, ny, nz, *, seed=1, regenerate=False, prepared=None):
    if prepared is not None:
        if len(prepared) == 3:
            poly, centroids, y0 = prepared
        else:
            poly, centroids, y0 = prepared[:3]
        return poly, onp.asarray(centroids), y0
    poly = neper_domain(case, num_grains, length, width, height, nx, ny, nz, seed=seed, regenerate=regenerate)
    centroids = onp.asarray(poly.mesh.cell_centers().points)
    y0 = initialization(poly)
    return poly, centroids, y0


def make_differentiable_forward(y0, get_T_step, rhs_with_T, n_steps, dt, chunk=None):
    chunk = sqrt_chunk(n_steps) if chunk is None else int(chunk)

    def simulate(inputs):
        def step(eta, k):
            T = get_T_step(k, inputs)
            return eta + dt * rhs_with_T(eta, T, inputs)

        return remat_scan(step, y0, int(n_steps), chunk)

    return simulate


def build_diff_nucleation_forward(
    y0,
    get_T_step,
    rhs_with_T,
    n_steps,
    dt,
    nc_args,
    num_oris,
    grid_shape,
    *,
    seed=0,
    chunk=None,
    config=None,
):
    """Build a fixed-noise differentiable nucleation simulation."""
    config = DEFAULT_DIFF_NUCLEATION_CONFIG if config is None else config
    noise = make_diff_nucleation_noise(seed, y0, num_oris, config)
    simulate = make_differentiable_nucleation_forward(
        y0=y0,
        get_T_step=get_T_step,
        rhs_with_T=rhs_with_T,
        n_steps=n_steps,
        dt=dt,
        nc_args=nc_args,
        num_oris=num_oris,
        grid_shape=grid_shape,
        noise=noise,
        chunk=chunk,
        config=config,
    )
    return simulate, noise, config


def make_nucleation_args(t_melt, dt, spacing_mm, overrides=None):
    dx_m = min(spacing_mm) * 1e-3
    nc_args = {
        "Tl": float(t_melt),
        "dt": float(dt),
        "dx": float(dx_m),
        "sigma_p": 0.385,
        "Qd": 140e3,
        "theta": 4.0,
        "Lm": 1.7e9,
        "N_atom": N_ATOM_REFERENCE_EFFECTIVE_SITE_PREFACTOR,
        "max_undercooling": 37.0,
    }
    if overrides:
        nc_args.update(overrides)
    return nc_args


def initial_nucleation_carry(y0, T_init, seed, t_melt):
    key0 = jax.random.PRNGKey(seed)
    T0 = np.reshape(T_init, (-1,))
    melted0 = T0 >= t_melt
    seed0 = np.zeros((y0.shape[0],), dtype=bool)
    nucleus0 = np.zeros((y0.shape[0],), dtype=bool)
    seed_step0 = -np.ones((y0.shape[0],), dtype=np.int32)
    nucleus_step0 = -np.ones((y0.shape[0],), dtype=np.int32)
    return y0, T0, key0, melted0, seed0, nucleus0, seed_step0, nucleus_step0


def make_nucleation_advance(get_T_step, rhs_with_T, inputs, dt, nc_args, num_oris, grid_shape,
                            enable_nucleation=True):
    def advance(carry, step):
        eta, T_prev, rng_key, melted_any, seed_any, nucleus_any, seed_step, nucleus_step = carry
        T_crt = np.reshape(get_T_step(step + 1, inputs), (-1,))
        eta_ac = eta + dt * rhs_with_T(eta, T_prev[:, None], inputs)
        if enable_nucleation:
            (eta_next, key_next, seed_mark, nucleus_mark, truncated_seed_mark, melted_next,
             seed_next, nucleus_next, Pn, candidate_mark) = apply_nucleation(
                eta_ac,
                T_prev,
                T_crt,
                rng_key,
                melted_any,
                seed_any,
                nucleus_any,
                nc_args,
                num_oris,
                grid_shape,
            )
        else:
            eta_next = eta_ac
            key_next = rng_key
            seed_mark = np.zeros_like(seed_any)
            nucleus_mark = np.zeros_like(nucleus_any)
            truncated_seed_mark = np.zeros_like(seed_any)
            melted_next = melted_any | (T_crt >= nc_args["Tl"])
            seed_next = seed_any
            nucleus_next = nucleus_any
            Pn = np.zeros_like(T_crt)
            candidate_mark = np.zeros_like(seed_any)

        seed_step_next = np.where(seed_mark, step + 1, seed_step)
        nucleus_step_next = np.where(nucleus_mark, step + 1, nucleus_step)
        candidate_count = np.sum(candidate_mark.astype(np.float32))
        seed_count = np.sum(seed_mark.astype(np.float32))
        nucleus_count = np.sum(nucleus_mark.astype(np.float32))
        truncated_seed_count = np.sum(truncated_seed_mark.astype(np.float32))
        pn_candidate = np.where(candidate_mark, Pn, 0.0)
        pn_mean = np.sum(pn_candidate) / np.maximum(candidate_count, 1.0)
        pn_min = np.where(candidate_count > 0.0, np.min(np.where(candidate_mark, Pn, 1.0)), 0.0)
        pn_max = np.where(candidate_count > 0.0, np.max(pn_candidate), 0.0)
        stats = (candidate_count, seed_count, nucleus_count, truncated_seed_count, pn_min, pn_max, pn_mean)
        carry_next = (
            eta_next, T_crt, key_next, melted_next, seed_next, nucleus_next, seed_step_next, nucleus_step_next,
        )
        return carry_next, stats, (seed_mark, nucleus_mark)

    return advance


def run_nucleation_forward(y0, get_T_step, rhs_with_T, inputs, n_steps, dt, nc_args, num_oris, grid_shape,
                           seed=0, enable_nucleation=True):
    T_init = get_T_step(0, inputs)
    carry0 = initial_nucleation_carry(y0, T_init, seed, nc_args["Tl"])
    advance = make_nucleation_advance(
        get_T_step, rhs_with_T, inputs, dt, nc_args, num_oris, grid_shape, enable_nucleation,
    )

    def one(carry, step):
        carry_next, stats, _ = advance(carry, step)
        return carry_next, stats

    @jax.jit
    def simulate():
        return jax.lax.scan(one, carry0, np.arange(int(n_steps)))

    start = time.time()
    (eta_f, T_f, _, melted_any, seed_any, nucleus_any, seed_step, nucleus_step), stats = simulate()
    eta_f.block_until_ready()
    elapsed = time.time() - start
    return SimpleNamespace(
        eta_final=eta_f,
        T_final=T_f,
        melted_any=melted_any,
        seed_any=seed_any,
        nucleus_any=nucleus_any,
        seed_step=seed_step,
        nucleus_step=nucleus_step,
        stats=stats,
        elapsed=elapsed,
        interval_records=[],
        pvd_path=None,
    )


def vtu_fields(eta, T, melted_any, seed_any, nucleus_any, seed_step, nucleus_step,
               seed_mark, nucleus_mark, seed_since_last_save, nucleus_since_last_save, dt):
    return {
        "T": T,
        "melted_any": melted_any,
        "nucleated_any": seed_any,
        "nucleated_step": seed_mark,
        "nucleated_since_last_save": seed_since_last_save,
        "nucleation_step": seed_step,
        "nucleation_time_us": np.where(
            seed_step >= 0,
            seed_step.astype(np.float32) * (dt * 1e6),
            -np.ones_like(T),
        ),
        "nucleus_any": nucleus_any,
        "nucleus_since_last_save": nucleus_since_last_save,
        "nucleus_step": nucleus_step,
        "nucleus_time_us": np.where(
            nucleus_step >= 0,
            nucleus_step.astype(np.float32) * (dt * 1e6),
            -np.ones_like(T),
        ),
        "eta_max": np.max(eta, axis=1),
        "ori_ind": np.argmax(eta, axis=1).astype(np.int32),
    }


def stat_summary(values):
    values = onp.asarray(values)
    return {
        "min": float(values.min()) if values.size else 0.0,
        "max": float(values.max()) if values.size else 0.0,
        "mean": float(values.mean()) if values.size else 0.0,
        "sum": float(values.sum()) if values.size else 0.0,
    }
