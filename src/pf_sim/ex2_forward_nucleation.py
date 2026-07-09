"""Example-2-style forward run with stochastic nucleation in the new pf_sim stack."""
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import json
import time
import numpy as onp
import jax
import jax.numpy as np

from src.arguments import args
from src.neper_mesh import neper_domain
from src.pf_sim.allen_cahn import initialization, make_rhs as ac_make_rhs, make_get_T as ac_make_get_T
from src.pf_sim.nucleation import apply_nucleation

# ---- domain / process settings copied from src.ex2_design ----
L, W, H = 0.6, 0.2, 0.1
Nx, Ny, Nz = 300, 100, 50
N_GRAINS = 12000
NUM_ORIS = 20
DT = 2e-7
TOTAL_TIME = 7e-4
T_OFF = 5e-4
N_STEPS = int(round(TOTAL_TIME / DT))
VEL = 1000.
X_START = 0.05
AXES = (0.05, 0.05, 0.07)
POWER_FRACTION = 0.4
ALPHA, RHO, CP = 5.2, 8.08e-6, 770.
T_MELT, L0, QG, GAS = 1723., 3.5e12, 1.4e5, 8.3
M_G, KAPPA_G = 2.4e-4, 2.77e-9
INTEGRAL_STEPS = 50
P_MIN, P_MAX = 100., 300.
T0 = 300.
YA1, YB1, YA2, YB2 = 10., 1., 18., 5.

SCALES = {
    "full": (300, 100, 50, 12000),
    "reduced": (100, 34, 16, 4000),
}

# Candidate nucleation constants. N_atom is deliberately named as a TODO because
# the reference code did not include the complete material nc_args dictionary.
N_ATOM_TODO_FROM_FULL_CONFIG = 8.3e28
NUCLEATION_SOURCES = {
    "sigma_p": "0.385 J/m2 from Yang/Wang/Yan 2021 npj Computational Materials PF model; "
               "same value as c_pfor_am reference 0.385e-12 J/um2.",
    "Qd": "140 kJ/mol from related PF nucleation parameter table for SS316L/nanoparticle model; "
          "candidate value, not confirmed as IN718-specific.",
    "theta": "4 deg from related PF nucleation parameter table; marked tunable in that source.",
    "Lm": "1.7e9 J/m3 from IN718 latent heat 209 J/g and density 8.1 g/cm3 in Knapp et al. EBAM work; "
          "alternate IN718 latent heat candidate: 227000 J/kg.",
    "N_atom": "TODO: placeholder effective atomic/nucleation-site density. Replace from colleague's full nc_args "
              "or confirm whether this parameter means atom density or effective site density.",
}


def set_params():
    args.case = "ex2"
    args.num_oris = NUM_ORIS
    args.num_grains = N_GRAINS
    args.domain_length, args.domain_width, args.domain_height = L, W, H
    args.dt = DT
    args.T_melt = T_MELT
    args.T_ambient = T0
    args.dim = 3


def y_shape(x):
    return 0.25 * np.sin(YA1 * x + YB1) + 0.2 * np.sin(YA2 * x + YB2) + 0.5


def P_ground_truth(t_grid):
    return P_MIN + (P_MAX - P_MIN) * y_shape(t_grid / T_OFF)


def make_thermal(centroids):
    gt = ac_make_get_T(
        centroids,
        P_MAX,
        VEL,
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
        T0=T0,
        axes=AXES,
    )
    return lambda n, P_sched: gt(n * DT, POWER_FRACTION, 0., 0., P_sched)


def make_rhs():
    ac_rhs = ac_make_rhs((Nz, Ny, Nx, NUM_ORIS), (L / Nx, W / Ny, H / Nz),
                         L0=L0, Qg=QG, gas_const=GAS, T_melt=T_MELT)
    return lambda eta, T: ac_rhs(eta, T, M_G, KAPPA_G)


def make_nucleation_args():
    dx_m = min(L / Nx, W / Ny, H / Nz) * 1e-3
    return {
        "Tl": T_MELT,
        "dt": DT,
        "dx": dx_m,
        "sigma_p": 0.385,
        "Qd": 140e3,
        "theta": 4.0,
        "Lm": 1.7e9,
        "N_atom": N_ATOM_TODO_FROM_FULL_CONFIG,
        "max_undercooling": 37.0,
    }


def build(scale):
    global Nx, Ny, Nz, N_GRAINS
    Nx, Ny, Nz, N_GRAINS = SCALES[scale]
    set_params()
    poly = neper_domain(f"ex2_{scale}", N_GRAINS, L, W, H, Nx, Ny, Nz, seed=1, regenerate=False)
    centroids = onp.array(poly.mesh.cell_centers().points)
    y0 = initialization(poly)
    return poly, centroids, y0, make_thermal(centroids), make_rhs()


def _stat_summary(values):
    values = onp.asarray(values)
    return {
        "min": float(values.min()) if values.size else 0.0,
        "max": float(values.max()) if values.size else 0.0,
        "mean": float(values.mean()) if values.size else 0.0,
        "sum": float(values.sum()) if values.size else 0.0,
    }


def run_forward(scale="reduced", seed=0, n_steps=None):
    n_steps = N_STEPS if n_steps is None else int(n_steps)
    poly, centroids, y0, get_T_p, rhs = build(scale)
    t_grid = np.arange(n_steps + 1) * DT
    P_gt = P_ground_truth(t_grid)
    nc_args = make_nucleation_args()
    key0 = jax.random.PRNGKey(seed)
    T_init = get_T_p(0, P_gt)[:, 0]
    melted0 = T_init >= T_MELT
    nucleated0 = np.zeros((y0.shape[0],), dtype=bool)

    def one(carry, step):
        eta, T_prev, rng_key, melted_any, nucleated_any = carry
        T_crt = get_T_p(step + 1, P_gt)[:, 0]
        eta_ac = eta + DT * rhs(eta, T_prev[:, None])
        eta_next, key_next, nc_mark, melted_next, nucleated_next, Pn, candidate_mark = apply_nucleation(
            eta_ac,
            T_prev,
            T_crt,
            rng_key,
            melted_any,
            nucleated_any,
            nc_args,
            NUM_ORIS,
        )
        candidate_count = np.sum(candidate_mark.astype(np.float32))
        nc_count = np.sum(nc_mark.astype(np.float32))
        pn_candidate = np.where(candidate_mark, Pn, 0.0)
        pn_mean = np.sum(pn_candidate) / np.maximum(candidate_count, 1.0)
        pn_min = np.where(candidate_count > 0.0, np.min(np.where(candidate_mark, Pn, 1.0)), 0.0)
        pn_max = np.where(candidate_count > 0.0, np.max(pn_candidate), 0.0)
        stats = (candidate_count, nc_count, pn_min, pn_max, pn_mean)
        return (eta_next, T_crt, key_next, melted_next, nucleated_next), stats

    @jax.jit
    def simulate():
        return jax.lax.scan(one, (y0, T_init, key0, melted0, nucleated0), np.arange(n_steps))

    print(
        f"pf_sim nucleation forward: scale={scale} cells={y0.shape[0]} "
        f"({Nx}x{Ny}x{Nz}), steps={n_steps}, seed={seed}"
    )
    start = time.time()
    (eta_f, _, _, melted_any, nucleated_any), stats = simulate()
    eta_f.block_until_ready()
    elapsed = time.time() - start
    print(f"forward complete: {elapsed:.1f}s, total_nucleated={int(onp.asarray(nucleated_any).sum())}")
    return poly, y0, eta_f, melted_any, nucleated_any, P_gt, t_grid, stats, nc_args, elapsed


def render(poly, y0, eta_f, nucleated_any, P_gt, t_grid, scale, report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs("data/figures", exist_ok=True)
    rgb_z = onp.array(poly.unique_oris_rgb[2])
    tag = "pf_sim_ex2_nucleation"

    def top(eta):
        return rgb_z[onp.argmax(onp.asarray(eta), 1).reshape(Nz, Ny, Nx)[Nz - 1]]

    def yz(eta, ix):
        return rgb_z[onp.argmax(onp.asarray(eta), 1).reshape(Nz, Ny, Nx)[:, :, ix]]

    nc_grid = onp.asarray(nucleated_any).reshape(Nz, Ny, Nx)
    fig, ax = plt.subplots(3, 1, figsize=(12, 6.0))
    panels = [
        (top(y0), "initial grains (top surface)", None),
        (top(eta_f), "final with nucleation (top surface)", None),
        (nc_grid[Nz - 1], "nucleated cells on top surface", "magma"),
    ]
    for a, (img, title, cmap) in zip(ax, panels):
        a.imshow(img, origin="lower", aspect="auto", cmap=cmap)
        a.set_title(title)
        a.set_ylabel("y")
    ax[-1].set_xlabel(f"x (scan direction, {L} mm)")
    fig.suptitle(f"pf_sim ex2 nucleation {scale}: total nucleated={report['total_nucleated']}")
    fig.tight_layout()
    fig.savefig(f"data/figures/{tag}_microstructure_top.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.2))
    ixm = Nx // 2
    panels = [
        (yz(y0, ixm), "initial", None),
        (yz(eta_f, ixm), "final with nucleation", None),
        (nc_grid[:, :, ixm], "nucleated cells", "magma"),
    ]
    for a, (img, title, cmap) in zip(ax, panels):
        a.imshow(img, origin="lower", aspect="auto", cmap=cmap)
        a.set_title(title)
        a.set_xlabel("y")
        a.set_ylabel("z")
    fig.suptitle(f"Transverse y-z section at mid-track (x={ixm})")
    fig.tight_layout()
    fig.savefig(f"data/figures/{tag}_microstructure_yz.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(onp.asarray(t_grid) * 1e3, onp.asarray(P_gt), "k-", lw=2)
    ax.set_xlabel("time (ms)")
    ax.set_ylabel("laser power (W)")
    ax.set_title("Ground-truth power schedule")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"data/figures/{tag}_power.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def make_report(scale, seed, n_steps, stats, nc_args, elapsed, melted_any, nucleated_any):
    candidate_counts, nc_counts, pn_min, pn_max, pn_mean = [onp.asarray(x) for x in stats]
    report = {
        "scale": scale,
        "seed": int(seed),
        "steps": int(n_steps),
        "elapsed_seconds": float(elapsed),
        "total_melted": int(onp.asarray(melted_any).sum()),
        "total_nucleated": int(onp.asarray(nucleated_any).sum()),
        "nucleated_subset_of_melted": bool(onp.all(onp.asarray(nucleated_any) <= onp.asarray(melted_any))),
        "candidate_count": _stat_summary(candidate_counts),
        "nucleation_count_per_step": _stat_summary(nc_counts),
        "Pn_candidate_min": _stat_summary(pn_min),
        "Pn_candidate_max": _stat_summary(pn_max),
        "Pn_candidate_mean": _stat_summary(pn_mean),
        "nc_args": {k: float(v) for k, v in nc_args.items()},
        "constant_sources": NUCLEATION_SOURCES,
        "notes": [
            "Forward-only stochastic single-cell nucleation.",
            "N_atom is a placeholder and must be replaced with the colleague-provided full nc_args.",
            "Existing src/allen_cahn.py and ex1/ex2 scripts are intentionally untouched.",
        ],
    }
    return report


def main():
    parser = argparse.ArgumentParser(description="Run pf_sim ex2 forward with stochastic nucleation.")
    parser.add_argument("scale", nargs="?", choices=sorted(SCALES), default="reduced")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-steps", type=int, default=None, help="Optional short-run smoke-test step count.")
    ns = parser.parse_args()
    out = run_forward(ns.scale, ns.seed, ns.n_steps)
    poly, y0, eta_f, melted_any, nucleated_any, P_gt, t_grid, stats, nc_args, elapsed = out
    n_steps = N_STEPS if ns.n_steps is None else ns.n_steps
    report = make_report(ns.scale, ns.seed, n_steps, stats, nc_args, elapsed, melted_any, nucleated_any)
    render(poly, y0, eta_f, nucleated_any, P_gt, t_grid, ns.scale, report)
    report_path = "data/figures/pf_sim_ex2_nucleation_report.json"
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"saved data/figures/pf_sim_ex2_nucleation_* and {report_path}")


if __name__ == "__main__":
    main()
