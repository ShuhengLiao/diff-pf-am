"""Generic Example-2 forward phase-field driver for extensible mechanisms."""
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import json
import time
import numpy as onp
import jax
import jax.numpy as np
import meshio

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

# The local reference configuration uses this value in the same nucleation
# formula. Its units are not self-consistent with the inherited dx**3 factor,
# so it is treated as an effective site prefactor rather than atom density.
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


def make_thermal(centroids, total_time=TOTAL_TIME):
    gt = ac_make_get_T(
        centroids,
        P_MAX,
        VEL,
        alpha=ALPHA,
        rho=RHO,
        cp=CP,
        total_time=total_time,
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
        "N_atom": N_ATOM_REFERENCE_EFFECTIVE_SITE_PREFACTOR,
        "max_undercooling": 37.0,
    }


def build(scale):
    global Nx, Ny, Nz, N_GRAINS
    Nx, Ny, Nz, N_GRAINS = SCALES[scale]
    set_params()
    poly = neper_domain(f"ex2_{scale}", N_GRAINS, L, W, H, Nx, Ny, Nz, seed=1, regenerate=False)
    centroids = onp.array(poly.mesh.cell_centers().points)
    y0 = initialization(poly)
    return poly, centroids, y0, make_rhs()


def _stat_summary(values):
    values = onp.asarray(values)
    return {
        "min": float(values.min()) if values.size else 0.0,
        "max": float(values.max()) if values.size else 0.0,
        "mean": float(values.mean()) if values.size else 0.0,
        "sum": float(values.sum()) if values.size else 0.0,
    }


def structured_hex_mesh(nx, ny, nz, length, width, height):
    xs = onp.linspace(0.0, length, nx + 1)
    ys = onp.linspace(0.0, width, ny + 1)
    zs = onp.linspace(0.0, height, nz + 1)
    points = onp.array([[x, y, z] for z in zs for y in ys for x in xs], dtype=onp.float64)

    def node(i, j, k):
        return i + (nx + 1) * (j + (ny + 1) * k)

    hexes = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                hexes.append([
                    node(i, j, k),
                    node(i + 1, j, k),
                    node(i + 1, j + 1, k),
                    node(i, j + 1, k),
                    node(i, j, k + 1),
                    node(i + 1, j, k + 1),
                    node(i + 1, j + 1, k + 1),
                    node(i, j + 1, k + 1),
                ])
    return points, onp.asarray(hexes, dtype=onp.int64)


def write_vtu(out_dir, step, t, points, hexes, fields, colors, include_eta_components=False, eta=None):
    os.makedirs(out_dir, exist_ok=True)
    ori_ind = onp.asarray(fields["ori_ind"], dtype=onp.int32)
    cell_data = {
        "T": [onp.asarray(fields["T"], dtype=onp.float32)],
        "melted_any": [onp.asarray(fields["melted_any"], dtype=onp.uint8)],
        "nucleated_any": [onp.asarray(fields["nucleated_any"], dtype=onp.uint8)],
        "nucleated_step": [onp.asarray(fields["nucleated_step"], dtype=onp.uint8)],
        "nucleated_since_last_save": [onp.asarray(fields["nucleated_since_last_save"], dtype=onp.uint8)],
        "nucleation_step": [onp.asarray(fields["nucleation_step"], dtype=onp.int32)],
        "nucleation_time_us": [onp.asarray(fields["nucleation_time_us"], dtype=onp.float32)],
        "nucleus_any": [onp.asarray(fields["nucleus_any"], dtype=onp.uint8)],
        "nucleus_since_last_save": [onp.asarray(fields["nucleus_since_last_save"], dtype=onp.uint8)],
        "nucleus_step": [onp.asarray(fields["nucleus_step"], dtype=onp.int32)],
        "nucleus_time_us": [onp.asarray(fields["nucleus_time_us"], dtype=onp.float32)],
        "eta_max": [onp.asarray(fields["eta_max"], dtype=onp.float32)],
        "ori_ind": [ori_ind],
        "ipf_z": [(onp.clip(colors[ori_ind], 0.0, 1.0) * 255).astype(onp.uint8)],
    }
    if include_eta_components:
        eta_np = onp.asarray(eta)
        for i in range(eta_np.shape[1]):
            cell_data[f"eta_{i}"] = [eta_np[:, i].astype(onp.float32)]

    path = os.path.join(out_dir, f"pf_sim_ex2_nucleation_{step:05d}.vtu")
    meshio.write_points_cells(path, points, [("hexahedron", hexes)], cell_data=cell_data)
    return path, t


def write_pvd(out_dir, entries):
    path = os.path.join(out_dir, "pf_sim_ex2_nucleation.pvd")
    with open(path, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0"?>\n')
        f.write('<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">\n')
        f.write("  <Collection>\n")
        for file_path, t in entries:
            name = os.path.basename(file_path)
            f.write(f'    <DataSet timestep="{t:.9e}" group="" part="0" file="{name}"/>\n')
        f.write("  </Collection>\n")
        f.write("</VTKFile>\n")
    return path


def run_forward(scale="reduced", seed=0, n_steps=None, save_vtu=False, vtu_every=1,
                vtu_dir=None, include_eta_components=False, enable_nucleation=True, prepared=None):
    n_steps = N_STEPS if n_steps is None else int(n_steps)
    if prepared is None:
        poly, centroids, y0, rhs = build(scale)
    else:
        poly, centroids, y0, rhs = prepared
    total_time = n_steps * DT
    get_T_p = make_thermal(centroids, total_time=total_time)
    t_grid = np.arange(n_steps + 1) * DT
    P_gt = P_ground_truth(t_grid)
    nc_args = make_nucleation_args()
    key0 = jax.random.PRNGKey(seed)
    T_init = get_T_p(0, P_gt)[:, 0]
    melted0 = T_init >= T_MELT
    seed0 = np.zeros((y0.shape[0],), dtype=bool)
    nucleus0 = np.zeros((y0.shape[0],), dtype=bool)
    seed_step0 = -np.ones((y0.shape[0],), dtype=np.int32)
    nucleus_step0 = -np.ones((y0.shape[0],), dtype=np.int32)

    def advance(carry, step):
        eta, T_prev, rng_key, melted_any, seed_any, nucleus_any, seed_step, nucleus_step = carry
        T_crt = get_T_p(step + 1, P_gt)[:, 0]
        eta_ac = eta + DT * rhs(eta, T_prev[:, None])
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
                NUM_ORIS,
                (Nz, Ny, Nx),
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
        return (
            eta_next, T_crt, key_next, melted_next, seed_next, nucleus_next, seed_step_next, nucleus_step_next,
        ), stats, (seed_mark, nucleus_mark)

    def one(carry, step):
        carry_next, stats, _ = advance(carry, step)
        return carry_next, stats

    def one_with_mark(carry, step):
        carry_next, stats, marks = advance(carry, step)
        return carry_next, (stats, marks)

    def vtu_fields(eta, T, melted_any, seed_any, nucleus_any, seed_step, nucleus_step,
                   seed_mark, nucleus_mark, seed_since_last_save, nucleus_since_last_save):
        return {
            "T": T,
            "melted_any": melted_any,
            "nucleated_any": seed_any,
            "nucleated_step": seed_mark,
            "nucleated_since_last_save": seed_since_last_save,
            "nucleation_step": seed_step,
            "nucleation_time_us": np.where(
                seed_step >= 0,
                seed_step.astype(np.float32) * (DT * 1e6),
                -np.ones_like(T),
            ),
            "nucleus_any": nucleus_any,
            "nucleus_since_last_save": nucleus_since_last_save,
            "nucleus_step": nucleus_step,
            "nucleus_time_us": np.where(
                nucleus_step >= 0,
                nucleus_step.astype(np.float32) * (DT * 1e6),
                -np.ones_like(T),
            ),
            "eta_max": np.max(eta, axis=1),
            "ori_ind": np.argmax(eta, axis=1).astype(np.int32),
        }

    step_jit = jax.jit(one_with_mark)
    vtu_fields_jit = jax.jit(vtu_fields)

    @jax.jit
    def simulate():
        return jax.lax.scan(
            one,
            (y0, T_init, key0, melted0, seed0, nucleus0, seed_step0, nucleus_step0),
            np.arange(n_steps),
        )

    print(
        f"pf_sim ex2 forward: scale={scale} cells={y0.shape[0]} "
        f"({Nx}x{Ny}x{Nz}), steps={n_steps}, seed={seed}"
    )
    start = time.time()
    pvd_path = None
    if save_vtu:
        if vtu_every <= 0:
            raise ValueError("--vtu-every must be positive")
        out_dir = vtu_dir or f"data/vtu/pf_sim_ex2_nucleation_{scale}_seed{seed}_steps{n_steps}"
        points, hexes = structured_hex_mesh(Nx, Ny, Nz, L, W, H)
        colors = onp.asarray(poly.unique_oris_rgb[2])
        entries = []
        stats_lists = [[] for _ in range(7)]
        carry = (y0, T_init, key0, melted0, seed0, nucleus0, seed_step0, nucleus_step0)
        interval_records = []

        empty_seed = np.zeros_like(seed0)
        empty_nucleus = np.zeros_like(nucleus0)
        fields0 = vtu_fields_jit(
            y0, T_init, melted0, seed0, nucleus0, seed_step0, nucleus_step0,
            empty_seed, empty_nucleus, empty_seed, empty_nucleus,
        )
        entries.append(write_vtu(out_dir, 0, 0.0, points, hexes, fields0, colors,
                                 include_eta_components, y0 if include_eta_components else None))
        interval_records.append({
            "step_start": 0,
            "step_end": 0,
            "time_start_us": 0.0,
            "time_end_us": 0.0,
            "nucleated_in_interval": 0,
            "nucleated_cumulative": 0,
            "nucleus_cells_in_interval": 0,
            "nucleus_cells_cumulative": 0,
        })
        seed_since_last_save = empty_seed
        nucleus_since_last_save = empty_nucleus
        last_save_step = 0

        for step in range(n_steps):
            carry, (step_stats, (seed_mark, nucleus_mark)) = step_jit(carry, np.asarray(step))
            seed_since_last_save = seed_since_last_save | seed_mark
            nucleus_since_last_save = nucleus_since_last_save | nucleus_mark
            for i, value in enumerate(step_stats):
                stats_lists[i].append(float(onp.asarray(value)))
            if (step + 1) % vtu_every == 0 or (step + 1) == n_steps:
                (eta_now, T_now, _, melted_now, seed_now, nucleus_now,
                 seed_step_now, nucleus_step_now) = carry
                fields = vtu_fields_jit(
                    eta_now,
                    T_now,
                    melted_now,
                    seed_now,
                    nucleus_now,
                    seed_step_now,
                    nucleus_step_now,
                    seed_mark,
                    nucleus_mark,
                    seed_since_last_save,
                    nucleus_since_last_save,
                )
                entries.append(write_vtu(out_dir, step + 1, (step + 1) * DT, points, hexes, fields, colors,
                                         include_eta_components,
                                         eta_now if include_eta_components else None))
                interval_records.append({
                    "step_start": int(last_save_step + 1),
                    "step_end": int(step + 1),
                    "time_start_us": float((last_save_step + 1) * DT * 1e6),
                    "time_end_us": float((step + 1) * DT * 1e6),
                    "nucleated_in_interval": int(onp.asarray(seed_since_last_save).sum()),
                    "nucleated_cumulative": int(onp.asarray(seed_now).sum()),
                    "nucleus_cells_in_interval": int(onp.asarray(nucleus_since_last_save).sum()),
                    "nucleus_cells_cumulative": int(onp.asarray(nucleus_now).sum()),
                })
                seed_since_last_save = empty_seed
                nucleus_since_last_save = empty_nucleus
                last_save_step = step + 1

        eta_f, _, _, melted_any, seed_any, nucleus_any, seed_step, nucleus_step = carry
        eta_f.block_until_ready()
        pvd_path = write_pvd(out_dir, entries)
        stats = tuple(onp.asarray(x, dtype=onp.float32) for x in stats_lists)
    else:
        (eta_f, _, _, melted_any, seed_any, nucleus_any, seed_step, nucleus_step), stats = simulate()
        eta_f.block_until_ready()
        interval_records = []
    elapsed = time.time() - start
    print(
        f"forward complete: {elapsed:.1f}s, seeds={int(onp.asarray(seed_any).sum())}, "
        f"nucleus_cells={int(onp.asarray(nucleus_any).sum())}"
    )
    if pvd_path is not None:
        print(f"saved VTU time series: {pvd_path}")
    return (
        poly,
        y0,
        eta_f,
        melted_any,
        seed_any,
        nucleus_any,
        seed_step,
        nucleus_step,
        P_gt,
        t_grid,
        stats,
        nc_args,
        elapsed,
        pvd_path,
        interval_records,
    )


def render(poly, y0, eta_f, seed_any, nucleus_any, seed_step, nucleus_step,
           P_gt, t_grid, scale, report, figure_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(figure_dir, exist_ok=True)
    rgb_z = onp.array(poly.unique_oris_rgb[2])
    tag = "pf_sim_ex2_nucleation"

    def top(eta):
        return rgb_z[onp.argmax(onp.asarray(eta), 1).reshape(Nz, Ny, Nx)[Nz - 1]]

    def yz(eta, ix):
        return rgb_z[onp.argmax(onp.asarray(eta), 1).reshape(Nz, Ny, Nx)[:, :, ix]]

    seed_grid = onp.asarray(seed_any).reshape(Nz, Ny, Nx)
    nucleus_grid = onp.asarray(nucleus_any).reshape(Nz, Ny, Nx)
    fig, ax = plt.subplots(4, 1, figsize=(12, 7.6))
    panels = [
        (top(y0), "initial grains (top surface)", None),
        (top(eta_f), "final with nucleation (top surface)", None),
        (seed_grid[Nz - 1], "nucleation seed centers (top surface)", "magma"),
        (nucleus_grid[Nz - 1], "expanded nucleus cells (top surface)", "magma"),
    ]
    for a, (img, title, cmap) in zip(ax, panels):
        a.imshow(img, origin="lower", aspect="auto", cmap=cmap)
        a.set_title(title)
        a.set_ylabel("y")
    ax[-1].set_xlabel(f"x (scan direction, {L} mm)")
    fig.suptitle(f"pf_sim ex2 nucleation {scale}: seeds={report['total_seed_events']}, "
                 f"nucleus cells={report['total_nucleus_cells']}")
    fig.tight_layout()
    fig.savefig(os.path.join(figure_dir, f"{tag}_microstructure_top.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(1, 4, figsize=(16, 3.2))
    ixm = Nx // 2
    panels = [
        (yz(y0, ixm), "initial", None),
        (yz(eta_f, ixm), "final with nucleation", None),
        (seed_grid[:, :, ixm], "seed centers", "magma"),
        (nucleus_grid[:, :, ixm], "expanded nucleus cells", "magma"),
    ]
    for a, (img, title, cmap) in zip(ax, panels):
        a.imshow(img, origin="lower", aspect="auto", cmap=cmap)
        a.set_title(title)
        a.set_xlabel("y")
        a.set_ylabel("z")
    fig.suptitle(f"Transverse y-z section at mid-track (x={ixm})")
    fig.tight_layout()
    fig.savefig(os.path.join(figure_dir, f"{tag}_microstructure_yz.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)

    seed_time_us = onp.asarray(seed_step).reshape(Nz, Ny, Nx).astype(onp.float32) * (DT * 1e6)
    nucleus_time_us = onp.asarray(nucleus_step).reshape(Nz, Ny, Nx).astype(onp.float32) * (DT * 1e6)
    seed_time_us[seed_time_us < 0.0] = onp.nan
    nucleus_time_us[nucleus_time_us < 0.0] = onp.nan
    fig, ax = plt.subplots(2, 2, figsize=(11, 6.0), constrained_layout=True)
    images = [
        ax[0, 0].imshow(seed_time_us[Nz - 1], origin="lower", aspect="auto", cmap="viridis"),
        ax[0, 1].imshow(seed_time_us[:, :, Nx // 2], origin="lower", aspect="auto", cmap="viridis"),
        ax[1, 0].imshow(nucleus_time_us[Nz - 1], origin="lower", aspect="auto", cmap="viridis"),
        ax[1, 1].imshow(nucleus_time_us[:, :, Nx // 2], origin="lower", aspect="auto", cmap="viridis"),
    ]
    titles = [
        "seed time, top surface", f"seed time, y-z at x={Nx // 2}",
        "nucleus-cell time, top surface", f"nucleus-cell time, y-z at x={Nx // 2}",
    ]
    for axis, title in zip(ax.flat, titles):
        axis.set_title(title)
        axis.set_xlabel("x" if axis in (ax[0, 0], ax[1, 0]) else "y")
        axis.set_ylabel("y" if axis in (ax[0, 0], ax[1, 0]) else "z")
    fig.colorbar(images[-1], ax=ax, label="first assignment time (us)")
    fig.savefig(os.path.join(figure_dir, f"{tag}_first_nucleation_time.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(onp.asarray(t_grid) * 1e3, onp.asarray(P_gt), "k-", lw=2)
    ax.set_xlabel("time (ms)")
    ax.set_ylabel("laser power (W)")
    ax.set_title("Ground-truth power schedule")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(figure_dir, f"{tag}_power.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)


def make_report(scale, seed, n_steps, stats, nc_args, elapsed, melted_any, seed_any, nucleus_any,
                seed_step, nucleus_step, interval_records, vtu_pvd_path=None, enable_nucleation=True):
    candidate_counts, seed_counts, nucleus_counts, truncated_seed_counts, pn_min, pn_max, pn_mean = [
        onp.asarray(x) for x in stats
    ]
    seed_steps = onp.asarray(seed_step)
    seed_steps = seed_steps[seed_steps >= 0]
    first_step = int(seed_steps.min()) if seed_steps.size else None
    last_step = int(seed_steps.max()) if seed_steps.size else None
    total_seeds = int(onp.asarray(seed_any).sum())
    total_nucleus_cells = int(onp.asarray(nucleus_any).sum())
    report = {
        "scale": scale,
        "seed": int(seed),
        "nucleation_enabled": bool(enable_nucleation),
        "steps": int(n_steps),
        "total_time_seconds": float(n_steps * DT),
        "dt_seconds": float(DT),
        "elapsed_seconds": float(elapsed),
        "total_melted": int(onp.asarray(melted_any).sum()),
        "total_nucleated": total_seeds,
        "total_seed_events": total_seeds,
        "total_nucleus_cells": total_nucleus_cells,
        "mean_nucleus_cells_per_seed": float(total_nucleus_cells / total_seeds) if total_seeds else 0.0,
        "truncated_seed_count": int(truncated_seed_counts.sum()),
        "nucleated_subset_of_melted": bool(onp.all(onp.asarray(seed_any) <= onp.asarray(melted_any))),
        "seed_subset_of_melted": bool(onp.all(onp.asarray(seed_any) <= onp.asarray(melted_any))),
        "nucleus_subset_of_melted": bool(onp.all(onp.asarray(nucleus_any) <= onp.asarray(melted_any))),
        "first_nucleation_step": first_step,
        "last_nucleation_step": last_step,
        "first_nucleation_time_us": None if first_step is None else float(first_step * DT * 1e6),
        "last_nucleation_time_us": None if last_step is None else float(last_step * DT * 1e6),
        "nucleation_intervals": interval_records,
        "vtu_pvd_path": vtu_pvd_path,
        "candidate_count": _stat_summary(candidate_counts),
        "nucleation_count_per_step": _stat_summary(seed_counts),
        "nucleus_cell_count_per_step": _stat_summary(nucleus_counts),
        "truncated_seed_count_per_step": _stat_summary(truncated_seed_counts),
        "Pn_candidate_min": _stat_summary(pn_min),
        "Pn_candidate_max": _stat_summary(pn_max),
        "Pn_candidate_mean": _stat_summary(pn_mean),
        "nc_args": {k: float(v) for k, v in nc_args.items()},
        "constant_sources": NUCLEATION_SOURCES,
        "notes": [
            "Forward-only stochastic radius-one (7-cell) nucleus assignment.",
            "Legacy nucleated_* VTU fields record seed centers. New nucleus_* fields record expanded cells.",
            "N_atom=1.25e12 is the local reference value used as an empirical effective site prefactor; "
            "its dimensional consistency with the inherited dx^3 formula is unresolved.",
            "Existing src/allen_cahn.py and ex1/ex2 scripts are intentionally untouched.",
        ],
    }
    return report


def _orientation_ids(eta):
    return onp.argmax(onp.asarray(eta), axis=1).astype(onp.int32)


def make_comparison_report(baseline, nucleation_run):
    (_, y0_base, eta_base, melted_base, _, nucleus_base, _, _, P_base, _, _, _, _, _, _) = baseline
    (_, y0_nuc, eta_nuc, melted_nuc, seed_nuc, nucleus_nuc, _, _, P_nuc, _, _, _, _, _, _) = nucleation_run
    initial_base = _orientation_ids(y0_base)
    initial_nuc = _orientation_ids(y0_nuc)
    final_base = _orientation_ids(eta_base)
    final_nuc = _orientation_ids(eta_nuc)
    melted = onp.asarray(melted_nuc, dtype=bool)
    seeds = onp.asarray(seed_nuc, dtype=bool)
    nucleus = onp.asarray(nucleus_nuc, dtype=bool)
    final_difference = final_base != final_nuc
    eta_l2 = onp.linalg.norm(onp.asarray(eta_base) - onp.asarray(eta_nuc), axis=1)

    def count_and_fraction(mask, region):
        count = int(onp.asarray(mask & region).sum())
        total = int(onp.asarray(region).sum())
        return {"count": count, "fraction": float(count / total) if total else 0.0}

    return {
        "same_initial_microstructure": bool(onp.array_equal(initial_base, initial_nuc)),
        "same_power_schedule": bool(onp.array_equal(onp.asarray(P_base), onp.asarray(P_nuc))),
        "same_melt_history": bool(onp.array_equal(onp.asarray(melted_base), melted)),
        "total_cells": int(final_base.size),
        "melted_cells": int(melted.sum()),
        "seed_events": int(seeds.sum()),
        "nucleus_cells": int(nucleus.sum()),
        "baseline_final_orientation_changed_from_initial": count_and_fraction(final_base != initial_base, onp.ones_like(melted)),
        "nucleation_final_orientation_changed_from_initial": count_and_fraction(final_nuc != initial_nuc, onp.ones_like(melted)),
        "final_orientation_difference_nucleation_vs_baseline": {
            "whole_domain": count_and_fraction(final_difference, onp.ones_like(melted)),
            "melted_region": count_and_fraction(final_difference, melted),
            "seed_region": count_and_fraction(final_difference, seeds),
            "nucleus_region": count_and_fraction(final_difference, nucleus),
        },
        "eta_l2_difference": {
            "mean_whole_domain": float(eta_l2.mean()),
            "mean_melted_region": float(eta_l2[melted].mean()) if melted.any() else 0.0,
            "mean_seed_region": float(eta_l2[seeds].mean()) if seeds.any() else 0.0,
            "mean_nucleus_region": float(eta_l2[nucleus].mean()) if nucleus.any() else 0.0,
        },
        "notes": [
            "Both runs reuse the same prepared mesh, initial eta, power schedule, and thermal history.",
            "The orientation metrics use the 20-component argmax orientation label; they are not a grain-size metric.",
        ],
    }


def render_comparison(poly, baseline, nucleation_run, figure_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(figure_dir, exist_ok=True)
    (_, _, eta_base, _, _, _, _, _, _, _, _, _, _, _, _) = baseline
    (_, _, eta_nuc, _, seed_any, nucleus_any, _, _, _, _, _, _, _, _, _) = nucleation_run
    rgb_z = onp.array(poly.unique_oris_rgb[2])
    base_ids = _orientation_ids(eta_base).reshape(Nz, Ny, Nx)
    nuc_ids = _orientation_ids(eta_nuc).reshape(Nz, Ny, Nx)
    changed = base_ids != nuc_ids
    seeds = onp.asarray(seed_any).reshape(Nz, Ny, Nx)
    nucleus = onp.asarray(nucleus_any).reshape(Nz, Ny, Nx)
    ixm = Nx // 2

    fig, ax = plt.subplots(2, 5, figsize=(18, 6), constrained_layout=True)
    top_panels = [
        (rgb_z[base_ids[Nz - 1]], "baseline: no nucleation", None),
        (rgb_z[nuc_ids[Nz - 1]], "with nucleation", None),
        (changed[Nz - 1], "final orientation differs", "magma"),
        (seeds[Nz - 1], "seed centers", "magma"),
        (nucleus[Nz - 1], "nucleus cells", "magma"),
    ]
    yz_panels = [
        (rgb_z[base_ids[:, :, ixm]], "baseline: no nucleation", None),
        (rgb_z[nuc_ids[:, :, ixm]], "with nucleation", None),
        (changed[:, :, ixm], "final orientation differs", "magma"),
        (seeds[:, :, ixm], "seed centers", "magma"),
        (nucleus[:, :, ixm], "nucleus cells", "magma"),
    ]
    for row_index, (row, panels) in enumerate(zip(ax, [top_panels, yz_panels])):
        for axis, (image, title, cmap) in zip(row, panels):
            axis.imshow(image, origin="lower", aspect="auto", cmap=cmap)
            axis.set_title(title)
            axis.set_xlabel("x" if row_index == 0 else "y")
            axis.set_ylabel("y" if row_index == 0 else "z")
    fig.suptitle(f"Ex2 comparison: no nucleation vs stochastic nucleation (y-z at x={ixm})")
    fig.savefig(os.path.join(figure_dir, "pf_sim_ex2_nucleation_comparison.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Run the extensible pf_sim Example-2 forward model.")
    parser.add_argument("scale", nargs="?", choices=sorted(SCALES), default="reduced")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-steps", type=int, default=None, help="Optional short-run smoke-test step count.")
    parser.add_argument("--save-vtu", action="store_true", help="Write a VTU time series plus PVD index.")
    parser.add_argument("--vtu-every", type=int, default=1, help="Write one VTU every N steps when --save-vtu is set.")
    parser.add_argument("--vtu-dir", default=None, help="Optional output directory for VTU files.")
    parser.add_argument("--out-dir", default=None,
                        help="Result root: writes figures/, reports/, and (unless --vtu-dir is set) vtu/ below it.")
    parser.add_argument("--compare-baseline", action="store_true",
                        help="Run an identical no-nucleation baseline and write comparison report/figure.")
    parser.add_argument(
        "--include-eta-components",
        action="store_true",
        help="Also write eta_0...eta_N cell arrays. This is much larger than ori_ind/eta_max output.",
    )
    ns = parser.parse_args()
    n_steps = N_STEPS if ns.n_steps is None else ns.n_steps
    figure_dir = os.path.join(ns.out_dir, "figures") if ns.out_dir else "data/figures"
    report_dir = os.path.join(ns.out_dir, "reports") if ns.out_dir else "data/figures"
    vtu_dir = ns.vtu_dir
    if vtu_dir is None and ns.out_dir is not None and ns.save_vtu:
        vtu_dir = os.path.join(ns.out_dir, "vtu", "with_nucleation")

    prepared = build(ns.scale) if ns.compare_baseline else None
    out = run_forward(
        ns.scale,
        ns.seed,
        ns.n_steps,
        save_vtu=ns.save_vtu,
        vtu_every=ns.vtu_every,
        vtu_dir=vtu_dir,
        include_eta_components=ns.include_eta_components,
        prepared=prepared,
    )
    (poly, y0, eta_f, melted_any, seed_any, nucleus_any, seed_step, nucleus_step, P_gt, t_grid,
     stats, nc_args, elapsed, pvd_path, interval_records) = out
    report = make_report(
        ns.scale, ns.seed, n_steps, stats, nc_args, elapsed, melted_any, seed_any, nucleus_any,
        seed_step, nucleus_step, interval_records, pvd_path,
    )
    render(poly, y0, eta_f, seed_any, nucleus_any, seed_step, nucleus_step,
           P_gt, t_grid, ns.scale, report, figure_dir)
    os.makedirs(report_dir, exist_ok=True)
    report_path = os.path.join(report_dir, "pf_sim_ex2_nucleation_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"saved nucleation figures in {figure_dir} and report {report_path}")

    if ns.compare_baseline:
        baseline = run_forward(
            ns.scale,
            ns.seed,
            ns.n_steps,
            enable_nucleation=False,
            prepared=prepared,
        )
        baseline_report = make_report(
            ns.scale, ns.seed, n_steps, baseline[10], baseline[11], baseline[12], baseline[3], baseline[4],
            baseline[5], baseline[6], baseline[7], baseline[14], baseline[13], enable_nucleation=False,
        )
        comparison_report = make_comparison_report(baseline, out)
        baseline_path = os.path.join(report_dir, "pf_sim_ex2_baseline_report.json")
        comparison_path = os.path.join(report_dir, "pf_sim_ex2_nucleation_comparison_report.json")
        with open(baseline_path, "w") as f:
            json.dump(baseline_report, f, indent=2)
        with open(comparison_path, "w") as f:
            json.dump(comparison_report, f, indent=2)
        render_comparison(poly, baseline, out, figure_dir)
        print(f"saved baseline report {baseline_path} and comparison report {comparison_path}")


if __name__ == "__main__":
    main()
