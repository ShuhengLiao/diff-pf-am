'''
Minimal 3D Yang-style forward model.

This is an isolated demo of a Goldak-temperature-driven two-field model:
    T -> phi_T drives evolved zeta -> zeta couples to eta.

Run from the repository root:
    python -m src.forward.yang_minimal_3d --steps 800 --save-every 40
'''
import argparse
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as np
import meshio
import numpy as onp

from src.allen_cahn import initialization, make_get_T
from src.arguments import args
from src.neper_mesh import neper_domain


DT = 2.0e-7
DEFAULT_STEPS = 800

T_MELT, T0 = 1723.0, 300.0
ALPHA, RHO, CP = 5.2, 8.08e-6, 770.0
POWER, VEL, POWER_FRACTION = 300.0, 1000.0, 0.05
T_OFF = 1.0e-4
X_START = -0.02
AXES = (0.025, 0.025, 0.035)
INTEGRAL_STEPS = 24

L0, QG, GAS = 3.5e12, 1.4e5, 8.3
M_G, KAPPA_G = 2.4e-4, 2.77e-9

# New zeta equation parameters. These are stable demo values on the physical 2 um grid.
L_P = 1.0e4
W_P = 1.0
LAMBDA_T = 5.0
KAPPA_P = 2.0e-5
BETA_T = 100.0

CASE = "yang_minimal_3d"
OUT_DIR = "data/vtu/yang_minimal_3d"

SCALES = {
    "coarse": {
        "shape": (64, 32, 16),
        "size": (0.128, 0.064, 0.032),
        "num_grains": 512,
        "num_oris": 16,
        "case": "yang_minimal_3d",
        "out": "data/vtu/yang_minimal_3d",
        "steps": 800,
        "save_every": 40,
        "power_fraction": 0.05,
        "t_off": 1.0e-4,
        "x_start": -0.02,
        "axes": (0.025, 0.025, 0.035),
        "integral_steps": 24,
    },
    "full": {
        "shape": (300, 100, 50),
        "size": (0.6, 0.2, 0.1),
        "num_grains": 12000,
        "num_oris": 20,
        "case": "yang_minimal_3d_full",
        "out": "data/vtu/yang_minimal_3d_full",
        "steps": 3500,
        "save_every": 250,
        "power_fraction": 0.4,
        "t_off": 5.0e-4,
        "x_start": 0.05,
        "axes": (0.05, 0.05, 0.07),
        "integral_steps": 50,
    },
}

NX, NY, NZ = SCALES["coarse"]["shape"]
LENGTH, WIDTH, HEIGHT = SCALES["coarse"]["size"]
NUM_GRAINS, NUM_ORIS = SCALES["coarse"]["num_grains"], SCALES["coarse"]["num_oris"]


def configure_args(cfg):
    args.case = cfg["case"]
    args.num_grains = cfg["num_grains"]
    args.num_oris = cfg["num_oris"]
    args.domain_length, args.domain_width, args.domain_height = cfg["size"]
    args.dt = DT
    args.T_melt = T_MELT
    args.T_ambient = T0
    args.dim = 3


def solid_pref_from_T(T):
    return 0.5 * (1.0 - np.tanh(BETA_T * (T / T_MELT - 1.0)))


def laplace_scalar(u, shape, h):
    nz, ny, nx = shape
    hx, hy, hz = h
    a = u.reshape(nz, ny, nx)
    axm = np.concatenate((a[:, :, :1], a[:, :, :-1]), axis=2)
    axp = np.concatenate((a[:, :, 1:], a[:, :, -1:]), axis=2)
    aym = np.concatenate((a[:, :1, :], a[:, :-1, :]), axis=1)
    ayp = np.concatenate((a[:, 1:, :], a[:, -1:, :]), axis=1)
    azm = np.concatenate((a[:1, :, :], a[:-1, :, :]), axis=0)
    azp = np.concatenate((a[1:, :, :], a[-1:, :, :]), axis=0)
    lap = ((axp - 2.0 * a + axm) / hx**2
           + (ayp - 2.0 * a + aym) / hy**2
           + (azp - 2.0 * a + azm) / hz**2)
    return lap.reshape(-1)


def laplace_eta(eta, shape, h):
    nz, ny, nx, num_oris = shape
    hx, hy, hz = h
    e = eta.reshape(nz, ny, nx, num_oris)
    exm = np.concatenate((e[:, :, :1, :], e[:, :, :-1, :]), axis=2)
    exp = np.concatenate((e[:, :, 1:, :], e[:, :, -1:, :]), axis=2)
    eym = np.concatenate((e[:, :1, :, :], e[:, :-1, :, :]), axis=1)
    eyp = np.concatenate((e[:, 1:, :, :], e[:, -1:, :, :]), axis=1)
    ezm = np.concatenate((e[:1, :, :, :], e[:-1, :, :, :]), axis=0)
    ezp = np.concatenate((e[1:, :, :, :], e[-1:, :, :, :]), axis=0)
    lap = ((exp - 2.0 * e + exm) / hx**2
           + (eyp - 2.0 * e + eym) / hy**2
           + (ezp - 2.0 * e + ezm) / hz**2)
    return lap.reshape(-1, num_oris)


def rhs(zeta, eta, T, grid_shape, h):
    phi_T = solid_pref_from_T(T)
    eta_sum2 = np.sum(eta**2, axis=1)

    df_dzeta = (
        W_P * 2.0 * zeta * (1.0 - zeta) * (1.0 - 2.0 * zeta)
        + LAMBDA_T * (zeta - phi_T)
        + 2.0 * M_G * (zeta - 1.0) * eta_sum2
    )
    dzeta_dt = -L_P * (df_dzeta - KAPPA_P * laplace_scalar(zeta, grid_shape, h))

    eta2 = eta**2
    eta_sum2_col = eta_sum2[:, None]
    df_deta = M_G * (
        eta**3
        - eta
        + 4.0 * eta * (eta_sum2_col - eta2)
        + 2.0 * (1.0 - zeta)[:, None]**2 * eta
    )
    Lg = L0 * np.exp(-QG / (np.maximum(T, 1.0) * GAS))
    deta_dt = -Lg[:, None] * (df_deta - KAPPA_G * laplace_eta(eta, (*grid_shape, eta.shape[1]), h))
    return dzeta_dt, deta_dt


def hexahedral_mesh(nx, ny, nz, length, width, height):
    xs = onp.linspace(0.0, length, nx + 1)
    ys = onp.linspace(0.0, width, ny + 1)
    zs = onp.linspace(0.0, height, nz + 1)
    points = onp.array([[x, y, z] for z in zs for y in ys for x in xs], dtype=onp.float64)

    def pid(i, j, k):
        return k * (ny + 1) * (nx + 1) + j * (nx + 1) + i

    cells = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                cells.append([
                    pid(i, j, k),
                    pid(i + 1, j, k),
                    pid(i + 1, j + 1, k),
                    pid(i, j + 1, k),
                    pid(i, j, k + 1),
                    pid(i + 1, j, k + 1),
                    pid(i + 1, j + 1, k + 1),
                    pid(i, j + 1, k + 1),
                ])
    return points, onp.array(cells, dtype=onp.int64)


def write_vtu(out_dir, step, t, points, hexes, zeta, eta, T, phi_T, colors):
    zeta_np = onp.asarray(zeta)
    eta_np = onp.asarray(eta)
    T_np = onp.asarray(T)
    phi_np = onp.asarray(phi_T)
    eta_sum2 = onp.sum(eta_np**2, axis=1)
    eta_max = onp.max(eta_np, axis=1)
    ori_ind = onp.argmax(eta_np, axis=1).astype(onp.int32)

    cell_data = {
        "T": [T_np.astype(onp.float32)],
        "phi_T": [phi_np.astype(onp.float32)],
        "zeta": [zeta_np.astype(onp.float32)],
        "liquid": [(1.0 - zeta_np).astype(onp.float32)],
        "eta_sum2": [eta_sum2.astype(onp.float32)],
        "eta_max": [eta_max.astype(onp.float32)],
        "ori_ind": [ori_ind],
        "ipf_z": [colors[ori_ind]],
    }

    path = os.path.join(out_dir, f"yang_minimal_3d_{step:04d}.vtu")
    meshio.write_points_cells(path, points, [("hexahedron", hexes)], cell_data=cell_data)
    return path, t


def write_pvd(out_dir, entries):
    path = os.path.join(out_dir, "yang_minimal_3d.pvd")
    with open(path, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0"?>\n')
        f.write('<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">\n')
        f.write("  <Collection>\n")
        for file_path, t in entries:
            f.write(f'    <DataSet timestep="{t:.9e}" group="" part="0" file="{os.path.basename(file_path)}"/>\n')
        f.write("  </Collection>\n")
        f.write("</VTKFile>\n")
    return path


def build(cfg, steps, regenerate=False):
    configure_args(cfg)
    nx, ny, nz = cfg["shape"]
    length, width, height = cfg["size"]
    poly = neper_domain(cfg["case"], cfg["num_grains"], length, width, height, nx, ny, nz,
                        seed=1, regenerate=regenerate)
    eta0 = initialization(poly)
    centers = onp.array(poly.mesh.cell_centers().points)
    total_time = max(steps, DEFAULT_STEPS) * DT
    get_T = make_get_T(
        centers,
        POWER,
        VEL,
        alpha=ALPHA,
        rho=RHO,
        cp=CP,
        total_time=total_time,
        t_off=cfg["t_off"],
        dt=DT,
        integral_steps=cfg["integral_steps"],
        z_surface=height,
        y_track=0.5 * width,
        x_start=cfg["x_start"],
        T0=T0,
        axes=cfg["axes"],
    )
    colors = (onp.clip(onp.asarray(poly.unique_oris_rgb[2]), 0.0, 1.0) * 255).astype(onp.uint8)
    return eta0, get_T, colors


def run(scale, steps, save_every, out_dir, regenerate):
    cfg = SCALES[scale]
    out_dir = out_dir or cfg["out"]
    os.makedirs(out_dir, exist_ok=True)
    eta, get_T, colors = build(cfg, steps, regenerate=regenerate)
    nx, ny, nz = cfg["shape"]
    length, width, height = cfg["size"]
    points, hexes = hexahedral_mesh(nx, ny, nz, length, width, height)
    grid_shape = (nz, ny, nx)
    h = (length / nx, width / ny, height / nz)

    @jax.jit
    def temp_at(step):
        return get_T(step * DT, cfg["power_fraction"], 0.0, 0.0)[:, 0]

    T_init = temp_at(0)
    zeta = solid_pref_from_T(T_init)
    eta = eta * zeta[:, None]

    @jax.jit
    def advance(zeta, eta, step):
        T = temp_at(step)
        dzeta_dt, deta_dt = rhs(zeta, eta, T, grid_shape, h)
        zeta_next = np.clip(zeta + DT * dzeta_dt, 0.0, 1.0)
        eta_next = np.clip(eta + DT * deta_dt, 0.0, 1.0)
        return zeta_next, eta_next

    print(
        f"scale={scale} cells={eta.shape[0]} shape={nx}x{ny}x{nz} "
        f"grains={cfg['num_grains']} oris={cfg['num_oris']} steps={steps} "
        f"total_time={steps * DT * 1e6:.1f}us"
    )
    entries = []
    for step in range(steps + 1):
        if step % save_every == 0 or step == steps:
            T = temp_at(step)
            phi_T = solid_pref_from_T(T)
            entries.append(write_vtu(out_dir, step, step * DT, points, hexes,
                                     zeta, eta, T, phi_T, colors))
            print(
                f"saved step {step:04d}/{steps} "
                f"Tmax={float(np.max(T)):.1f} "
                f"zeta=[{float(np.min(zeta)):.3f},{float(np.max(zeta)):.3f}] "
                f"eta_sum2_mean={float(np.mean(np.sum(eta**2, axis=1))):.3f}",
                flush=True,
            )
        if step < steps:
            zeta, eta = advance(zeta, eta, step)

    pvd = write_pvd(out_dir, entries)
    print(f"wrote {len(entries)} VTU files")
    print(f"open {pvd} in ParaView")
    return pvd


def main():
    parser = argparse.ArgumentParser(description="Run a minimal 3D Yang-style zeta-eta forward model.")
    parser.add_argument("--scale", choices=sorted(SCALES), default="coarse")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--total-time-us", type=float)
    parser.add_argument("--save-every", type=int)
    parser.add_argument("--out")
    parser.add_argument("--regenerate", action="store_true", help="Regenerate the Neper raster cache.")
    ns = parser.parse_args()
    cfg = SCALES[ns.scale]
    steps = cfg["steps"] if ns.steps is None else ns.steps
    if ns.total_time_us is not None:
        steps = int(round(ns.total_time_us * 1.0e-6 / DT))
    save_every = cfg["save_every"] if ns.save_every is None else ns.save_every
    run(ns.scale, steps, save_every, ns.out, ns.regenerate)


if __name__ == "__main__":
    main()
