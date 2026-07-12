import argparse
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as np
import meshio
import numpy as onp

from src.allen_cahn import make_get_T, make_rhs
from src.arguments import args


L, W, H = 0.12, 0.04, 0.02
NX, NY, NZ = 48, 16, 8
NUM_ORIS = 10
N_GRAINS = 220
DT = 2e-7
N_STEPS = 800
SAVE_EVERY = 40

T_MELT = 1723.0
T0 = 300.0
ALPHA, RHO, CP = 5.2, 8.08e-6, 770.0
L0, QG, GAS = 3.5e12, 1.4e5, 8.3
M_G, KAPPA_G = 2.4e-4, 2.77e-9

POWER = 300.0
VEL = 1000.0
POWER_FRACTION = 0.05
T_OFF = 1.0e-4
TOTAL_TIME = N_STEPS * DT
X_START = -0.02
AXES = (0.025, 0.025, 0.035)
INTEGRAL_STEPS = 24

SCALES = {
    "coarse": {
        "shape": (48, 16, 8),
        "size": (0.12, 0.04, 0.02),
        "num_oris": 10,
        "num_grains": 220,
        "steps": 800,
        "save_every": 40,
        "power": 300.0,
        "power_fraction": 0.05,
        "t_off": 1.0e-4,
        "thermal_history": None,
        "x_start": -0.02,
        "axes": (0.025, 0.025, 0.035),
        "integral_steps": 24,
        "init": "voronoi",
        "out": "data/vtu/local_coarse_evolution_fixed",
    },
    "ex2-full": {
        "shape": (300, 100, 50),
        "size": (0.6, 0.2, 0.1),
        "num_oris": 20,
        "num_grains": 12000,
        "steps": 3500,
        "save_every": 250,
        "power": 300.0,
        "power_fraction": 0.4,
        "t_off": 5.0e-4,
        "thermal_history": 7.0e-4,
        "x_start": 0.05,
        "axes": (0.05, 0.05, 0.07),
        "integral_steps": 50,
        "init": "tesr",
        "tesr": "data/neper/ex2_full/raster.tesr",
        "out": "data/vtu/ex2_full_forward_local",
    },
}


def read_tesr_grain_ids(path, expected_shape):
    with open(path) as f:
        text = f.read()
    toks = text.replace("\n", " ").split()
    gi = toks.index("**general")
    shape = (int(toks[gi + 2]), int(toks[gi + 3]), int(toks[gi + 4]))
    if shape != expected_shape:
        raise ValueError(f"{path} has grid {shape}, expected {expected_shape}")
    di = toks.index("**data")
    ei = toks.index("***end")
    data = []
    for tok in toks[di + 1:ei]:
        try:
            data.append(int(tok))
        except ValueError:
            pass
    grain_ids = onp.array(data, dtype=onp.int64)
    if grain_ids.size != shape[0] * shape[1] * shape[2]:
        raise ValueError(f"{path} has {grain_ids.size} cells, expected {shape[0] * shape[1] * shape[2]}")
    return grain_ids


def cell_centers(nx, ny, nz, length, width, height):
    xs = (onp.arange(nx) + 0.5) * length / nx
    ys = (onp.arange(ny) + 0.5) * width / ny
    zs = (onp.arange(nz) + 0.5) * height / nz
    return onp.array([[x, y, z] for z in zs for y in ys for x in xs], dtype=onp.float64)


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
                cells.append(
                    [
                        pid(i, j, k),
                        pid(i + 1, j, k),
                        pid(i + 1, j + 1, k),
                        pid(i, j + 1, k),
                        pid(i, j, k + 1),
                        pid(i + 1, j, k + 1),
                        pid(i + 1, j + 1, k + 1),
                        pid(i, j + 1, k + 1),
                    ]
                )
    return points, onp.array(cells, dtype=onp.int64)


def initial_eta(centers, shape, length, width, height, num_grains, num_oris, init, tesr=None, seed=0, chunk=4096):
    rng = onp.random.default_rng(seed)
    if init == "tesr":
        grain_ids = read_tesr_grain_ids(tesr, shape)
        onp.random.seed(0)
        grain_oris = onp.random.randint(num_oris, size=int(grain_ids.max()))
        ori_ids = onp.take(grain_oris, grain_ids - 1, axis=0)
        eta = onp.zeros((centers.shape[0], num_oris), dtype=onp.float32)
        eta[onp.arange(centers.shape[0]), ori_ids] = 1.0
        return eta

    if init == "blocks":
        nx, ny, nz = shape
        bx, by, bz = max(1, nx // 75), max(1, ny // 25), max(1, nz // 25)
        gx = (onp.arange(nx) // bx).clip(max=nx // bx)
        gy = (onp.arange(ny) // by).clip(max=ny // by)
        gz = (onp.arange(nz) // bz).clip(max=nz // bz)
        block_oris = rng.integers(0, num_oris, size=(gz.max() + 1, gy.max() + 1, gx.max() + 1))
        ori_ids = block_oris[gz[:, None, None], gy[None, :, None], gx[None, None, :]].reshape(-1)
        eta = onp.zeros((centers.shape[0], num_oris), dtype=onp.float32)
        eta[onp.arange(centers.shape[0]), ori_ids] = 1.0
        return eta

    grain_sites = rng.random((num_grains, 3)) * onp.array([length, width, height])
    grain_oris = rng.integers(0, num_oris, size=num_grains)

    ori_ids = onp.empty(centers.shape[0], dtype=onp.int32)
    for start in range(0, centers.shape[0], chunk):
        stop = min(start + chunk, centers.shape[0])
        d2 = ((centers[start:stop, None, :] - grain_sites[None, :, :]) ** 2).sum(axis=-1)
        ori_ids[start:stop] = grain_oris[onp.argmin(d2, axis=1)]
    eta = onp.zeros((centers.shape[0], num_oris), dtype=onp.float32)
    eta[onp.arange(centers.shape[0]), ori_ids] = 1.0
    return eta


def orientation_colors(num_oris):
    rng = onp.random.default_rng(7)
    colors = rng.uniform(0.12, 1.0, size=(num_oris, 3))
    colors = colors / colors.max(axis=1, keepdims=True)
    return (255 * colors).astype(onp.uint8)


def write_vtu(out_dir, step, t, points, hexes, eta, temp, colors, include_eta_components):
    eta_np = onp.asarray(eta)
    temp_np = onp.asarray(temp).reshape(-1)
    zeta_solid = 0.5 * (1.0 - onp.tanh(1e2 * (temp_np / T_MELT - 1.0)))
    ori_ind = onp.argmax(eta_np, axis=1).astype(onp.int32)
    eta_max = onp.max(eta_np, axis=1).astype(onp.float32)

    cell_data = {
        "T": [temp_np.astype(onp.float32)],
        "zeta_solid": [zeta_solid.astype(onp.float32)],
        "melt_liquid": [(1.0 - zeta_solid).astype(onp.float32)],
        "ori_ind": [ori_ind],
        "eta_max": [eta_max],
        "ipf_z": [colors[ori_ind]],
    }
    if include_eta_components:
        for i in range(eta_np.shape[1]):
            cell_data[f"eta_{i}"] = [eta_np[:, i].astype(onp.float32)]

    path = os.path.join(out_dir, f"coarse_evolution_{step:04d}.vtu")
    meshio.write_points_cells(path, points, [("hexahedron", hexes)], cell_data=cell_data)
    return path, t


def write_pvd(out_dir, entries):
    path = os.path.join(out_dir, "coarse_evolution.pvd")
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


def run(scale, out_dir, n_steps, save_every, include_eta_components):
    cfg = SCALES[scale]
    nx, ny, nz = cfg["shape"]
    length, width, height = cfg["size"]
    num_oris = cfg["num_oris"]
    total_time = cfg["thermal_history"] or (n_steps * DT)

    args.dim = 3
    args.T_melt = T_MELT
    args.T_ambient = T0

    os.makedirs(out_dir, exist_ok=True)
    centers = cell_centers(nx, ny, nz, length, width, height)
    points, hexes = hexahedral_mesh(nx, ny, nz, length, width, height)
    colors = orientation_colors(num_oris)

    print(f"scale={scale} cells={centers.shape[0]} shape={nx}x{ny}x{nz} oris={num_oris} steps={n_steps}")
    eta = np.array(initial_eta(centers, (nx, ny, nz), length, width, height,
                               cfg["num_grains"], num_oris, cfg["init"], cfg.get("tesr")))
    get_T = make_get_T(
        centers,
        cfg["power"],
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
    rhs = make_rhs((nz, ny, nx, num_oris), (length / nx, width / ny, height / nz),
                   L0=L0, Qg=QG, gas_const=GAS, T_melt=T_MELT)

    @jax.jit
    def temp_at(step):
        return get_T(step * DT, cfg["power_fraction"], 0.0, 0.0)

    @jax.jit
    def advance(eta, step):
        T = temp_at(step)
        return eta + DT * rhs(eta, T, M_G, KAPPA_G)

    entries = []
    for step in range(n_steps + 1):
        if step % save_every == 0 or step == n_steps:
            T = temp_at(step)
            entries.append(write_vtu(out_dir, step, step * DT, points, hexes, eta, T, colors, include_eta_components))
            print(f"saved step {step:04d}/{n_steps} t={step * DT:.2e}s")
        if step < n_steps:
            eta = advance(eta, step)

    pvd = write_pvd(out_dir, entries)
    print(f"wrote {len(entries)} VTU files")
    print(f"open {pvd} in ParaView")


def main():
    parser = argparse.ArgumentParser(description="Run a local coarse Allen-Cahn evolution and write VTU time series.")
    parser.add_argument("--scale", choices=sorted(SCALES), default="coarse")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--save-every", type=int)
    parser.add_argument("--out")
    parser.add_argument("--include-eta-components", action="store_true")
    ns = parser.parse_args()
    cfg = SCALES[ns.scale]
    out_dir = ns.out or cfg["out"]
    n_steps = cfg["steps"] if ns.steps is None else ns.steps
    save_every = cfg["save_every"] if ns.save_every is None else ns.save_every
    run(ns.scale, out_dir, n_steps, save_every, ns.include_eta_components)


if __name__ == "__main__":
    main()
