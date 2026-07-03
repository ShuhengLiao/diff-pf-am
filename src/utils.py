import jax.numpy as np
import jax
import numpy as onp
import orix
import meshio
import pickle
import time
import os
import matplotlib.pyplot as plt
import pyvista as pv
from orix import plot
# from orix.crystal_map import Phase
from orix.quaternion import Orientation, symmetry
from orix.vector import Vector3d
from src.arguments import args
# from sklearn.decomposition import PCA
from scipy.spatial.transform import Rotation as R


def eta2ori(eta):
    # eta_max = onp.max(eta, axis=1)
    cell_ori_inds = onp.argmax(eta, axis=1)
    return cell_ori_inds


def ori2eta(cell_ori_inds, num_oris):
    num_cells = cell_ori_inds.shape[0]
    eta = np.zeros((num_cells, num_oris))
    eta = eta.at[np.arange(num_cells), cell_ori_inds].set(1)
    return eta


def initialization(poly_sim):
    '''
    Prescribe the initial conditions for eta.
    '''
    y0 = ori2eta(poly_sim.mesh.cell_data['ori_inds'], args.num_oris)
    return y0


def get_structure_mesh(X, N):
    length, width, height = X
    Nx, Ny, Nz = N
    xrng = onp.linspace(0, length, Nx+1)
    yrng = onp.linspace(0,  width, Ny+1)
    zrng = onp.linspace(0, height, Nz+1)
    x, y, z = onp.meshgrid(xrng, yrng, zrng, indexing='ij')
    grid = pv.StructuredGrid(x, y, z)
    return grid


def get_unique_ori_colors():
    onp.random.seed(1)

    ori2 = Orientation.random(args.num_oris)

    vx = Vector3d((1, 0, 0))
    vy = Vector3d((0, 1, 0))
    vz = Vector3d((0, 0, 1))
    ipfkey_x = plot.IPFColorKeyTSL(symmetry.Oh, vx)
    rgb_x = ipfkey_x.orientation2color(ori2)
    ipfkey_y = plot.IPFColorKeyTSL(symmetry.Oh, vy)
    rgb_y = ipfkey_y.orientation2color(ori2)
    ipfkey_z = plot.IPFColorKeyTSL(symmetry.Oh, vz)
    rgb_z = ipfkey_z.orientation2color(ori2)
    rgb = onp.stack((rgb_x, rgb_y, rgb_z))
    if not os.path.exists(f"data/numpy/{args.case}/"):
        os.makedirs(f"data/numpy/{args.case}/")
    onp.save(f"data/numpy/{args.case}/quat.npy", ori2.data)
    dx = onp.array([1., 0., 0.])
    dy = onp.array([0., 1., 0.])
    dz = onp.array([0., 0., 1.])
    scipy_quat = onp.concatenate((ori2.data[:, 1:], ori2.data[:, :1]), axis=1)
    r = R.from_quat(scipy_quat)
    grain_directions = onp.stack((r.apply(dx), r.apply(dy), r.apply(dz)))

    save_ipf = True
    if save_ipf:
        # Plot IPF for those orientations
        new_params = {
            "figure.facecolor": "w",
            "figure.figsize": (6, 3),
            "lines.markersize": 10,
            "font.size": 20,
            "axes.grid": True,
        }
        plt.rcParams.update(new_params)
        ori2.symmetry = symmetry.Oh
        ori2.scatter("ipf", c=rgb_x, direction=ipfkey_x.direction)
        # plt.savefig(f'data/pdf/ipf_x.pdf', bbox_inches='tight')
        ori2.scatter("ipf", c=rgb_y, direction=ipfkey_y.direction)
        # plt.savefig(f'data/pdf/ipf_y.pdf', bbox_inches='tight')
        ori2.scatter("ipf", c=rgb_z, direction=ipfkey_z.direction)
        # plt.savefig(f'data/pdf/ipf_z.pdf', bbox_inches='tight')

    return rgb, grain_directions


def write_vtk(poly, eta, filepath, rgb=None):
    '''Save a 3D grain structure to a VTK StructuredGrid for ParaView.

    eta      : (num_cells, num_oris) phase field, in the mesh cell order (x-fastest) — poly.mesh
               supplies the Nx x Ny x Nz grid geometry.
    filepath : output path (e.g. data/vtk/case0_calibrated.vtk); parent dirs are created.
    rgb      : optional (num_oris, 3) orientation colors in [0,1] (e.g. poly.unique_oris_rgb[2],
               the IPF-z colors) -> stored as a per-cell uint8 'ipf_z' array for direct RGB coloring.

    Stores per-cell dominant-orientation index 'ori_ind' (colorable scalar) and, if rgb is given,
    the matching 'ipf_z' RGB. Returns filepath.'''
    ids = onp.argmax(onp.asarray(eta), axis=1)
    mesh = poly.mesh
    mesh.cell_data['ori_ind'] = ids.astype(onp.int32)
    if rgb is not None:
        mesh.cell_data['ipf_z'] = (onp.clip(onp.asarray(rgb)[ids], 0., 1.) * 255).astype(onp.uint8)
    d = os.path.dirname(filepath)
    if d:
        os.makedirs(d, exist_ok=True)
    mesh.save(filepath)
    return filepath


def obj_to_vtu(domain_name):
    filepath = f'data/neper/{domain_name}/domain.obj'
    file = open(filepath, 'r')
    lines = file.readlines()
    points = []
    cells_inds = []

    for i, line in enumerate(lines):
        l = line.split()
        if l[0] == 'v':
            points.append([float(l[1]), float(l[2]), float(l[3])])
        if l[0] == 'g':
            cells_inds.append([])
        if l[0] == 'f':
            cells_inds[-1].append([int(pt_ind) - 1 for pt_ind in l[1:]])

    cells = [('polyhedron', cells_inds)]
    mesh = meshio.Mesh(points, cells)
    return mesh


def walltime(func):
    def wrapper(*list_args, **keyword_args):
        start_time = time.time()
        return_values = func(*list_args, **keyword_args)
        end_time = time.time()
        time_elapsed = end_time - start_time
        platform = jax.default_backend()
        print(f"Time elapsed {time_elapsed} on platform {platform}")
        # with open(f'data/txt/walltime_{platform}_{args.case}_{args.layer:03d}.txt', 'w') as f:
        #     f.write(f'{start_time}, {end_time}, {time_elapsed}\n')
        return return_values
    return wrapper


def read_path(path):
    path_info = onp.loadtxt(path)
    traveled_time = path_info[:, 0]
    x_corners = path_info[:, 1]
    y_corners = path_info[:, 2]
    power_control = path_info[:-1, 3]
    ts, xs, ys, ps = [], [], [], []
    for i in range(len(traveled_time) - 1):
        ts_seg = onp.arange(traveled_time[i], traveled_time[i + 1], args.dt)
        xs_seg = onp.linspace(x_corners[i], x_corners[i + 1], len(ts_seg))
        ys_seg = onp.linspace(y_corners[i], y_corners[i + 1], len(ts_seg))
        ps_seg = onp.linspace(power_control[i], power_control[i], len(ts_seg))
        ts.append(ts_seg)
        xs.append(xs_seg)
        ys.append(ys_seg)
        ps.append(ps_seg)

    ts, xs, ys, ps = onp.hstack(ts), onp.hstack(
        xs), onp.hstack(ys), onp.hstack(ps)
    print(f"Total number of time steps = {len(ts[1:])}")
    return ts, xs, ys, ps
