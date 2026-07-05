'''
Neper-based polycrystal generation via the *raster tessellation* (.tesr) route.

Why .tesr instead of the FEM (.msh) route used by the original `the original .msh reader`:
the conda Neper 4.1.2 build rejects the newer gmsh 4.12 binary, so `neper -M`
hex meshing is unavailable. The raster tessellation `neper -T ... -format tesr`
directly produces a regular voxel grid where every voxel carries its grain id,
which is exactly what the finite-difference phase-field solver consumes. No gmsh
needed. This honors "use Neper" for the polycrystal while sidestepping the
old-neper/new-gmsh incompatibility.

A `RasterDomain` object exposes the same attributes the rest of the code relies on:
    .mesh (pyvista StructuredGrid, with cell_data['ori_inds'])
    .unique_oris_rgb, .unique_grain_directions
so it is a drop-in replacement for the original FEM `.msh` reader.
'''
import os
import numpy as onp
from src.arguments import args
from src.utils import get_unique_ori_colors, get_structure_mesh

NEPER = os.environ.get('NEPER_BIN', 'neper')


def generate_tesr(case, n_grains, L, W, H, Nx, Ny, Nz, seed=1):
    '''
    Run Neper to produce an ASCII raster tessellation:
      data/neper/{case}/raster.tesr
    The voxel grid is Nx x Ny x Nz over a cube(L, W, H) (units: mm).
    '''
    out_dir = f'data/neper/{case}'
    os.makedirs(out_dir, exist_ok=True)
    out = f'{out_dir}/raster'
    cmd = (f'{NEPER} -T -n {n_grains} -id {seed} -regularization 0 '
           f'-domain "cube({L},{W},{H})" -dim 3 '
           f'-format tesr -tesrsize "{Nx}:{Ny}:{Nz}" -tesrformat ascii '
           f'-o {out}')
    print(cmd)
    rc = os.system(cmd)
    if rc != 0:
        raise RuntimeError(f'Neper failed (exit {rc}) for case {case}')
    return f'{out}.tesr'


def parse_tesr(path):
    '''
    Parse an ASCII .tesr file. Returns (grid=(Nx,Ny,Nz), grain_ids) where
    grain_ids is a 1-indexed int array of length Nx*Ny*Nz, x-fastest order
    (matching VTK structured-grid cell ordering).
    '''
    with open(path) as f:
        text = f.read()
    toks = text.replace('\n', ' ').split()

    # **general: dim, then Nx Ny Nz
    gi = toks.index('**general')
    dim = int(toks[gi + 1])
    assert dim == 3, f'expected 3D tesr, got dim={dim}'
    Nx, Ny, Nz = (int(toks[gi + 2]), int(toks[gi + 3]), int(toks[gi + 4]))

    # **data ... ***end : flat list of grain ids. Newer Neper writes a
    # format token such as "ascii" after **data, so keep only integer tokens.
    di = toks.index('**data')
    ei = toks.index('***end')
    data = []
    for t in toks[di + 1:ei]:
        try:
            data.append(int(t))
        except ValueError:
            pass
    grain_ids = onp.array(data, dtype=onp.int64)
    assert grain_ids.size == Nx * Ny * Nz, \
        f'tesr data size {grain_ids.size} != {Nx*Ny*Nz}'
    return (Nx, Ny, Nz), grain_ids


class RasterDomain:
    '''
    Drop-in replacement for the original FEM .msh reader, built from a Neper .tesr raster.
    Mirrors the orientation-assignment logic of the original .msh reader.
    '''
    def __init__(self, tesr_path):
        (Nx, Ny, Nz), grain_ids = parse_tesr(tesr_path)
        args.Nx, args.Ny, args.Nz = Nx, Ny, Nz

        self.mesh = get_structure_mesh(
            [args.domain_length, args.domain_width, args.domain_height],
            [Nx, Ny, Nz])

        n_cells = Nx * Ny * Nz
        assert len(self.mesh.cell_centers().points) == n_cells, \
            'structured mesh cell count mismatch'

        cell_grain_inds = grain_ids - 1               # 0-indexed grain per cell
        num_grains = int(grain_ids.max())
        args.num_grains = num_grains

        # Same logic as the original .msh reader: each grain gets a random orientation index.
        onp.random.seed(0)
        grain_oris_inds = onp.random.randint(args.num_oris, size=num_grains)
        cell_ori_inds = onp.take(grain_oris_inds, cell_grain_inds, axis=0)
        self.mesh.cell_data['ori_inds'] = cell_ori_inds

        self.unique_oris_rgb, self.unique_grain_directions = get_unique_ori_colors()

        print(f"Total num of grains = {num_grains}")
        print(f"Total num of orientations = {args.num_oris}")
        print(f"Total num of finite difference cells = {n_cells} "
              f"({Nx}x{Ny}x{Nz})")


def neper_domain(case, n_grains, L, W, H, Nx, Ny, Nz, seed=1, regenerate=False):
    '''
    Convenience: generate the tesr (unless cached) and return a RasterDomain.
    '''
    tesr = f'data/neper/{case}/raster.tesr'
    if regenerate or not os.path.exists(tesr):
        tesr = generate_tesr(case, n_grains, L, W, H, Nx, Ny, Nz, seed)
    return RasterDomain(tesr)
