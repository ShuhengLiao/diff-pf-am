"""Cartesian cell centers in the paper's x-fastest, z-y-x array order."""
import numpy as np


def cell_centers(lengths_xyz, shape_zyx):
    nz, ny, nx = shape_zyx
    edges = [np.linspace(0.0, length, count + 1)
             for length, count in zip(lengths_xyz, (nx, ny, nz))]
    # VTK averaged the eight vertices in this order. Retain that rounding.
    x, y, z = np.meshgrid(*edges, indexing="ij")
    vertices = np.stack((x, y, z), axis=-1)
    centers = np.zeros((nx, ny, nz, 3), dtype=np.float64)
    for dx, dy, dz in ((0,0,0), (1,0,0), (1,1,0), (0,1,0),
                      (0,0,1), (1,0,1), (1,1,1), (0,1,1)):
        centers += vertices[dx:dx+nx, dy:dy+ny, dz:dz+nz] * 0.125
    return centers.transpose(2, 1, 0, 3).reshape(-1, 3)
