"""PVD/VTU export for selected SS316L phase-one cases."""
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

from src.pf.ss316l_design.parameters import DOMAIN_MM, DT_S


def _lineage_class(frame, maximum_initial_owner):
    owner = np.asarray(frame["owner"])
    ambiguous = np.asarray(frame["ambiguous"], dtype=bool)
    ever_liquid = np.asarray(frame["ever_liquid"], dtype=bool)
    solid = np.asarray(frame["q"]) >= 0.5
    result = np.zeros(owner.shape, dtype=np.uint8)
    result[solid & ever_liquid & (owner > 0) & (owner <= maximum_initial_owner)] = 1
    result[solid & ever_liquid & (owner > maximum_initial_owner)] = 2
    result[solid & ever_liquid & (ambiguous | (owner == 0))] = 3
    return result


def _write_pvd(path, entries):
    lines = [
        '<?xml version="1.0"?>',
        '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">',
        "  <Collection>",
    ]
    for time_us, filename in entries:
        lines.append(
            f'    <DataSet timestep="{time_us:.9g}" group="" part="0" file="{escape(filename)}"/>'
        )
    lines.extend(("  </Collection>", "</VTKFile>"))
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_vtk_series(case, frames, maximum_initial_owner, output_dir, label):
    """Export selected lineage frames as one ParaView time series."""
    import pyvista as pv

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    nz, ny, nx = (int(value) for value in case["config"].grid_shape)
    length, width, height = DOMAIN_MM
    x = np.linspace(0.0, length, nx + 1)
    y = np.linspace(0.0, width, ny + 1)
    z = np.linspace(0.0, height, nz + 1)
    xx, yy, zz = np.meshgrid(x, y, z, indexing="ij")
    structured = pv.StructuredGrid(xx, yy, zz)
    entries = []
    for frame in frames:
        grid = structured.cast_to_unstructured_grid()
        grid.cell_data["owner"] = np.asarray(frame["owner"], dtype=np.int32)
        grid.cell_data["lineage_class"] = _lineage_class(
            frame, int(maximum_initial_owner)
        )
        grid.cell_data["ambiguous"] = np.asarray(
            frame["ambiguous"], dtype=np.uint8
        )
        grid.cell_data["ever_liquid"] = np.asarray(
            frame["ever_liquid"], dtype=np.uint8
        )
        grid.cell_data["dominant_orientation"] = np.asarray(
            frame["dominant_orientation"], dtype=np.int16
        )
        grid.cell_data["q"] = np.asarray(frame["q"], dtype=np.float32)
        grid.cell_data["temperature_K"] = np.asarray(
            frame["temperature"], dtype=np.float32
        )
        filename = f"{label}_{int(frame['step']):05d}.vtu"
        grid.save(output_dir / filename, binary=True)
        entries.append((float(frame["step"]) * DT_S * 1.0e6, filename))
    pvd_path = output_dir / f"{label}.pvd"
    _write_pvd(pvd_path, entries)
    return pvd_path
