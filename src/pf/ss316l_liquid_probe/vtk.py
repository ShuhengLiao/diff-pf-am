"""VTK export for derived SS316L liquid-probe fields."""
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

from src.pf.ss316l_design.parameters import DOMAIN_MM, DT_S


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


def export_probe_vtk_series(case, frames, output_dir, label):
    """Export selected derived frames without the full eta channel bank."""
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
        for name, dtype in (
            ("q", np.float32),
            ("gradient_energy_per_mm2", np.float32),
            ("temperature_K", np.float32),
            ("ever_liquid", np.uint8),
            ("low_q_class", np.uint8),
            ("dominant_orientation", np.int16),
        ):
            grid.cell_data[name] = np.asarray(frame[name], dtype=dtype).reshape(-1)
        filename = f"{label}_{int(frame['step']):05d}.vtu"
        grid.save(output_dir / filename, binary=True)
        entries.append((float(frame["step"]) * DT_S * 1.0e6, filename))
    path = output_dir / f"{label}.pvd"
    _write_pvd(path, entries)
    return path
