"""Export a compact orientation-only CET time series for ParaView."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyvista as pv

from src.pf.gaussian_nucleation.ambbench_case0 import DT


SPACING_UM = (2.0, 2.0, 2.0)


def _write_pvd(path, entries):
    lines = [
        '<?xml version="1.0"?>',
        '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">',
        "  <Collection>",
    ]
    for time_us, filename in entries:
        lines.append(
            f'    <DataSet timestep="{time_us:.12g}" group="" part="0" '
            f'file="{filename}"/>'
        )
    lines.extend(("  </Collection>", "</VTKFile>"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export(
    frames_npz,
    out_dir,
    label,
    full_domain=False,
    include_owner_id=False,
    include_nucleated_grain=False,
    frame_index_stride=1,
):
    frames_npz = Path(frames_npz)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    with np.load(frames_npz) as archive:
        required = {"frame_steps", "dominant", "solid", "ever_liquid"}
        if include_owner_id:
            required.add("owner_id")
        if include_nucleated_grain:
            required.add("descendant")
        missing = required - set(archive.files)
        if missing:
            raise KeyError(f"history archive is missing: {sorted(missing)}")
        steps = np.asarray(archive["frame_steps"], dtype=np.int32)
        dominant = np.asarray(archive["dominant"], dtype=np.uint8)
        solid = np.asarray(archive["solid"], dtype=bool)
        ever_liquid = np.asarray(archive["ever_liquid"], dtype=bool)
        owner_id = (
            np.asarray(archive["owner_id"], dtype=np.uint16)
            if include_owner_id
            else None
        )
        nucleated_grain = (
            np.asarray(archive["descendant"], dtype=bool)
            if include_nucleated_grain
            else None
        )
    frame_index_stride = int(frame_index_stride)
    if frame_index_stride <= 0:
        raise ValueError("frame_index_stride must be positive")
    frame_indices = np.arange(0, steps.size, frame_index_stride)
    if frame_indices[-1] != steps.size - 1:
        frame_indices = np.append(frame_indices, steps.size - 1)
    steps = steps[frame_indices]
    dominant = dominant[frame_indices]
    solid = solid[frame_indices]
    ever_liquid = ever_liquid[frame_indices]
    if owner_id is not None:
        owner_id = owner_id[frame_indices]
    if nucleated_grain is not None:
        nucleated_grain = nucleated_grain[frame_indices]
    if dominant.shape != solid.shape or dominant.shape != ever_liquid.shape:
        raise ValueError("orientation, solid, and remelt-history frames must match")
    if dominant.ndim != 4 or dominant.shape[0] != steps.size:
        raise ValueError("expected (frame, z, y, x) fields matching frame_steps")
    if owner_id is not None and owner_id.shape != dominant.shape:
        raise ValueError("owner ID frames must match orientation frames")
    if nucleated_grain is not None and nucleated_grain.shape != dominant.shape:
        raise ValueError("nucleated-grain frames must match orientation frames")
    if np.any(np.diff(steps) <= 0):
        raise ValueError("frame steps must be strictly increasing")

    _, nz, ny, nx = dominant.shape
    final_track_roi = ever_liquid[-1]
    if full_domain:
        export_roi = np.ones(final_track_roi.shape, dtype=bool)
    else:
        export_roi = final_track_roi
    roi_indices = np.flatnonzero(export_roi.reshape(-1, order="C"))
    if not roi_indices.size:
        raise ValueError("final remelted track is empty")
    image = pv.ImageData(
        dimensions=(nx + 1, ny + 1, nz + 1),
        spacing=SPACING_UM,
        origin=(0.0, 0.0, 0.0),
    )
    image.cell_data["orientation_id"] = np.zeros(nx * ny * nz, np.uint8)
    grid = (
        image.cast_to_unstructured_grid()
        if full_domain
        else image.extract_cells(roi_indices)
    )
    grid.cell_data.clear()

    entries = []
    paths = []
    expected_cell_fields = {"orientation_id"}
    if include_owner_id:
        expected_cell_fields.add("nucleus_owner_id")
    if include_nucleated_grain:
        expected_cell_fields.add("nucleated_grain")
    for frame_index, step in enumerate(steps):
        orientation_id = np.where(
            solid[frame_index] & export_roi,
            dominant[frame_index] + np.uint8(1),
            np.uint8(0),
        ).reshape(-1, order="C")[roi_indices]
        grid.cell_data["orientation_id"] = orientation_id
        if include_owner_id:
            grid.cell_data["nucleus_owner_id"] = np.where(
                solid[frame_index] & export_roi,
                owner_id[frame_index],
                np.uint16(0),
            ).reshape(-1, order="C")[roi_indices]
        if include_nucleated_grain:
            grid.cell_data["nucleated_grain"] = (
                nucleated_grain[frame_index] & solid[frame_index] & export_roi
            ).reshape(-1, order="C")[roi_indices].astype(np.uint8)
        time_us = float(step) * DT * 1.0e6
        grid.field_data["step"] = np.asarray([step], dtype=np.int32)
        grid.field_data["time_us"] = np.asarray([time_us], dtype=np.float32)
        filename = f"{label}_{frame_index:03d}.vtu"
        path = out_dir / filename
        grid.save(path, binary=True)
        entries.append((time_us, filename))
        paths.append(path)

    pvd_path = out_dir / f"{label}.pvd"
    _write_pvd(pvd_path, entries)
    first = pv.read(paths[0])
    last = pv.read(paths[-1])
    for saved in (first, last):
        if saved.n_cells != roi_indices.size:
            raise RuntimeError("VTU cell count changed during round-trip")
        if set(saved.cell_data) != expected_cell_fields:
            raise RuntimeError("compact VTU contains unexpected cell fields")
    expected_last = np.where(
        solid[-1] & export_roi,
        dominant[-1] + np.uint8(1),
        np.uint8(0),
    ).reshape(-1, order="C")[roi_indices]
    np.testing.assert_array_equal(last.cell_data["orientation_id"], expected_last)
    if include_owner_id:
        expected_owner = np.where(
            solid[-1] & export_roi,
            owner_id[-1],
            np.uint16(0),
        ).reshape(-1, order="C")[roi_indices]
        np.testing.assert_array_equal(
            last.cell_data["nucleus_owner_id"], expected_owner
        )
    if include_nucleated_grain:
        expected_nucleated = (
            nucleated_grain[-1] & solid[-1] & export_roi
        ).reshape(-1, order="C")[roi_indices].astype(np.uint8)
        np.testing.assert_array_equal(
            last.cell_data["nucleated_grain"], expected_nucleated
        )

    report = {
        "task": "compact time-resolved CET orientation VTU export",
        "complete": True,
        "source_frames_npz": str(frames_npz),
        "pvd": str(pvd_path),
        "frame_count": int(steps.size),
        "source_frame_index_stride": frame_index_stride,
        "step_range": [int(steps[0]), int(steps[-1])],
        "time_range_us": [entries[0][0], entries[-1][0]],
        "grid_shape_zyx": [nz, ny, nx],
        "spacing_xyz_um": list(SPACING_UM),
        "exported_cell_count": int(roi_indices.size),
        "exported_region": (
            "full computational domain"
            if full_domain
            else "final ever-liquid track only"
        ),
        "cell_fields": sorted(expected_cell_fields),
        "orientation_encoding": "0=liquid, 1..30=solid orientation channel",
        "nucleus_owner_encoding": (
            "0=not a nucleated descendant, positive=one-based nucleus owner ID"
            if include_owner_id
            else None
        ),
        "nucleated_grain_encoding": (
            "0=background or columnar grain, 1=current nucleated descendant"
            if include_nucleated_grain
            else None
        ),
        "vtu_total_bytes": int(sum(path.stat().st_size for path in paths)),
        "round_trip_verified": True,
    }
    report_path = out_dir / f"{label}_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames-npz", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--label", default="cet_orientation")
    parser.add_argument("--full-domain", action="store_true")
    parser.add_argument("--include-owner-id", action="store_true")
    parser.add_argument("--include-nucleated-grain", action="store_true")
    parser.add_argument("--frame-index-stride", type=int, default=1)
    arguments = parser.parse_args()
    export(
        arguments.frames_npz,
        arguments.out_dir,
        arguments.label,
        full_domain=arguments.full_domain,
        include_owner_id=arguments.include_owner_id,
        include_nucleated_grain=arguments.include_nucleated_grain,
        frame_index_stride=arguments.frame_index_stride,
    )


if __name__ == "__main__":
    main()
