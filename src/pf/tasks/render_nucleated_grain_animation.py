"""Render per-seed nucleated-grain lineage as 3D surfaces and animation."""
import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pyvista as pv

from src.pf.calibration.ambbench_case0 import DT, L
from src.pf.nucleation.grain_ids import (
    FIRST_MERGED_GROUP_ID,
    classify_seed_status,
    initialize_lineage_tracking,
    stable_seed_rgb,
    update_lineage_ids,
)


DEFAULT_INPUT_DIR = Path("data/local_results/pf/nucleated_grain_trajectory")
FPS = 12
WINDOW_SIZE = (1600, 900)
STATUS_NAMES = ("unborn", "active", "merged", "vanished")


def _lineage_surface(owner, seed_birth_step):
    owner = np.asarray(owner, dtype=np.int32)
    visible = (owner > 0) | (owner <= FIRST_MERGED_GROUP_ID)
    if not np.any(visible):
        return None
    nz, ny, nx = owner.shape
    max_seed_id = seed_birth_step.size - 1
    render_id = np.zeros(owner.shape, dtype=np.int32)
    render_id[owner > 0] = owner[owner > 0]
    merged = owner <= FIRST_MERGED_GROUP_ID
    render_id[merged] = max_seed_id + (-owner[merged] - 1)
    rgb = stable_seed_rgb(np.maximum(owner, 0))
    rgb[merged] = np.asarray([145, 145, 145], dtype=np.uint8)
    status_code = np.zeros(owner.shape, dtype=np.uint8)
    status_code[owner > 0] = 1
    status_code[merged] = 2
    birth_step = np.full(owner.shape, -1, dtype=np.int32)
    birth_step[owner > 0] = seed_birth_step[owner[owner > 0]]

    spacing = (L / nx, L / ny, L / nz)
    grid = pv.ImageData(
        dimensions=(nx + 1, ny + 1, nz + 1),
        spacing=spacing,
        origin=(0.0, 0.0, 0.0),
    )
    grid.cell_data["visible"] = visible.reshape(-1)
    grid.cell_data["lineage_id"] = owner.reshape(-1)
    grid.cell_data["render_id"] = render_id.reshape(-1)
    grid.cell_data["status_code"] = status_code.reshape(-1)
    grid.cell_data["birth_step"] = birth_step.reshape(-1)
    grid.cell_data["rgb"] = rgb.reshape((-1, 3))
    selected = grid.threshold(0.5, scalars="visible")
    return selected.extract_surface(algorithm="dataset_surface").clean()


def track_bounds(liquid_intervals, padding_cells=3):
    """Return fixed physical bounds around the full single-track melt history."""
    ever_liquid = np.zeros(liquid_intervals.shape[1:], dtype=bool)
    for liquid_interval in liquid_intervals:
        ever_liquid |= np.asarray(liquid_interval, dtype=bool)
    if not np.any(ever_liquid):
        return (0.0, L, 0.0, L, 0.0, L), ever_liquid
    indices = np.argwhere(ever_liquid)
    lower_zyx = np.maximum(indices.min(axis=0) - padding_cells, 0)
    upper_zyx = np.minimum(
        indices.max(axis=0) + 1 + padding_cells,
        np.asarray(ever_liquid.shape),
    )
    nz, ny, nx = ever_liquid.shape
    z0, y0, x0 = lower_zyx
    z1, y1, x1 = upper_zyx
    bounds = (
        float(x0 * L / nx),
        float(x1 * L / nx),
        float(y0 * L / ny),
        float(y1 * L / ny),
        float(z0 * L / nz),
        float(z1 * L / nz),
    )
    return bounds, ever_liquid


def _mask_surface(mask):
    if not np.any(mask):
        return None
    nz, ny, nx = mask.shape
    grid = pv.ImageData(
        dimensions=(nx + 1, ny + 1, nz + 1),
        spacing=(L / nx, L / ny, L / nz),
        origin=(0.0, 0.0, 0.0),
    )
    grid.cell_data["visible"] = mask.reshape(-1)
    selected = grid.threshold(0.5, scalars="visible")
    return selected.extract_surface(algorithm="dataset_surface").clean()


def _render_frame(
    surface,
    track_surface,
    track_view_bounds,
    path,
    step,
    counts,
    transparent=True,
):
    plotter = pv.Plotter(off_screen=True, window_size=WINDOW_SIZE)
    plotter.set_background("white")
    if track_surface is not None and track_surface.n_cells:
        plotter.add_mesh(
            track_surface,
            color="#8f99a3",
            opacity=0.06,
            show_edges=False,
        )
    if surface is not None and surface.n_cells:
        plotter.add_mesh(
            surface,
            scalars="rgb",
            rgb=True,
            show_edges=False,
            smooth_shading=False,
        )
    time_microseconds = step * DT * 1e6
    plotter.add_text(
        f"step {step:04d}   t={time_microseconds:.1f} us\n"
        f"active={counts['active']}  merged={counts['merged']}  "
        f"vanished={counts['vanished']}",
        position="upper_left",
        font_size=12,
        color="black",
    )
    plotter.add_text(
        "color: nucleated-grain ID    gray: merged/ambiguous    "
        "pale envelope: melted track so far",
        position="lower_left",
        font_size=11,
        color="#303030",
    )
    plotter.show_bounds(
        bounds=track_view_bounds,
        axes_ranges=tuple(1000.0 * value for value in track_view_bounds),
        grid="back",
        location="outer",
        xtitle="x (um)",
        ytitle="y (um)",
        ztitle="z (um)",
        fmt="%.0f",
        color="#505050",
        font_size=10,
    )
    x0, x1, y0, y1, z0, z1 = track_view_bounds
    center = (
        0.5 * (x0 + x1),
        0.5 * (y0 + y1),
        0.5 * (z0 + z1),
    )
    largest_extent = max(x1 - x0, y1 - y0, z1 - z0)
    plotter.camera_position = [
        (
            center[0] + 0.65 * largest_extent,
            center[1] - 2.8 * largest_extent,
            center[2] + 1.8 * largest_extent,
        ),
        center,
        (0.0, 0.0, 1.0),
    ]
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = 0.66 * largest_extent
    plotter.screenshot(
        str(path),
        transparent_background=transparent,
    )
    plotter.close()


def _write_pvd(path, entries):
    lines = [
        '<?xml version="1.0"?>',
        '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">',
        "  <Collection>",
    ]
    for time_value, relative_path in entries:
        lines.append(
            f'    <DataSet timestep="{time_value:.12g}" group="" part="0" '
            f'file="{relative_path}"/>'
        )
    lines.extend(("  </Collection>", "</VTKFile>"))
    path.write_text("\n".join(lines) + "\n")


def _encode_videos(frames_dir, animation_dir, fps):
    input_pattern = str(frames_dir / "frame_%04d.png")
    mp4_path = animation_dir / "nucleated_grain_lineage.mp4"
    webm_path = animation_dir / "nucleated_grain_lineage_transparent.webm"
    width, height = WINDOW_SIZE
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "warning",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            input_pattern,
            "-filter_complex",
            f"color=c=white:s={width}x{height}:r={fps}[bg];"
            "[bg][0:v]overlay=shortest=1:format=auto,format=yuv420p[v]",
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-movflags",
            "+faststart",
            str(mp4_path),
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "warning",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            input_pattern,
            "-c:v",
            "libvpx-vp9",
            "-lossless",
            "1",
            "-pix_fmt",
            "yuva420p",
            "-auto-alt-ref",
            "0",
            str(webm_path),
        ],
        check=True,
    )
    return mp4_path, webm_path


def render(input_dir=DEFAULT_INPUT_DIR, fps=FPS):
    input_dir = Path(input_dir)
    numpy_dir = input_dir / "numpy"
    reports_dir = input_dir / "reports"
    figures_dir = input_dir / "figures"
    animation_dir = input_dir / "animations"
    frames_dir = animation_dir / "frames"
    vtk_dir = input_dir / "vtk"
    for directory in (reports_dir, figures_dir, frames_dir, vtk_dir):
        directory.mkdir(parents=True, exist_ok=True)

    orientation_frames = np.load(
        numpy_dir / "dominant_orientation_frames.npy", mmap_mode="r"
    )
    solid_frames = np.load(numpy_dir / "solid_frames.npy", mmap_mode="r")
    liquid_intervals = np.load(
        numpy_dir / "liquid_interval_frames.npy", mmap_mode="r"
    )
    with np.load(numpy_dir / "nucleation_events.npz") as events:
        frame_steps = events["frame_steps"].astype(np.int32)
        nucleus_id_grid = events["nucleus_id_grid"].astype(np.int32)
        seed_table = events["seed_table"].astype(np.int32)
    if not (
        orientation_frames.shape == solid_frames.shape == liquid_intervals.shape
    ):
        raise ValueError("trajectory frame arrays have inconsistent shapes")
    if orientation_frames.shape[0] != frame_steps.size:
        raise ValueError("frame_steps does not match trajectory frame count")
    track_view_bounds, ever_liquid = track_bounds(liquid_intervals)
    accumulated_liquid = np.zeros(ever_liquid.shape, dtype=bool)

    max_seed_id = int(seed_table[:, 0].max(initial=0))
    seed_birth_step = np.full(max_seed_id + 1, -1, dtype=np.int32)
    if seed_table.size:
        seed_birth_step[seed_table[:, 0]] = seed_table[:, 1]
    nucleus_birth_step = np.full(nucleus_id_grid.shape, -1, dtype=np.int32)
    nucleus_mask = nucleus_id_grid > 0
    nucleus_birth_step[nucleus_mask] = seed_birth_step[
        nucleus_id_grid[nucleus_mask]
    ]

    state = initialize_lineage_tracking(
        orientation_frames[0], solid_frames[0].astype(bool)
    )
    status_history = np.zeros(
        (frame_steps.size, seed_table.shape[0]), dtype=np.uint8
    )
    status_rows = []
    pvd_entries = []
    previous_step = -1

    for frame_index, frame_step in enumerate(frame_steps):
        accumulated_liquid |= liquid_intervals[frame_index].astype(bool)
        melted_track_surface = _mask_surface(accumulated_liquid)
        if frame_index == 0:
            owner = state["owner"]
        else:
            new_nucleus_ids = np.where(
                (nucleus_birth_step > previous_step)
                & (nucleus_birth_step <= frame_step),
                nucleus_id_grid,
                0,
            )
            owner = update_lineage_ids(
                state,
                orientation_frames[frame_index],
                solid_frames[frame_index].astype(bool),
                new_nucleus_ids,
                previous_invalid=liquid_intervals[frame_index].astype(bool),
            )
        status = classify_seed_status(
            owner, state["groups"], seed_table, int(frame_step)
        )
        status_history[frame_index] = status
        counts = {
            name: int(np.count_nonzero(status == code))
            for code, name in enumerate(STATUS_NAMES)
        }
        status_rows.append(
            {
                "frame": frame_index,
                "step": int(frame_step),
                "time_microseconds": float(frame_step * DT * 1e6),
                **counts,
                "visible_individual_cells": int(np.count_nonzero(owner > 0)),
                "visible_merged_cells": int(
                    np.count_nonzero(owner <= FIRST_MERGED_GROUP_ID)
                ),
            }
        )
        surface = _lineage_surface(owner, seed_birth_step)
        vtp_path = vtk_dir / f"nucleated_grains_{frame_index:04d}.vtp"
        if surface is None:
            pv.PolyData().save(vtp_path)
        else:
            surface.save(vtp_path, binary=True)
        pvd_entries.append(
            (
                float(frame_step * DT),
                vtp_path.name,
            )
        )
        frame_path = frames_dir / f"frame_{frame_index:04d}.png"
        _render_frame(
            surface,
            melted_track_surface,
            track_view_bounds,
            frame_path,
            int(frame_step),
            counts,
            transparent=True,
        )
        print(
            f"rendered frame={frame_index:03d}/{frame_steps.size - 1:03d} "
            f"step={int(frame_step):04d} active={counts['active']} "
            f"merged={counts['merged']} vanished={counts['vanished']}",
            flush=True,
        )
        previous_step = int(frame_step)

    pvd_path = vtk_dir / "nucleated_grain_lineage.pvd"
    _write_pvd(pvd_path, pvd_entries)
    np.save(numpy_dir / "seed_status_history.npy", status_history)
    with (reports_dir / "lineage_status_by_frame.csv").open(
        "w", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=status_rows[0].keys())
        writer.writeheader()
        writer.writerows(status_rows)
    groups = {
        str(group_id): values
        for group_id, values in sorted(state["groups"].items(), reverse=True)
    }
    with (reports_dir / "merged_groups.json").open("w") as stream:
        json.dump(groups, stream, indent=2)

    final_figure = figures_dir / "nucleated_grains_final.png"
    shutil.copyfile(
        frames_dir / f"frame_{frame_steps.size - 1:04d}.png",
        final_figure,
    )
    mp4_path, webm_path = _encode_videos(frames_dir, animation_dir, fps)
    final_counts = status_rows[-1]
    report = {
        "identity_definition": "one deterministic ID per accepted hard seed",
        "lineage_method": (
            "same-orientation 6-connected propagation between 50-step frames; "
            "sources crossing cells that became liquid in the interval are removed"
        ),
        "lineage_limit": (
            "same-orientation lineages are marked merged/ambiguous after contact "
            "because the phase-field state has no persistent per-grain ID"
        ),
        "seed_count": int(seed_table.shape[0]),
        "frame_count": int(frame_steps.size),
        "fps": fps,
        "view": {
            "definition": "fixed bounds of the ever-liquid single-track history",
            "bounds_mm": list(track_view_bounds),
            "ever_liquid_cell_count": int(np.count_nonzero(ever_liquid)),
        },
        "final_status": {
            name: int(final_counts[name]) for name in STATUS_NAMES
        },
        "merged_group_count": len(groups),
        "artifacts": {
            "mp4": str(mp4_path),
            "transparent_webm": str(webm_path),
            "final_figure": str(final_figure),
            "pvd": str(pvd_path),
            "status_csv": str(reports_dir / "lineage_status_by_frame.csv"),
            "merged_groups": str(reports_dir / "merged_groups.json"),
            "status_history": str(numpy_dir / "seed_status_history.npy"),
        },
    }
    with (reports_dir / "lineage_report.json").open("w") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--fps", type=int, default=FPS)
    namespace = parser.parse_args()
    if namespace.fps <= 0:
        parser.error("--fps must be positive")
    render(namespace.input_dir, namespace.fps)


if __name__ == "__main__":
    main()
