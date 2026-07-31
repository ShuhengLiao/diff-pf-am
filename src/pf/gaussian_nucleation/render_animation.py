"""Record and render paired Gaussian single-cell and cube27 animations."""
import argparse
import csv
import json
import logging
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pyvista as pv

from src.pf.gaussian_nucleation.config import (
    GaussianModelConfig,
    GaussianModelParameters,
)
from src.pf.gaussian_nucleation.reduced_validation import (
    build_probe_bank,
    build_schedule,
)
from src.pf.gaussian_nucleation.solver import make_gaussian_stepper
from src.pf.nucleation.grain_ids import (
    FIRST_MERGED_GROUP_ID,
    classify_seed_status,
    expand_nucleus_ids,
    initialize_lineage_tracking,
    stable_seed_rgb,
    update_lineage_ids,
)


FPS = 6
SOLID_Q_MIN = 0.5
WINDOW_SIZE = (1400, 900)
STATUS_NAMES = ("unborn", "active", "merged", "vanished")


class AnimationRecord(NamedTuple):
    state: object
    seed_step: jax.Array
    seed_orientation: jax.Array
    nucleus_step: jax.Array


def _write_seed_table(path, table):
    columns = (
        "seed_id",
        "birth_step",
        "orientation",
        "z_index",
        "y_index",
        "x_index",
        "linear_index",
    )
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(table.tolist())


def _assign_common_site_ids(seed_step, seed_orientation, bank, grid_shape):
    seed_step_flat = np.asarray(seed_step, dtype=np.int32).reshape(-1)
    orientation_flat = np.asarray(seed_orientation, dtype=np.int32).reshape(-1)
    bank_sites = np.flatnonzero(np.asarray(bank.site_mask))
    id_by_linear_index = {
        int(linear_index): site_id
        for site_id, linear_index in enumerate(bank_sites, start=1)
    }
    accepted = np.flatnonzero(seed_step_flat >= 0)
    order = np.lexsort((accepted, seed_step_flat[accepted]))
    accepted = accepted[order]
    seed_id_grid = np.zeros(seed_step_flat.size, dtype=np.int32)
    rows = []
    for linear_index in accepted:
        seed_id = id_by_linear_index[int(linear_index)]
        seed_id_grid[linear_index] = seed_id
        z, y, x = np.unravel_index(linear_index, grid_shape)
        rows.append((
            seed_id,
            int(seed_step_flat[linear_index]),
            int(orientation_flat[linear_index]),
            int(z),
            int(y),
            int(x),
            int(linear_index),
        ))
    table = np.asarray(rows, dtype=np.int32).reshape((-1, 7))
    return seed_id_grid.reshape(grid_shape), table


def _record_variant(out_dir, implantation, config, bank, schedule, logger):
    out_dir = Path(out_dir)
    numpy_dir = out_dir / "numpy"
    reports_dir = out_dir / "reports"
    numpy_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    grid_shape = tuple(config.grid_shape)
    cells = int(np.prod(grid_shape))
    initial_eta = jax.nn.one_hot(
        jnp.zeros((cells,), dtype=jnp.int32),
        config.num_orientations,
        dtype=jnp.float32,
    )
    parameters = GaussianModelParameters()
    initialize, step = make_gaussian_stepper(
        config, bank, implantation=implantation
    )
    never = jnp.full((cells,), -1, dtype=jnp.int32)
    state0 = initialize(
        initial_eta, jnp.full((cells,), schedule[0])
    )
    record0 = AnimationRecord(
        state=state0,
        seed_step=never,
        seed_orientation=never,
        nucleus_step=never,
    )

    def run():
        def one(record, input_values):
            step_number, temperature = input_values
            state_next, diagnostics = step(
                record.state,
                jnp.full((cells,), temperature),
                parameters,
            )
            first_seed = diagnostics.seed_hard & (record.seed_step < 0)
            first_nucleus = (
                diagnostics.nucleus_hard & (record.nucleus_step < 0)
            )
            record_next = AnimationRecord(
                state=state_next,
                seed_step=jnp.where(
                    first_seed, step_number, record.seed_step
                ),
                seed_orientation=jnp.where(
                    first_seed,
                    bank.orientation_draw,
                    record.seed_orientation,
                ),
                nucleus_step=jnp.where(
                    first_nucleus, step_number, record.nucleus_step
                ),
            )
            q_after = jnp.sum(state_next.eta**2, axis=1)
            frame = (
                jnp.argmax(state_next.eta, axis=1).astype(jnp.uint8),
                (q_after >= SOLID_Q_MIN).astype(jnp.uint8),
                (
                    diagnostics.q
                    < config.nucleation.q_nucleation_max
                ).astype(jnp.uint8),
                diagnostics.event_hard.astype(jnp.uint8),
                diagnostics.seed_hard.astype(jnp.uint8),
            )
            return record_next, frame

        step_numbers = jnp.arange(
            1, schedule.size, dtype=jnp.int32
        )
        return jax.lax.scan(
            one, record0, (step_numbers, schedule[1:])
        )

    logger.info("recording %s trajectory", implantation)
    final_record, frames = jax.jit(run)()
    final_record.state.eta.block_until_ready()
    orientation_all, solid_all, liquid_all, event_all, seed_all = (
        jax.device_get(frames)
    )
    animation_start_step = int(np.flatnonzero(
        np.asarray(schedule)
        <= config.nucleation.liquidus_temperature + 1.0
    )[0])
    frame_start = animation_start_step - 1
    frame_steps = np.arange(
        animation_start_step, schedule.size, dtype=np.int32
    )
    frame_temperature = np.asarray(schedule)[frame_steps]
    orientation_frames = np.asarray(
        orientation_all[frame_start:]
    ).reshape((-1,) + grid_shape)
    solid_frames = np.asarray(
        solid_all[frame_start:]
    ).reshape((-1,) + grid_shape)
    liquid_frames = np.asarray(
        liquid_all[frame_start:]
    ).reshape((-1,) + grid_shape)
    event_frames = np.asarray(
        event_all[frame_start:]
    ).reshape((-1,) + grid_shape)
    seed_frames = np.asarray(
        seed_all[frame_start:]
    ).reshape((-1,) + grid_shape)

    seed_step, seed_orientation, nucleus_step, eta_finite = jax.device_get((
        final_record.seed_step,
        final_record.seed_orientation,
        final_record.nucleus_step,
        jnp.all(jnp.isfinite(final_record.state.eta)),
    ))
    seed_step = np.asarray(seed_step, dtype=np.int32).reshape(grid_shape)
    seed_orientation = np.asarray(
        seed_orientation, dtype=np.int32
    ).reshape(grid_shape)
    nucleus_step = np.asarray(
        nucleus_step, dtype=np.int32
    ).reshape(grid_shape)
    seed_id_grid, seed_table = _assign_common_site_ids(
        seed_step, seed_orientation, bank, grid_shape
    )
    if implantation == "single_cell":
        nucleus_id_grid = seed_id_grid.copy()
    else:
        nucleus_id_grid = expand_nucleus_ids(
            seed_id_grid, seed_step, nucleus_step
        )

    np.save(numpy_dir / "dominant_orientation_frames.npy", orientation_frames)
    np.save(numpy_dir / "solid_frames.npy", solid_frames)
    np.save(numpy_dir / "liquid_interval_frames.npy", liquid_frames)
    np.save(numpy_dir / "raw_event_frames.npy", event_frames)
    np.save(numpy_dir / "accepted_seed_frames.npy", seed_frames)
    np.savez_compressed(
        numpy_dir / "nucleation_events.npz",
        frame_steps=frame_steps,
        frame_temperature_K=frame_temperature,
        seed_step=seed_step,
        seed_orientation=seed_orientation,
        nucleus_step=nucleus_step,
        seed_id_grid=seed_id_grid,
        nucleus_id_grid=nucleus_id_grid,
        seed_table=seed_table,
    )
    _write_seed_table(reports_dir / "seed_table.csv", seed_table)
    spacing_xyz = tuple(float(value) for value in config.spacing)
    report = {
        "model": "Gaussian threshold nucleation reduced dynamic trajectory",
        "implantation": implantation,
        "gradient_evaluated": False,
        "soft_path_evaluated": True,
        "forward_value": "hard",
        "grid_shape_zyx": list(grid_shape),
        "spacing_mm_xyz": list(spacing_xyz),
        "domain_mm_xyz": [
            spacing_xyz[0] * grid_shape[2],
            spacing_xyz[1] * grid_shape[1],
            spacing_xyz[2] * grid_shape[0],
        ],
        "dt_seconds": config.dt,
        "simulated_step_count": int(schedule.size - 1),
        "animation_start_step": animation_start_step,
        "animation_selection": (
            "T <= liquidus + 1 K; earlier simulated frames are omitted "
            "because hard Gaussian nucleation is impossible there"
        ),
        "frame_steps": frame_steps.tolist(),
        "frame_temperature_K": frame_temperature.tolist(),
        "solid_q_min": SOLID_Q_MIN,
        "potential_site_count": int(np.count_nonzero(bank.site_mask)),
        "raw_event_count": int(event_frames.sum()),
        "accepted_seed_count": int(seed_table.shape[0]),
        "conflict_loss_count": int(event_frames.sum() - seed_frames.sum()),
        "initial_nucleus_cell_count": int(
            np.count_nonzero(nucleus_id_grid)
        ),
        "eta_all_finite": bool(eta_finite),
    }
    with (reports_dir / "forward_report.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(report, stream, indent=2)
    logger.info(
        "%s raw_events=%d accepted_seeds=%d nucleus_cells=%d",
        implantation,
        report["raw_event_count"],
        report["accepted_seed_count"],
        report["initial_nucleus_cell_count"],
    )
    return report


def _lineage_surface(owner, seed_birth_step, spacing_xyz):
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
    rgb[merged] = np.asarray([125, 125, 125], dtype=np.uint8)
    birth_step = np.full(owner.shape, -1, dtype=np.int32)
    birth_step[owner > 0] = seed_birth_step[owner[owner > 0]]
    grid = pv.ImageData(
        dimensions=(nx + 1, ny + 1, nz + 1),
        spacing=spacing_xyz,
        origin=(0.0, 0.0, 0.0),
    )
    grid.cell_data["visible"] = visible.reshape(-1)
    grid.cell_data["lineage_id"] = owner.reshape(-1)
    grid.cell_data["render_id"] = render_id.reshape(-1)
    grid.cell_data["birth_step"] = birth_step.reshape(-1)
    grid.cell_data["rgb"] = rgb.reshape((-1, 3))
    selected = grid.threshold(0.5, scalars="visible")
    return selected.extract_surface(algorithm="dataset_surface").clean()


def _mask_surface(mask, spacing_xyz):
    if not np.any(mask):
        return None
    nz, ny, nx = mask.shape
    grid = pv.ImageData(
        dimensions=(nx + 1, ny + 1, nz + 1),
        spacing=spacing_xyz,
        origin=(0.0, 0.0, 0.0),
    )
    grid.cell_data["visible"] = mask.reshape(-1)
    selected = grid.threshold(0.5, scalars="visible")
    return selected.extract_surface(algorithm="dataset_surface").clean()


def _track_bounds(liquid_intervals, spacing_xyz, padding_cells=1):
    ever_liquid = np.any(
        np.asarray(liquid_intervals, dtype=bool), axis=0
    )
    nz, ny, nx = ever_liquid.shape
    hx, hy, hz = spacing_xyz
    if not np.any(ever_liquid):
        return (
            0.0, nx * hx,
            0.0, ny * hy,
            0.0, nz * hz,
        ), ever_liquid
    indices = np.argwhere(ever_liquid)
    lower = np.maximum(indices.min(axis=0) - padding_cells, 0)
    upper = np.minimum(
        indices.max(axis=0) + 1 + padding_cells,
        np.asarray(ever_liquid.shape),
    )
    z0, y0, x0 = lower
    z1, y1, x1 = upper
    return (
        float(x0 * hx), float(x1 * hx),
        float(y0 * hy), float(y1 * hy),
        float(z0 * hz), float(z1 * hz),
    ), ever_liquid


def _render_frame(
    surface,
    track_surface,
    bounds,
    path,
    label,
    temperature,
    liquidus,
    accepted_seed_count,
):
    plotter = pv.Plotter(off_screen=True, window_size=WINDOW_SIZE)
    plotter.set_background("white")
    if track_surface is not None and track_surface.n_cells:
        plotter.add_mesh(
            track_surface,
            color="#9aa3ad",
            opacity=0.035,
            show_edges=False,
        )
    if surface is not None and surface.n_cells:
        plotter.add_mesh(
            surface,
            scalars="rgb",
            rgb=True,
            show_edges=True,
            edge_color="#30343a",
            line_width=1.0,
            smooth_shading=False,
        )
    undercooling = max(float(liquidus - temperature), 0.0)
    plotter.add_text(
        label,
        position="upper_left",
        font_size=20,
        font="arial",
        color="#111827",
    )
    plotter.add_text(
        f"Delta T = {undercooling:.0f} K   seeds = {accepted_seed_count}",
        position="upper_right",
        font_size=17,
        font="arial",
        color="#111827",
    )
    plotter.show_bounds(
        bounds=bounds,
        axes_ranges=tuple(1000.0 * value for value in bounds),
        location="outer",
        grid=None,
        xtitle="x (um)",
        ytitle="y (um)",
        ztitle="z (um)",
        fmt="%.0f",
        color="#111827",
        font_size=15,
        bold=True,
        all_edges=True,
    )
    x0, x1, y0, y1, z0, z1 = bounds
    center = (
        0.5 * (x0 + x1),
        0.5 * (y0 + y1),
        0.5 * (z0 + z1),
    )
    largest_extent = max(x1 - x0, y1 - y0, z1 - z0)
    plotter.camera_position = [
        (
            center[0] + 0.75 * largest_extent,
            center[1] - 2.8 * largest_extent,
            center[2] + 1.8 * largest_extent,
        ),
        center,
        (0.0, 0.0, 1.0),
    ]
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = 0.72 * largest_extent
    plotter.screenshot(str(path), transparent_background=True)
    plotter.close()


def _encode_videos(frames_dir, animation_dir, fps):
    input_pattern = str(frames_dir / "frame_%04d.png")
    mp4_path = animation_dir / "gaussian_nucleation.mp4"
    webm_path = animation_dir / "gaussian_nucleation_transparent.webm"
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


def _render_variant(out_dir, label, liquidus, fps, logger):
    out_dir = Path(out_dir)
    numpy_dir = out_dir / "numpy"
    reports_dir = out_dir / "reports"
    figures_dir = out_dir / "figures"
    animation_dir = out_dir / "animations"
    frames_dir = animation_dir / "frames"
    for directory in (reports_dir, figures_dir, frames_dir):
        directory.mkdir(parents=True, exist_ok=True)
    with (reports_dir / "forward_report.json").open(
        encoding="utf-8"
    ) as stream:
        forward_report = json.load(stream)
    spacing_xyz = tuple(forward_report["spacing_mm_xyz"])
    orientation_frames = np.load(
        numpy_dir / "dominant_orientation_frames.npy"
    )
    solid_frames = np.load(numpy_dir / "solid_frames.npy")
    liquid_frames = np.load(numpy_dir / "liquid_interval_frames.npy")
    with np.load(numpy_dir / "nucleation_events.npz") as events:
        frame_steps = events["frame_steps"].astype(np.int32)
        frame_temperature = events["frame_temperature_K"].astype(np.float32)
        nucleus_id_grid = events["nucleus_id_grid"].astype(np.int32)
        seed_table = events["seed_table"].astype(np.int32)
    if not (
        orientation_frames.shape == solid_frames.shape == liquid_frames.shape
    ):
        raise ValueError("trajectory frame arrays have inconsistent shapes")
    if orientation_frames.shape[0] != frame_steps.size:
        raise ValueError("frame count does not match frame_steps")

    bounds, ever_liquid = _track_bounds(
        liquid_frames, spacing_xyz
    )
    accumulated_liquid = np.zeros(ever_liquid.shape, dtype=bool)
    max_seed_id = int(seed_table[:, 0].max(initial=0))
    seed_birth_step = np.full(max_seed_id + 1, -1, dtype=np.int32)
    if seed_table.size:
        seed_birth_step[seed_table[:, 0]] = seed_table[:, 1]
    nucleus_birth_step = np.full(
        nucleus_id_grid.shape, -1, dtype=np.int32
    )
    nucleus_mask = nucleus_id_grid > 0
    nucleus_birth_step[nucleus_mask] = seed_birth_step[
        nucleus_id_grid[nucleus_mask]
    ]
    lineage_state = initialize_lineage_tracking(
        orientation_frames[0], solid_frames[0].astype(bool)
    )
    status_history = np.zeros(
        (frame_steps.size, seed_table.shape[0]), dtype=np.uint8
    )
    status_rows = []
    previous_step = int(frame_steps[0]) - 1
    for frame_index, (frame_step, temperature) in enumerate(
        zip(frame_steps, frame_temperature)
    ):
        accumulated_liquid |= liquid_frames[frame_index].astype(bool)
        if frame_index == 0:
            owner = lineage_state["owner"]
        else:
            new_nucleus_ids = np.where(
                (nucleus_birth_step > previous_step)
                & (nucleus_birth_step <= frame_step),
                nucleus_id_grid,
                0,
            )
            owner = update_lineage_ids(
                lineage_state,
                orientation_frames[frame_index],
                solid_frames[frame_index].astype(bool),
                new_nucleus_ids,
                previous_invalid=liquid_frames[frame_index].astype(bool),
            )
        status = classify_seed_status(
            owner, lineage_state["groups"], seed_table, int(frame_step)
        )
        status_history[frame_index] = status
        counts = {
            name: int(np.count_nonzero(status == code))
            for code, name in enumerate(STATUS_NAMES)
        }
        accepted_seed_count = int(
            np.count_nonzero(seed_table[:, 1] <= frame_step)
        )
        status_rows.append({
            "frame": frame_index,
            "step": int(frame_step),
            "temperature_K": float(temperature),
            "undercooling_K": max(float(liquidus - temperature), 0.0),
            "accepted_seeds": accepted_seed_count,
            **counts,
        })
        surface = _lineage_surface(
            owner, seed_birth_step, spacing_xyz
        )
        track_surface = _mask_surface(
            accumulated_liquid, spacing_xyz
        )
        _render_frame(
            surface,
            track_surface,
            bounds,
            frames_dir / f"frame_{frame_index:04d}.png",
            label,
            float(temperature),
            liquidus,
            accepted_seed_count,
        )
        logger.info(
            "%s frame=%02d/%02d DeltaT=%.0f seeds=%d active=%d",
            label,
            frame_index,
            frame_steps.size - 1,
            max(float(liquidus - temperature), 0.0),
            accepted_seed_count,
            counts["active"],
        )
        previous_step = int(frame_step)

    np.save(numpy_dir / "seed_status_history.npy", status_history)
    with (reports_dir / "lineage_status_by_frame.csv").open(
        "w", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=status_rows[0].keys())
        writer.writeheader()
        writer.writerows(status_rows)
    final_figure = figures_dir / "gaussian_nucleation_final.png"
    shutil.copyfile(
        frames_dir / f"frame_{frame_steps.size - 1:04d}.png",
        final_figure,
    )
    mp4_path, webm_path = _encode_videos(
        frames_dir, animation_dir, fps
    )
    report = {
        "implantation": forward_report["implantation"],
        "identity_definition": (
            "one stable bank-site ID per accepted hard seed"
        ),
        "lineage_method": (
            "same-orientation 6-connected propagation at every cooling step"
        ),
        "frame_count": int(frame_steps.size),
        "fps": fps,
        "view_bounds_mm": list(bounds),
        "final_status": {
            name: int(status_rows[-1][name])
            for name in STATUS_NAMES
        },
        "artifacts": {
            "mp4": str(mp4_path),
            "transparent_webm": str(webm_path),
            "final_figure": str(final_figure),
            "status_csv": str(
                reports_dir / "lineage_status_by_frame.csv"
            ),
        },
    }
    with (reports_dir / "lineage_report.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(report, stream, indent=2)
    return report


def _prepare_output(out_dir, overwrite):
    if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    for child in (
        "01_local_single_cell_same_bank",
        "02_local_cube27_same_bank",
    ):
        (out_dir / child).mkdir(parents=True, exist_ok=True)


def _configure_logging(path):
    logger = logging.getLogger("gaussian_nucleation_animation")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(), logging.FileHandler(path)):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def run_pair(out_dir, fps=FPS, overwrite=False):
    out_dir = Path(out_dir)
    _prepare_output(out_dir, overwrite)
    logger = _configure_logging(
        out_dir / "logs" / "animation.log"
    )
    config = GaussianModelConfig(
        grid_shape=(7, 7, 7),
        spacing=(0.002, 0.002, 0.002),
        dt=2e-7,
        num_orientations=3,
    )
    bank, bank_metadata = build_probe_bank()
    schedule, _ = build_schedule()
    reports = {}
    variants = (
        (
            "single_cell",
            "Single cell",
            out_dir / "01_local_single_cell_same_bank",
        ),
        (
            "cube27",
            "Cube27",
            out_dir / "02_local_cube27_same_bank",
        ),
    )
    for implantation, label, child in variants:
        _record_variant(
            child, implantation, config, bank, schedule, logger
        )
        reports[implantation] = _render_variant(
            child,
            label,
            config.nucleation.liquidus_temperature,
            fps,
            logger,
        )
    comparison = {
        "same_bank": bank_metadata,
        "same_temperature_schedule": True,
        "single_cell": reports["single_cell"],
        "cube27": reports["cube27"],
    }
    with (out_dir / "comparison.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(comparison, stream, indent=2)
    logger.info("saved paired animations to %s", out_dir)
    return out_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--fps", type=int, default=FPS)
    parser.add_argument("--overwrite", action="store_true")
    namespace = parser.parse_args()
    if namespace.fps <= 0:
        parser.error("--fps must be positive")
    out_dir = namespace.out_dir
    if out_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path(
            f"data/local_results/{timestamp}_gaussian_nucleation_animations"
        )
    run_pair(out_dir, namespace.fps, namespace.overwrite)
    print(out_dir)


if __name__ == "__main__":
    main()
