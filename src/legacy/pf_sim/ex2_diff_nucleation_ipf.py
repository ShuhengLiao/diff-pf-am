"""Run a full differentiable-nucleation hard forward and render four IPF panels."""
import argparse
import json
import os
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as np
import numpy as onp

from src.legacy.pf_sim.diff_nucleation import initial_diff_nucleation_carry, make_diff_nucleation_advance
from src.legacy.pf_sim.ex2_forward import DT, H, L, N_STEPS, W, P_ground_truth, build_ex2_forward


DEFAULT_OUT_DIR = (
    "data/local_results/"
    "pf_sim_ex2_nucleus_kernel_r1_nsite1p25e12_full_7500_vtu500"
)
DEFAULT_STEPS = (500, 1500, 3000, N_STEPS)
STAGE_LABELS = (
    "first saved nuclei",
    "active nucleation band",
    "dense impingement window",
    "final structure",
)


def _capture_stage(carry, interval_seed, step):
    orientation_ids, seed_any, nucleus_any, interval_seed = jax.device_get((
        np.argmax(carry.eta, axis=1).astype(np.int32),
        carry.seed_any_hard,
        carry.nucleus_any_hard,
        interval_seed,
    ))
    return {
        "step": int(step),
        "orientation_ids": onp.asarray(orientation_ids),
        "seed_any": onp.asarray(seed_any),
        "nucleus_any": onp.asarray(nucleus_any),
        "interval_seed": onp.asarray(interval_seed),
        "seed_count": int(onp.asarray(seed_any).sum()),
        "nucleus_count": int(onp.asarray(nucleus_any).sum()),
        "interval_seed_count": int(onp.asarray(interval_seed).sum()),
    }


def run_forward(stage_steps=DEFAULT_STEPS, seed=0):
    stage_steps = tuple(int(step) for step in stage_steps)
    if sorted(stage_steps) != list(stage_steps) or stage_steps[-1] != N_STEPS:
        raise ValueError(f"stage steps must be increasing and end at {N_STEPS}")

    forward = build_ex2_forward(
        scale="full",
        n_steps=N_STEPS,
        chunk=50,
        diff_nucleation_seed=seed,
    )
    power = P_ground_truth(np.arange(N_STEPS + 1) * DT)
    carry = initial_diff_nucleation_carry(
        forward.y0,
        forward.get_T_step(0, power),
        forward.diff_nucleation_noise,
        forward.nc_args,
        forward.diff_nucleation_config,
    )
    advance = make_diff_nucleation_advance(
        forward.get_T_step,
        forward.rhs_with_T,
        power,
        forward.dt,
        forward.nc_args,
        forward.num_oris,
        forward.grid_shape,
        forward.diff_nucleation_noise,
        forward.diff_nucleation_config,
    )

    @jax.jit
    def step(carry, step_id):
        carry_next, diagnostics = advance(carry, step_id)
        return carry_next, diagnostics.seed_hard

    interval_seed = np.zeros((forward.y0.shape[0],), dtype=bool)
    records = []
    start = time.time()
    for step_id in range(N_STEPS):
        carry, seed_step = step(carry, np.asarray(step_id, dtype=np.int32))
        interval_seed = interval_seed | seed_step
        step_number = step_id + 1
        if step_number in stage_steps:
            carry.eta.block_until_ready()
            record = _capture_stage(carry, interval_seed, step_number)
            records.append(record)
            print(
                f"stage step={step_number} t_us={step_number * DT * 1e6:.1f} "
                f"seeds={record['seed_count']} nucleus={record['nucleus_count']} "
                f"interval_seeds={record['interval_seed_count']} elapsed={time.time() - start:.1f}s",
                flush=True,
            )
            interval_seed = np.zeros_like(interval_seed)

    return forward, records, time.time() - start


def _base_grayscale(initial_ids, num_oris):
    shades = 0.45 + 0.45 * ((initial_ids * 37) % num_oris) / max(num_oris - 1, 1)
    return onp.repeat(shades[..., None], 3, axis=-1)


def _scatter_mask(ax, mask, horizontal_size, vertical_size, *, marker, edge, face, size, linewidth):
    vertical_index, horizontal_index = onp.nonzero(mask)
    if horizontal_index.size == 0:
        return
    horizontal = (horizontal_index + 0.5) * horizontal_size / mask.shape[1]
    vertical = (vertical_index + 0.5) * vertical_size / mask.shape[0]
    ax.scatter(
        horizontal,
        vertical,
        s=size,
        marker=marker,
        facecolors=face,
        edgecolors=edge,
        linewidths=linewidth,
    )


def _stage_title(record, label, interval=False):
    seed_label = "new seeds" if interval else "seeds"
    seed_count = record["interval_seed_count"] if interval else record["seed_count"]
    return (
        f"{label}\nstep {record['step']}, t={record['step'] * DT * 1e6:.0f} us\n"
        f"{seed_label}={seed_count}, nucleus={record['nucleus_count']}"
    )


def _plot_stage_panel(
    records,
    initial_ids,
    colors,
    grid_shape,
    axis,
    out_path,
    title_prefix="Differentiable nucleation hard forward",
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nz, ny, nx = grid_shape
    if axis == "xmid":
        fixed_index = nx // 2
        horizontal_size, vertical_size = W, H
        section_name = f"transverse y-z section at x-index {fixed_index} (x={(fixed_index + 0.5) * L / nx:.3f} mm)"
        section = lambda values: values.reshape(nz, ny, nx)[:, :, fixed_index]
        xlabel = "y (mm)"
    else:
        fixed_index = 47
        horizontal_size, vertical_size = L, H
        section_name = f"longitudinal x-z section at y-index {fixed_index} (y={(fixed_index + 0.5) * W / ny:.3f} mm)"
        section = lambda values: values.reshape(nz, ny, nx)[:, fixed_index, :]
        xlabel = "x (mm)"

    fig, axes = plt.subplots(2, 2, figsize=(13.5 if axis == "xmid" else 15.5, 10.0))
    for ax, record, label in zip(axes.flat, records, STAGE_LABELS):
        ids = section(record["orientation_ids"])
        nucleus = section(record["nucleus_any"])
        seeds = section(record["seed_any"])
        ax.imshow(
            colors[ids],
            origin="lower",
            interpolation="nearest",
            aspect="auto",
            extent=(0.0, horizontal_size, 0.0, vertical_size),
        )
        _scatter_mask(
            ax, nucleus, horizontal_size, vertical_size,
            marker="d", edge="white", face="none", size=14, linewidth=0.45,
        )
        _scatter_mask(
            ax, seeds, horizontal_size, vertical_size,
            marker="o", edge="black", face="black", size=8, linewidth=0.0,
        )
        ax.set_title(_stage_title(record, label), fontsize=10)
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel("z (mm)", fontsize=10)
        ax.tick_params(labelsize=9)
    fig.suptitle(
        f"{title_prefix}: IPF-z {section_name}; "
        "white=nucleus cells, black=seed centers",
        fontsize=12,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94), h_pad=3.0, w_pad=2.0)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_interval_panel(
    records,
    initial_ids,
    colors,
    grid_shape,
    axis,
    out_path,
    title_prefix="Differentiable nucleation hard forward",
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nz, ny, nx = grid_shape
    initial_grid = initial_ids.reshape(nz, ny, nx)
    if axis == "xmid":
        fixed_index = nx // 2
        horizontal_size, vertical_size = W, H
        section_name = f"x-mid y-z section (x-index {fixed_index})"
        section = lambda values: values.reshape(nz, ny, nx)[:, :, fixed_index]
        initial_section = initial_grid[:, :, fixed_index]
        x_limits = (0.045, 0.155)
        xlabel = "y (mm)"
        figsize = (13.5, 10.0)
    else:
        fixed_index = 47
        horizontal_size, vertical_size = L, H
        section_name = f"y={fixed_index} x-z section"
        section = lambda values: values.reshape(nz, ny, nx)[:, fixed_index, :]
        initial_section = initial_grid[:, fixed_index, :]
        x_limits = (0.03, 0.45)
        xlabel = "x (mm)"
        figsize = (15.5, 9.0)

    gray = _base_grayscale(initial_section, colors.shape[0])
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    for ax, record, label in zip(axes.flat, records, STAGE_LABELS):
        ids = section(record["orientation_ids"])
        nucleus = section(record["nucleus_any"])
        interval_seed = section(record["interval_seed"])
        image = onp.where(nucleus[..., None], colors[ids], gray)
        ax.imshow(
            image,
            origin="lower",
            interpolation="nearest",
            aspect="auto",
            extent=(0.0, horizontal_size, 0.0, vertical_size),
        )
        _scatter_mask(
            ax, interval_seed, horizontal_size, vertical_size,
            marker="o", edge="black", face="black", size=10, linewidth=0.0,
        )
        ax.set_xlim(*x_limits)
        ax.set_ylim(0.04, 0.10)
        ax.set_title(_stage_title(record, label, interval=True), fontsize=10)
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel("z (mm)", fontsize=10)
        ax.tick_params(labelsize=9)
    fig.suptitle(
        f"{title_prefix}: zoomed {section_name}; "
        "gray=original grains, color=nucleus-assigned cells, black=new interval seeds",
        fontsize=12,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94), h_pad=3.0, w_pad=2.0)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def render(forward, records, out_dir, elapsed, seed):
    figure_dir = os.path.join(out_dir, "figures")
    report_dir = os.path.join(out_dir, "reports")
    os.makedirs(figure_dir, exist_ok=True)
    os.makedirs(report_dir, exist_ok=True)
    colors = onp.clip(onp.asarray(forward.poly.unique_oris_rgb[2]), 0.0, 1.0)
    initial_ids = onp.asarray(np.argmax(forward.y0, axis=1))
    paths = {
        "xmid_interval": os.path.join(figure_dir, "pf_sim_ex2_ipf_xmid_interval_seed_yz_panel.png"),
        "xmid_stage": os.path.join(figure_dir, "pf_sim_ex2_ipf_xmid_yz_stage_panel.png"),
        "y47_interval": os.path.join(figure_dir, "pf_sim_ex2_ipf_y47_interval_seed_crop_panel.png"),
        "y47_stage": os.path.join(figure_dir, "pf_sim_ex2_ipf_y47_stage_panel.png"),
    }
    _plot_interval_panel(records, initial_ids, colors, forward.grid_shape, "xmid", paths["xmid_interval"])
    _plot_stage_panel(records, initial_ids, colors, forward.grid_shape, "xmid", paths["xmid_stage"])
    _plot_interval_panel(records, initial_ids, colors, forward.grid_shape, "y47", paths["y47_interval"])
    _plot_stage_panel(records, initial_ids, colors, forward.grid_shape, "y47", paths["y47_stage"])

    report = {
        "model": "differentiable nucleation hard forward",
        "scale": "full",
        "grid_shape": list(forward.grid_shape),
        "n_steps": N_STEPS,
        "seed": int(seed),
        "elapsed_seconds": float(elapsed),
        "vtu_written": False,
        "stages": [
            {key: value for key, value in record.items() if not isinstance(value, onp.ndarray)}
            for record in records
        ],
        "figures": paths,
    }
    report_path = os.path.join(report_dir, "pf_sim_ex2_diff_nucleation_ipf_report.json")
    with open(report_path, "w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(f"saved four IPF panels in {figure_dir}", flush=True)
    print(f"saved report {report_path}", flush=True)
    return paths, report_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stage-steps", type=int, nargs=4, default=DEFAULT_STEPS)
    ns = parser.parse_args()
    forward, records, elapsed = run_forward(tuple(ns.stage_steps), ns.seed)
    render(forward, records, ns.out_dir, elapsed, ns.seed)


if __name__ == "__main__":
    main()
