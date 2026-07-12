"""Run a full pure-soft nucleation forward and render four IPF comparison panels."""
import argparse
import json
import os
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as np
import numpy as onp

from src.legacy.pf_sim.ex2_forward import DT, H, L, N_STEPS, W, P_ground_truth, build_ex2_forward
from src.legacy.pf_sim.soft_nucleation import (
    DEFAULT_SOFT_NUCLEATION_CONFIG,
    initial_soft_nucleation_carry,
    make_soft_nucleation_advance,
    make_soft_nucleation_noise,
)


DEFAULT_OUT_DIR = (
    "data/local_results/"
    "pf_sim_ex2_nucleus_kernel_r1_nsite1p25e12_full_7500_vtu500"
)
DEFAULT_STEPS = (500, 1500, 3000, N_STEPS)
STAGE_LABELS = (
    "first saved soft nuclei",
    "active soft-nucleation band",
    "dense soft impingement window",
    "final pure-soft structure",
)
SEED_VISUAL_THRESHOLD = 1e-3
OCCUPANCY_VISUAL_THRESHOLD = 1e-2
OCCUPANCY_ALPHA_SCALE = 50.0


def _capture_stage(carry, seed_accumulated, interval_seed, min_seed_event, step):
    eta = carry.eta
    eta_for_entropy = np.clip(eta, 0.0, 1.0)
    orientation_ids, occupancy, seed_accumulated, interval_seed, entropy_mean, max_eta_mean, min_event = (
        jax.device_get((
            np.argmax(eta, axis=1).astype(np.int32),
            carry.nucleus_occupancy,
            seed_accumulated,
            interval_seed,
            np.mean(-np.sum(eta_for_entropy * np.log(eta_for_entropy + 1e-8), axis=1)),
            np.mean(np.max(eta, axis=1)),
            min_seed_event,
        ))
    )
    occupancy = onp.asarray(occupancy)
    seed_accumulated = onp.asarray(seed_accumulated)
    interval_seed = onp.asarray(interval_seed)
    return {
        "step": int(step),
        "orientation_ids": onp.asarray(orientation_ids),
        "occupancy": occupancy,
        "seed_accumulated": seed_accumulated,
        "interval_seed": interval_seed,
        "seed_mass": float(seed_accumulated.sum()),
        "interval_seed_mass": float(interval_seed.sum()),
        "occupancy_mass": float(occupancy.sum()),
        "occupancy_max": float(occupancy.max()),
        "entropy_mean": float(entropy_mean),
        "max_eta_mean": float(max_eta_mean),
        "minimum_seed_event": float(min_event),
    }


def run_forward(stage_steps=DEFAULT_STEPS, seed=0):
    stage_steps = tuple(int(step) for step in stage_steps)
    if sorted(stage_steps) != list(stage_steps) or stage_steps[-1] != N_STEPS:
        raise ValueError(f"stage steps must be increasing and end at {N_STEPS}")

    forward = build_ex2_forward(scale="full", n_steps=N_STEPS, chunk=50)
    config = DEFAULT_SOFT_NUCLEATION_CONFIG
    noise = make_soft_nucleation_noise(seed, forward.y0, forward.num_oris, config)
    power = P_ground_truth(np.arange(N_STEPS + 1) * DT)
    carry = initial_soft_nucleation_carry(
        forward.y0,
        forward.get_T_step(0, power),
        noise,
        forward.nc_args,
        config,
    )
    advance = make_soft_nucleation_advance(
        forward.get_T_step,
        forward.rhs_with_T,
        power,
        forward.dt,
        forward.nc_args,
        forward.grid_shape,
        noise,
        config,
    )

    @jax.jit
    def step(carry, step_id):
        carry_next, diagnostics = advance(carry, step_id)
        return carry_next, diagnostics.seed, np.min(diagnostics.seed_event)

    seed_accumulated = np.zeros((forward.y0.shape[0],), dtype=forward.y0.dtype)
    interval_seed = np.zeros_like(seed_accumulated)
    min_seed_event = np.asarray(0.0, dtype=forward.y0.dtype)
    records = []
    start = time.time()
    for step_id in range(N_STEPS):
        carry, seed, step_min_seed_event = step(carry, np.asarray(step_id, dtype=np.int32))
        seed_accumulated = seed_accumulated + seed
        interval_seed = interval_seed + seed
        min_seed_event = np.minimum(min_seed_event, step_min_seed_event)
        step_number = step_id + 1
        if step_number in stage_steps:
            carry.eta.block_until_ready()
            record = _capture_stage(
                carry,
                seed_accumulated,
                interval_seed,
                min_seed_event,
                step_number,
            )
            records.append(record)
            print(
                f"stage step={step_number} t_us={step_number * DT * 1e6:.1f} "
                f"seed_mass={record['seed_mass']:.6f} "
                f"occupancy_mass={record['occupancy_mass']:.6f} "
                f"occupancy_max={record['occupancy_max']:.6f} "
                f"entropy_mean={record['entropy_mean']:.6e} "
                f"min_seed_event={record['minimum_seed_event']:.3e} "
                f"elapsed={time.time() - start:.1f}s",
                flush=True,
            )
            interval_seed = np.zeros_like(interval_seed)

    return forward, config, records, time.time() - start


def _base_grayscale(initial_ids, num_oris):
    shades = 0.45 + 0.45 * ((initial_ids * 37) % num_oris) / max(num_oris - 1, 1)
    return onp.repeat(shades[..., None], 3, axis=-1)


def _scatter_soft(ax, values, horizontal_size, vertical_size, threshold, *, marker, edge, face):
    mask = values > threshold
    vertical_index, horizontal_index = onp.nonzero(mask)
    if horizontal_index.size == 0:
        return
    horizontal = (horizontal_index + 0.5) * horizontal_size / values.shape[1]
    vertical = (vertical_index + 0.5) * vertical_size / values.shape[0]
    magnitude = values[mask]
    magnitude = magnitude / max(float(magnitude.max()), threshold)
    ax.scatter(
        horizontal,
        vertical,
        s=3.0 + 10.0 * onp.sqrt(magnitude),
        marker=marker,
        facecolors=face,
        edgecolors=edge,
        linewidths=0.45,
    )


def _stage_title(record, label, interval=False):
    seed_mass = record["interval_seed_mass"] if interval else record["seed_mass"]
    seed_label = "interval seed mass" if interval else "seed mass"
    return (
        f"{label}\nstep {record['step']}, t={record['step'] * DT * 1e6:.0f} us\n"
        f"{seed_label}={seed_mass:.3f}, occupancy mass={record['occupancy_mass']:.1f}"
    )


def _section_setup(grid_shape, axis):
    nz, ny, nx = grid_shape
    if axis == "xmid":
        fixed_index = nx // 2
        return {
            "section": lambda values: values.reshape(nz, ny, nx)[:, :, fixed_index],
            "horizontal_size": W,
            "vertical_size": H,
            "xlabel": "y (mm)",
            "name": f"x-mid y-z section (x-index {fixed_index})",
            "x_limits": (0.045, 0.155),
            "figsize_stage": (13.5, 10.0),
            "figsize_interval": (13.5, 10.0),
        }
    fixed_index = 47
    return {
        "section": lambda values: values.reshape(nz, ny, nx)[:, fixed_index, :],
        "horizontal_size": L,
        "vertical_size": H,
        "xlabel": "x (mm)",
        "name": f"y={fixed_index} x-z section",
        "x_limits": (0.03, 0.45),
        "figsize_stage": (15.5, 10.0),
        "figsize_interval": (15.5, 9.0),
    }


def _plot_stage_panel(records, colors, grid_shape, axis, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    setup = _section_setup(grid_shape, axis)
    section = setup["section"]
    fig, axes = plt.subplots(2, 2, figsize=setup["figsize_stage"])
    for ax, record, label in zip(axes.flat, records, STAGE_LABELS):
        ids = section(record["orientation_ids"])
        occupancy = section(record["occupancy"])
        seed = section(record["seed_accumulated"])
        ax.imshow(
            colors[ids],
            origin="lower",
            interpolation="nearest",
            aspect="auto",
            extent=(0.0, setup["horizontal_size"], 0.0, setup["vertical_size"]),
        )
        _scatter_soft(
            ax,
            occupancy,
            setup["horizontal_size"],
            setup["vertical_size"],
            OCCUPANCY_VISUAL_THRESHOLD,
            marker="d",
            edge="white",
            face="none",
        )
        _scatter_soft(
            ax,
            seed,
            setup["horizontal_size"],
            setup["vertical_size"],
            SEED_VISUAL_THRESHOLD,
            marker="o",
            edge="black",
            face="black",
        )
        ax.set_title(_stage_title(record, label), fontsize=9)
        ax.set_xlabel(setup["xlabel"], fontsize=10)
        ax.set_ylabel("z (mm)", fontsize=10)
        ax.tick_params(labelsize=9)
    fig.suptitle(
        f"Pure-soft nucleation: IPF-z {setup['name']}; "
        f"white=occupancy>{OCCUPANCY_VISUAL_THRESHOLD:g}, "
        f"black=seed mass>{SEED_VISUAL_THRESHOLD:g}",
        fontsize=12,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94), h_pad=3.0, w_pad=2.0)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_interval_panel(records, initial_ids, colors, grid_shape, axis, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    setup = _section_setup(grid_shape, axis)
    section = setup["section"]
    initial_section = section(initial_ids)
    gray = _base_grayscale(initial_section, colors.shape[0])
    fig, axes = plt.subplots(2, 2, figsize=setup["figsize_interval"])
    for ax, record, label in zip(axes.flat, records, STAGE_LABELS):
        ids = section(record["orientation_ids"])
        occupancy = section(record["occupancy"])
        interval_seed = section(record["interval_seed"])
        alpha = 1.0 - onp.exp(-OCCUPANCY_ALPHA_SCALE * occupancy)
        image = (1.0 - alpha[..., None]) * gray + alpha[..., None] * colors[ids]
        ax.imshow(
            image,
            origin="lower",
            interpolation="nearest",
            aspect="auto",
            extent=(0.0, setup["horizontal_size"], 0.0, setup["vertical_size"]),
        )
        _scatter_soft(
            ax,
            interval_seed,
            setup["horizontal_size"],
            setup["vertical_size"],
            SEED_VISUAL_THRESHOLD,
            marker="o",
            edge="black",
            face="black",
        )
        ax.set_xlim(*setup["x_limits"])
        ax.set_ylim(0.04, 0.10)
        ax.set_title(_stage_title(record, label, interval=True), fontsize=9)
        ax.set_xlabel(setup["xlabel"], fontsize=10)
        ax.set_ylabel("z (mm)", fontsize=10)
        ax.tick_params(labelsize=9)
    fig.suptitle(
        f"Pure-soft nucleation: zoomed {setup['name']}; "
        f"color alpha=1-exp(-{OCCUPANCY_ALPHA_SCALE:g} occupancy), "
        f"black=interval seed mass>{SEED_VISUAL_THRESHOLD:g}",
        fontsize=12,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94), h_pad=3.0, w_pad=2.0)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def render(forward, config, records, out_dir, elapsed, seed):
    figure_dir = os.path.join(out_dir, "figures")
    report_dir = os.path.join(out_dir, "reports")
    os.makedirs(figure_dir, exist_ok=True)
    os.makedirs(report_dir, exist_ok=True)
    colors = onp.clip(onp.asarray(forward.poly.unique_oris_rgb[2]), 0.0, 1.0)
    initial_ids = onp.asarray(np.argmax(forward.y0, axis=1), dtype=onp.int32)
    paths = {
        "xmid_interval": os.path.join(figure_dir, "pf_sim_ex2_pure_soft_ipf_xmid_interval_seed_yz_panel.png"),
        "xmid_stage": os.path.join(figure_dir, "pf_sim_ex2_pure_soft_ipf_xmid_yz_stage_panel.png"),
        "y47_interval": os.path.join(figure_dir, "pf_sim_ex2_pure_soft_ipf_y47_interval_seed_crop_panel.png"),
        "y47_stage": os.path.join(figure_dir, "pf_sim_ex2_pure_soft_ipf_y47_stage_panel.png"),
    }
    _plot_interval_panel(records, initial_ids, colors, forward.grid_shape, "xmid", paths["xmid_interval"])
    _plot_stage_panel(records, colors, forward.grid_shape, "xmid", paths["xmid_stage"])
    _plot_interval_panel(records, initial_ids, colors, forward.grid_shape, "y47", paths["y47_interval"])
    _plot_stage_panel(records, colors, forward.grid_shape, "y47", paths["y47_stage"])

    report = {
        "model": "pure soft differentiable nucleation",
        "scale": "full",
        "grid_shape": list(forward.grid_shape),
        "n_steps": N_STEPS,
        "seed": int(seed),
        "elapsed_seconds": float(elapsed),
        "vtu_written": False,
        "config": config._asdict(),
        "visualization": {
            "seed_threshold": SEED_VISUAL_THRESHOLD,
            "occupancy_threshold": OCCUPANCY_VISUAL_THRESHOLD,
            "occupancy_alpha_scale": OCCUPANCY_ALPHA_SCALE,
            "thresholds_affect_physics": False,
        },
        "stages": [
            {key: value for key, value in record.items() if not isinstance(value, onp.ndarray)}
            for record in records
        ],
        "figures": paths,
    }
    report_path = os.path.join(report_dir, "pf_sim_ex2_pure_soft_ipf_report.json")
    with open(report_path, "w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(f"saved four pure-soft IPF panels in {figure_dir}", flush=True)
    print(f"saved report {report_path}", flush=True)
    return paths, report_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stage-steps", type=int, nargs=4, default=DEFAULT_STEPS)
    ns = parser.parse_args()
    forward, config, records, elapsed = run_forward(tuple(ns.stage_steps), ns.seed)
    render(forward, config, records, ns.out_dir, elapsed, ns.seed)


if __name__ == "__main__":
    main()
