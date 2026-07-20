"""Render pure-soft and hard-forward sections from the current phase-field model."""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.allen_cahn import make_get_T
from src.checkpoint import remat_scan
from src.pf.allen_cahn import allen_cahn_step, make_allen_cahn_rhs
from src.pf.calibration.boundary import hard_boundary_from_ids, soft_boundary_from_probs
from src.pf.nucleation import soft
from src.pf.nucleation.common import episode_draws, liquid_fields, nucleation_intensity
from src.pf.orientations import build_orientation_bank
from src.pf.solver import initialize_state
from src.pf.state import HardNucleationState, PFState
from src.pf.tasks import design_power


DEFAULT_OUT_DIR = Path("data/local_results/pf/soft_hard_nucleation_section")
DEFAULT_SECTION_Y = 47
BOUNDARY_BETA = 100.0


def make_pure_soft_simulator(temperature_at_step, n_steps, config, chunk=50):
    """Advance the current soft-nucleation update as the forward PF trajectory."""
    rhs = make_allen_cahn_rhs(config)

    def simulate(initial_eta, process_inputs, parameters, rng_key):
        state = initialize_state(
            initial_eta,
            temperature_at_step(0, process_inputs),
            rng_key,
            config,
        )

        def step_fn(carry, step_id):
            step_number = step_id + 1
            temperature_next = jnp.reshape(
                temperature_at_step(step_number, process_inputs), (-1,)
            )
            eta_ac = allen_cahn_step(
                carry.eta,
                carry.temperature_prev,
                parameters,
                config,
                rhs=rhs,
            )
            q, liquid_hard, liquid_soft = liquid_fields(eta_ac, config)
            new_episode = liquid_hard & (~carry.hard.liquid_prev)
            episode_ready = jnp.where(
                new_episode, True, carry.hard.episode_ready
            )
            threshold_draw, orientation_draw, priority_draw = episode_draws(
                carry.rng_key,
                step_number,
                q.shape,
                config.num_orientations,
                eta_ac.dtype,
            )
            threshold = jnp.where(
                new_episode, threshold_draw, carry.hard.event_threshold
            )
            raw_orientation = jnp.where(
                new_episode, orientation_draw, carry.hard.orientation_draw
            )
            priority = jnp.where(new_episode, priority_draw, carry.hard.priority)
            local_orientation = jnp.argmax(eta_ac, axis=1).astype(jnp.int32)
            nucleus_orientation = raw_orientation + (
                raw_orientation >= local_orientation
            ).astype(jnp.int32)
            orientation_onehot = jax.nn.one_hot(
                nucleus_orientation,
                config.num_orientations,
                dtype=eta_ac.dtype,
            )
            _, soft_intensity = nucleation_intensity(
                temperature_next, parameters, config
            )
            eta_soft, soft_state, _ = soft.step(
                eta_ac,
                carry.soft,
                episode_ready,
                new_episode,
                liquid_soft,
                q,
                temperature_next,
                threshold,
                priority,
                orientation_onehot,
                soft_intensity,
                config,
            )
            solidified = q >= config.nucleation.solid_q_min
            scheduler = HardNucleationState(
                episode_ready=episode_ready & (~solidified),
                liquid_prev=liquid_hard,
                event_threshold=threshold,
                orientation_draw=raw_orientation,
                priority=priority,
                hazard=carry.hard.hazard,
                melted_any=carry.hard.melted_any | liquid_hard,
                nucleus_any=carry.hard.nucleus_any,
            )
            return PFState(
                eta=eta_soft,
                temperature_prev=temperature_next,
                rng_key=carry.rng_key,
                hard=scheduler,
                soft=soft_state,
            )

        return remat_scan(step_fn, state, int(n_steps), int(chunk))

    return simulate


def build_problem():
    poly, initial_eta, hard_simulate = design_power.build_problem()
    centroids = np.asarray(poly.mesh.cell_centers().points)
    temperature_model = make_get_T(
        centroids,
        design_power.P_MAX,
        design_power.VELOCITY,
        alpha=design_power.ALPHA,
        rho=design_power.RHO,
        cp=design_power.CP,
        total_time=design_power.TOTAL_TIME,
        t_off=design_power.T_OFF,
        dt=design_power.DT,
        integral_steps=design_power.INTEGRAL_STEPS,
        z_surface=design_power.H,
        y_track=0.5 * design_power.W,
        x_start=design_power.X_START,
        T0=design_power.T_AMBIENT,
        axes=design_power.HEAT_AXES,
    )

    def temperature_at_step(step, power_schedule):
        return temperature_model(
            step * design_power.DT,
            design_power.POWER_FRACTION,
            0.0,
            0.0,
            power_schedule,
        )

    config = design_power.model_config()
    pure_soft_simulate = make_pure_soft_simulator(
        temperature_at_step,
        design_power.N_STEPS,
        config,
        chunk=50,
    )
    return initial_eta, hard_simulate, pure_soft_simulate, config


def section_from_eta(eta, section_y):
    return eta.reshape(
        design_power.NZ,
        design_power.NY,
        design_power.NX,
        design_power.NUM_ORIENTATIONS,
    )[:, section_y, :, :]


def soft_boundary_from_section(eta_section):
    norm = jnp.maximum(
        jnp.linalg.norm(eta_section, axis=-1, keepdims=True), 1e-3
    )
    probabilities = jax.nn.softmax(
        BOUNDARY_BETA * eta_section / norm, axis=-1
    )
    return soft_boundary_from_probs(probabilities)


def render(soft_boundary, hard_boundary, section_y, out_path):
    x_start, x_stop = 15, 225
    z_start, z_stop = 0, design_power.NZ
    extent = (
        x_start * design_power.L / design_power.NX,
        x_stop * design_power.L / design_power.NX,
        z_start * design_power.H / design_power.NZ,
        z_stop * design_power.H / design_power.NZ,
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6), sharex=True, sharey=True)
    for axis, values, title in zip(
        axes,
        (soft_boundary, hard_boundary),
        ("Soft", "Hard"),
    ):
        axis.imshow(
            values[z_start:z_stop, x_start:x_stop],
            origin="lower",
            interpolation="nearest",
            aspect="auto",
            cmap="gray_r",
            vmin=0.0,
            vmax=1.0,
            extent=extent,
        )
        axis.set_title(title)
        axis.set_xlabel("x (mm)")
    axes[0].set_ylabel("z (mm)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def render_ipf_z(soft_orientation_ids, hard_orientation_ids, out_path):
    x_start, x_stop = 15, 225
    z_start, z_stop = 0, design_power.NZ
    extent = (
        x_start * design_power.L / design_power.NX,
        x_stop * design_power.L / design_power.NX,
        z_start * design_power.H / design_power.NZ,
        z_stop * design_power.H / design_power.NZ,
    )
    colors = build_orientation_bank(
        design_power.NUM_ORIENTATIONS, seed=1
    ).ipf_z_colors
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6), sharex=True, sharey=True)
    for axis, orientation_ids, title in zip(
        axes,
        (soft_orientation_ids, hard_orientation_ids),
        ("Soft", "Hard"),
    ):
        axis.imshow(
            colors[orientation_ids[z_start:z_stop, x_start:x_stop]],
            origin="lower",
            interpolation="nearest",
            aspect="auto",
            extent=extent,
        )
        axis.set_title(title)
        axis.set_xlabel("x (mm)")
    axes[0].set_ylabel("z (mm)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def render_soft_nucleation_occupancy(
    soft_boundary, soft_nucleus_occupancy, out_path
):
    x_start, x_stop = 15, 225
    z_start, z_stop = 0, design_power.NZ
    extent = (
        x_start * design_power.L / design_power.NX,
        x_stop * design_power.L / design_power.NX,
        z_start * design_power.H / design_power.NZ,
        z_stop * design_power.H / design_power.NZ,
    )
    occupancy = soft_nucleus_occupancy[z_start:z_stop, x_start:x_stop]
    boundary = soft_boundary[z_start:z_stop, x_start:x_stop]
    fig, axis = plt.subplots(figsize=(6.6, 3.6))
    image = axis.imshow(
        occupancy,
        origin="lower",
        interpolation="nearest",
        aspect="auto",
        extent=extent,
        cmap="magma",
        vmin=0.0,
        vmax=max(float(np.max(occupancy)), 1e-6),
    )
    axis.imshow(
        np.ma.masked_less(boundary, 0.5),
        origin="lower",
        interpolation="nearest",
        aspect="auto",
        extent=extent,
        cmap="gray_r",
        vmin=0.0,
        vmax=1.0,
        alpha=0.32,
    )
    axis.set_title("Soft nucleation")
    axis.set_xlabel("x (mm)")
    axis.set_ylabel("z (mm)")
    colorbar = fig.colorbar(image, ax=axis, pad=0.025)
    colorbar.set_label("Accumulated nucleus occupancy")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run(seed=0, section_y=DEFAULT_SECTION_Y, out_dir=DEFAULT_OUT_DIR):
    if not 0 <= section_y < design_power.NY:
        raise ValueError(f"section_y must be in [0, {design_power.NY})")
    out_dir = Path(out_dir)
    for name in ("numpy", "reports", "figures"):
        (out_dir / name).mkdir(parents=True, exist_ok=True)

    initial_eta, hard_simulate, pure_soft_simulate, config = build_problem()
    time_grid = (
        jnp.arange(design_power.N_STEPS + 1, dtype=jnp.float32)
        * design_power.DT
    )
    power = design_power.power_ground_truth(time_grid)
    parameters = design_power.DEFAULT_PARAMETERS
    rng_key = jax.random.PRNGKey(seed)

    start = time.time()
    soft_state = pure_soft_simulate(initial_eta, power, parameters, rng_key)
    soft_section = section_from_eta(soft_state.eta, section_y)
    soft_nucleus_occupancy = np.asarray(
        soft_state.soft.nucleus_occupancy.reshape(
            design_power.NZ, design_power.NY, design_power.NX
        )[:, section_y, :]
    )
    soft_ids = jnp.argmax(soft_state.eta, axis=1).astype(jnp.int16)
    soft_ids.block_until_ready()
    soft_seconds = time.time() - start
    del soft_state
    start = time.time()
    hard_state = hard_simulate(initial_eta, power, parameters, rng_key)
    hard_section = section_from_eta(hard_state.eta, section_y)
    hard_ids = jnp.argmax(hard_state.eta, axis=1).astype(jnp.int16)
    hard_ids.block_until_ready()
    hard_seconds = time.time() - start
    del hard_state

    soft_section_np = np.asarray(soft_section)
    hard_section_np = np.asarray(hard_section)
    soft_ids_np = np.asarray(soft_ids)
    hard_ids_np = np.asarray(hard_ids)
    soft_section_ids = soft_ids_np.reshape(
        design_power.NZ, design_power.NY, design_power.NX
    )[:, section_y, :]
    hard_section_ids = hard_ids_np.reshape(
        design_power.NZ, design_power.NY, design_power.NX
    )[:, section_y, :]
    soft_boundary = np.asarray(
        soft_boundary_from_section(jnp.asarray(soft_section_np))
    )
    hard_boundary = np.asarray(hard_boundary_from_ids(hard_section_ids))

    np.savez_compressed(
        out_dir / "numpy" / f"soft_hard_section_y{section_y}.npz",
        power=np.asarray(power),
        soft_eta=soft_section_np,
        hard_eta=hard_section_np,
        soft_nucleus_occupancy=soft_nucleus_occupancy,
        soft_orientation_ids=soft_section_ids,
        hard_orientation_ids=hard_section_ids,
        soft_boundary=soft_boundary,
        hard_boundary=hard_boundary,
    )
    report = {
        "model": "current src.pf anisotropic Allen-Cahn with cube27 nucleation",
        "process": "power_ground_truth",
        "grid_shape": list(config.grid_shape),
        "num_orientations": config.num_orientations,
        "n_steps": design_power.N_STEPS,
        "seed": int(seed),
        "section_y_index": int(section_y),
        "section_y_mm": float((section_y + 0.5) * design_power.W / design_power.NY),
        "boundary_beta": BOUNDARY_BETA,
        "model_parameters": parameters._asdict(),
        "soft_hard_mismatch_whole_percent": float(
            100.0 * np.mean(soft_ids_np != hard_ids_np)
        ),
        "soft_hard_mismatch_section_percent": float(
            100.0 * np.mean(soft_section_ids != hard_section_ids)
        ),
        "soft_hard_boundary_mae_section": float(
            np.mean(np.abs(soft_boundary - hard_boundary))
        ),
        "soft_forward_seconds": float(soft_seconds),
        "hard_forward_seconds": float(hard_seconds),
    }
    report_path = out_dir / "reports" / "soft_hard_section.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    figure_path = out_dir / "figures" / "soft_hard_nucleation_section_y47.png"
    render(soft_boundary, hard_boundary, section_y, figure_path)
    ipf_figure_path = out_dir / "figures" / f"soft_hard_ipf_z_section_y{section_y}.png"
    render_ipf_z(soft_section_ids, hard_section_ids, ipf_figure_path)
    soft_nucleation_figure_path = (
        out_dir / "figures" / f"soft_nucleation_occupancy_section_y{section_y}.png"
    )
    render_soft_nucleation_occupancy(
        soft_boundary, soft_nucleus_occupancy, soft_nucleation_figure_path
    )
    print(json.dumps(report, indent=2), flush=True)
    print(f"figure={figure_path}", flush=True)
    print(f"ipf_figure={ipf_figure_path}", flush=True)
    print(f"soft_nucleation_figure={soft_nucleation_figure_path}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--section-y", type=int, default=DEFAULT_SECTION_Y)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    namespace = parser.parse_args()
    run(namespace.seed, namespace.section_y, namespace.out_dir)


if __name__ == "__main__":
    main()
