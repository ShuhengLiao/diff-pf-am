"""Run the gated compact-sphere population-density scan."""
import argparse
import csv
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from src.pf.gaussian_nucleation.compact_sphere.ambbench_case0 import (
    build_compact_sphere_case0_problem,
)
from src.pf.gaussian_nucleation.compact_sphere.config import (
    CompactSphereConfig,
    CompactSphereParameters,
    compact_sphere_interface_parameters,
)
from src.pf.gaussian_nucleation.compact_sphere.solver import (
    make_compact_sphere_stepper,
)
from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    build_compact_sphere_stencil,
)
from src.pf.tasks.run_compact_sphere_stage_d import _run_control
from src.pf.tasks.run_compact_sphere_stage_c_indicator_sweep import (
    SOLID_PHI_MIN,
    solid_phase_indicator,
)


DENSITIES_M3 = (2e13, 4e13, 7e13, 1e14)
SEEDS = (0, 1, 2, 3)
N_STEPS = 10000
CHUNK = 50
SOLID_Q_MIN = 0.5


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _first_batch_liquid_fraction(
    new_events,
    support_cells,
    eta_before_event,
    ever_liquid,
    q_write_max,
):
    q_before_event = jnp.sum(eta_before_event**2, axis=1)
    writable_liquid_cells = jnp.sum(
        ever_liquid & (q_before_event < q_write_max)
    )
    return jnp.where(
        new_events > 0,
        new_events
        * support_cells
        / jnp.maximum(writable_liquid_cells, 1),
        0.0,
    )


def _run_population(
    problem, sphere, parameters, n_steps=N_STEPS, chunk=CHUNK
):
    model = problem["config"]
    bank = problem["bank"]
    initialize, step = make_compact_sphere_stepper(model, bank, sphere)
    stencil = build_compact_sphere_stencil(model, bank, sphere)
    temperature_at_step = problem["temperature_at_step"]
    thermal = problem["thermal_parameters"]
    support_cells = jnp.sum(stencil.target_valid[0].astype(jnp.int32))

    @jax.jit
    def run_chunk(
        state,
        ever_liquid,
        maximum_batch_fraction,
        event_count,
        event_temperature_sum,
        event_temperature_squared_sum,
        step_start,
    ):
        def thermal_step(carry, offset):
            (
                values,
                melted,
                max_fraction,
                count,
                temperature_sum,
                temperature_squared_sum,
            ) = carry
            current = temperature_at_step(step_start + offset + 1, thermal)
            current_flat = jnp.reshape(current, (-1,))
            melted_next = melted | (
                current_flat >= model.nucleation.liquidus_temperature
            )
            eta_before_event = values.eta
            values, diagnostic = step(values, current, parameters)
            event = diagnostic.threshold.event_hard
            event_float = event.astype(values.eta.dtype)
            new_events = jnp.sum(event_float)
            batch_fraction = _first_batch_liquid_fraction(
                new_events,
                support_cells,
                eta_before_event,
                melted_next,
                sphere.q_write_max,
            )
            site_temperature = current_flat[stencil.site_linear_indices]
            return (
                values,
                melted_next,
                jnp.maximum(max_fraction, batch_fraction),
                count + new_events,
                temperature_sum + jnp.sum(event_float * site_temperature),
                temperature_squared_sum
                + jnp.sum(event_float * site_temperature**2),
            ), None

        result, _ = jax.lax.scan(
            thermal_step,
            (
                state,
                ever_liquid,
                maximum_batch_fraction,
                event_count,
                event_temperature_sum,
                event_temperature_squared_sum,
            ),
            jnp.arange(chunk, dtype=jnp.int32),
        )
        return result

    state = initialize(
        problem["initial_eta"], temperature_at_step(0, thermal)
    )
    temperature_dtype = temperature_at_step(0, thermal).dtype
    ever_liquid = jnp.zeros((state.eta.shape[0],), dtype=bool)
    maximum_batch_fraction = jnp.asarray(0.0, dtype=state.eta.dtype)
    event_count = jnp.asarray(0.0, dtype=state.eta.dtype)
    event_temperature_sum = jnp.asarray(0.0, dtype=temperature_dtype)
    event_temperature_squared_sum = jnp.asarray(
        0.0, dtype=temperature_dtype
    )
    for step_start in range(0, n_steps, chunk):
        (
            state,
            ever_liquid,
            maximum_batch_fraction,
            event_count,
            event_temperature_sum,
            event_temperature_squared_sum,
        ) = run_chunk(
            state,
            ever_liquid,
            maximum_batch_fraction,
            event_count,
            event_temperature_sum,
            event_temperature_squared_sum,
            jnp.asarray(step_start, dtype=jnp.int32),
        )
    return jax.device_get(
        (
            state,
            ever_liquid,
            maximum_batch_fraction,
            event_count,
            event_temperature_sum,
            event_temperature_squared_sum,
        )
    ), stencil


def _equiaxed_mask(eta, control_eta, fired, stencil, shape):
    q = np.sum(eta**2, axis=1).reshape(shape)
    phi = solid_phase_indicator(eta, np).reshape(shape)
    dominant = np.argmax(eta, axis=1).reshape(shape)
    flat_equiaxed = np.zeros((eta.shape[0],), dtype=bool)
    targets = np.asarray(stencil.target_cell_indices)
    valid = np.asarray(stencil.target_valid)
    orientations = np.asarray(stencil.orientations)
    fired_indices = np.flatnonzero(fired)
    structure = ndimage.generate_binary_structure(3, 1)
    for orientation in np.unique(orientations[fired_indices]):
        orientation = int(orientation)
        difference = eta[:, orientation] ** 2 - control_eta[:, orientation] ** 2
        candidate = (
            (phi.reshape(-1) >= SOLID_PHI_MIN)
            & (dominant.reshape(-1) == orientation)
            & (difference > 0.05)
        ).reshape(shape)
        labels, _ = ndimage.label(candidate, structure=structure)
        sources = []
        for site_id in fired_indices[orientations[fired_indices] == orientation]:
            sources.extend(
                labels.reshape(-1)[targets[site_id][valid[site_id]]].tolist()
            )
        source_labels = np.unique(np.asarray(sources, dtype=int))
        source_labels = source_labels[source_labels > 0]
        flat_equiaxed |= np.isin(labels, source_labels).reshape(-1)
    return flat_equiaxed.reshape(shape), q, phi, dominant


def _columnar_mask(final_solid, ever_liquid, equiaxed):
    labels, _ = ndimage.label(
        final_solid, structure=ndimage.generate_binary_structure(3, 1)
    )
    source_labels = np.unique(labels[final_solid & (~ever_liquid)])
    source_labels = source_labels[source_labels > 0]
    connected = np.isin(labels, source_labels)
    return connected & ever_liquid & final_solid & (~equiaxed)


def _contact_count(left, right):
    count = 0
    for axis in range(3):
        left_slice = [slice(None)] * 3
        right_slice = [slice(None)] * 3
        left_slice[axis] = slice(None, -1)
        right_slice[axis] = slice(1, None)
        a = left[tuple(left_slice)]
        b = right[tuple(right_slice)]
        count += int(np.count_nonzero(a & b))
        count += int(np.count_nonzero(b & a))
    return count


def _run_one(
    out_dir,
    density,
    seed,
    sphere,
    parameters,
    control_eta,
    n_steps=N_STEPS,
    chunk=CHUNK,
    save_fields=True,
):
    problem = build_compact_sphere_case0_problem(
        n_steps=n_steps,
        chunk=chunk,
        bank_seed=seed,
        proposal_density_m3=density,
        sphere_config=sphere,
    )
    plt.close("all")
    (result, stencil) = _run_population(
        problem, sphere, parameters, n_steps=n_steps, chunk=chunk
    )
    (
        state,
        ever_liquid,
        maximum_batch_fraction,
        event_count,
        event_temperature_sum,
        event_temperature_squared_sum,
    ) = result
    eta = np.asarray(state.eta)
    ever_liquid = np.asarray(ever_liquid, dtype=bool).reshape(
        tuple(problem["config"].grid_shape)
    )
    fired = np.asarray(state.hard.fired, dtype=bool)
    equiaxed, q, phi, dominant = _equiaxed_mask(
        eta,
        control_eta,
        fired,
        stencil,
        tuple(problem["config"].grid_shape),
    )
    final_solid = phi >= SOLID_PHI_MIN
    track_solid = final_solid & ever_liquid
    columnar = _columnar_mask(final_solid, ever_liquid, equiaxed)
    denominator = max(np.count_nonzero(track_solid), 1)
    equiaxed_track = equiaxed & track_solid
    equiaxed_fraction = float(np.count_nonzero(equiaxed_track) / denominator)
    columnar_fraction = float(np.count_nonzero(columnar) / denominator)
    final_solid_fraction = float(
        np.count_nonzero(track_solid) / max(np.count_nonzero(ever_liquid), 1)
    )
    count = float(np.asarray(event_count))
    mean_temperature = float(np.asarray(event_temperature_sum)) / max(count, 1.0)
    variance = max(
        float(np.asarray(event_temperature_squared_sum)) / max(count, 1.0)
        - mean_temperature**2,
        0.0,
    )
    event_temperature_std = float(np.sqrt(variance))
    contacts = _contact_count(equiaxed_track, columnar)
    row = {
        "proposal_density_m3": density,
        "bank_seed": seed,
        **problem["bank_summary"],
        "fired_site_count": int(np.count_nonzero(fired)),
        "captured_site_count": int(np.count_nonzero(np.asarray(state.hard.captured))),
        "event_temperature_mean_K": mean_temperature,
        "event_temperature_std_K": event_temperature_std,
        "event_temperature_std_retention": event_temperature_std
        / parameters.std_undercooling_K,
        "maximum_first_batch_liquid_fraction": float(
            np.asarray(maximum_batch_fraction)
        ),
        "final_track_solid_fraction": final_solid_fraction,
        "equiaxed_track_fraction": equiaxed_fraction,
        "columnar_track_fraction": columnar_fraction,
        "equiaxed_columnar_contact_count": contacts,
        "q_max": float(np.max(q)),
        "finite": bool(np.all(np.isfinite(eta))),
        "solid_phase_indicator": "clip(sum_i eta_i, 0, 1)",
        "solid_phi_min": SOLID_PHI_MIN,
    }
    row["pass"] = bool(
        row["accepted_count"] > 0
        and row["fired_site_count"] > 0
        and row["finite"]
        and row["q_max"] <= 1.0 + 1e-5
        and final_solid_fraction >= 0.5
        and equiaxed_fraction >= 0.1
        and columnar_fraction >= 0.1
        and contacts > 0
        and row["maximum_first_batch_liquid_fraction"] <= 0.25
        and row["event_temperature_std_retention"] >= 0.5
    )
    if save_fields:
        np.savez_compressed(
            out_dir / f"seed{seed:02d}_N0_{density:.6e}.npz",
            q=q.astype(np.float32),
            phi=phi.astype(np.float32),
            dominant=dominant.astype(np.int16),
            ever_liquid=ever_liquid,
            equiaxed=equiaxed,
            columnar=columnar,
        )
    return row


def _select(rows):
    summaries = []
    for density in DENSITIES_M3:
        subset = [row for row in rows if row["proposal_density_m3"] == density]
        all_pass = len(subset) == len(SEEDS) and all(row["pass"] for row in subset)
        summaries.append(
            {
                "proposal_density_m3": density,
                "all_seeds_pass": all_pass,
                "effective_density_median_m3": float(
                    np.median([row["effective_density_m3"] for row in subset])
                ),
                "equiaxed_fraction_median": float(
                    np.median([row["equiaxed_track_fraction"] for row in subset])
                ),
                "columnar_fraction_median": float(
                    np.median([row["columnar_track_fraction"] for row in subset])
                ),
            }
        )
    eligible = [row for row in summaries if row["all_seeds_pass"]]
    selected = (
        min(
            eligible,
            key=lambda row: (
                abs(row["equiaxed_fraction_median"] - 0.5),
                row["proposal_density_m3"],
            ),
        )
        if eligible
        else None
    )
    return summaries, selected


def _plot(rows, output_base):
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 8,
            "axes.linewidth": 0.88,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "xtick.direction": "in",
            "ytick.direction": "in",
        }
    )
    fig, axis = plt.subplots(figsize=(3.5, 2.65))
    axis.axhline(
        0.1,
        color="#222222",
        linestyle="--",
        linewidth=1.0,
        label="Stage E minimum",
    )
    for seed in SEEDS:
        subset = sorted(
            (row for row in rows if row["bank_seed"] == seed),
            key=lambda row: row["effective_density_m3"],
        )
        axis.plot(
            [row["effective_density_m3"] / 1e13 for row in subset],
            [row["equiaxed_track_fraction"] for row in subset],
            marker="o",
            linewidth=1.2,
            markersize=4,
            alpha=0.8,
            label=f"Seed {seed}",
        )
    axis.set_xlabel(r"Effective density ($10^{13}$ m$^{-3}$)")
    axis.set_ylabel("Equiaxed fraction")
    axis.set_ylim(0.0, 0.12)
    axis.grid(False)
    axis.legend(frameon=False, fontsize=7)
    axis.tick_params(top=False, right=False)
    for spine in axis.spines.values():
        spine.set_color("#222222")
        spine.set_linewidth(0.88)
    fig.tight_layout()
    fig.savefig(output_base.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def run(
    out_dir,
    interface_width_um,
    radius_um,
    kinetic_scale,
    ac_substeps,
):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    reports = out_dir / "reports"
    numpy_dir = out_dir / "numpy"
    figures = out_dir / "figures"
    reports.mkdir(parents=True, exist_ok=True)
    numpy_dir.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    sphere = CompactSphereConfig(
        radius_um=radius_um,
        interface_width_um=interface_width_um,
        ac_substeps=ac_substeps,
    )
    m_g, kappa_g = compact_sphere_interface_parameters(interface_width_um)
    parameters = CompactSphereParameters(
        m_g=m_g,
        kappa_g=kappa_g,
        kinetic_scale=kinetic_scale,
        anisotropy_epsilon=0.0,
    )
    control_problem = build_compact_sphere_case0_problem(
        n_steps=N_STEPS,
        chunk=CHUNK,
        proposal_density_m3=0.0,
        sphere_config=sphere,
    )
    started = time.perf_counter()
    control_eta, _ = _run_control(control_problem, sphere, parameters)
    control_eta = np.asarray(control_eta)
    rows = []
    for density in DENSITIES_M3:
        for seed in SEEDS:
            row = _run_one(
                numpy_dir,
                density,
                seed,
                sphere,
                parameters,
                control_eta,
            )
            rows.append(row)
            print(json.dumps(row), flush=True)
    summaries, selected = _select(rows)
    report = {
        "stage": "E",
        "model": "compact-sphere Case-0 population scan",
        "pass": selected is not None,
        "selected": selected,
        "summaries": summaries,
        "interface_width_um": interface_width_um,
        "radius_um": radius_um,
        "kinetic_scale": kinetic_scale,
        "ac_substeps": ac_substeps,
        "solid_phase_indicator": "clip(sum_i eta_i, 0, 1)",
        "solid_phi_min": SOLID_PHI_MIN,
        "m_g": m_g,
        "kappa_g": kappa_g,
        "elapsed_seconds": time.perf_counter() - started,
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
    }
    _write_csv(reports / "population_rows.csv", rows)
    _write_csv(reports / "population_summaries.csv", summaries)
    (reports / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    _plot(rows, figures / "compact_sphere_density_scan")
    print(json.dumps(report, indent=2), flush=True)
    if not report["pass"]:
        raise SystemExit(5)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--interface-width-um", type=float, required=True)
    parser.add_argument("--radius-um", type=float, required=True)
    parser.add_argument("--kinetic-scale", type=float, required=True)
    parser.add_argument("--ac-substeps", type=int, required=True)
    arguments = parser.parse_args()
    run(
        arguments.out_dir,
        arguments.interface_width_um,
        arguments.radius_um,
        arguments.kinetic_scale,
        arguments.ac_substeps,
    )


if __name__ == "__main__":
    main()
