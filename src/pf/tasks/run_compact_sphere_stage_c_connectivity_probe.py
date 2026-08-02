"""Diagnose disconnected solidification in the compact-sphere Stage-C model."""
import argparse
import csv
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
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
from src.pf.gaussian_nucleation.compact_sphere.integrator import (
    make_subcycled_ac_integrator,
)
from src.pf.tasks.run_compact_sphere_stage_c import (
    CHUNK,
    N_STEPS,
    SOLID_Q_MIN,
)


KINETIC_SCALES = (5.5, 6.0)
AC_SUBSTEPS = 8
INTERFACE_WIDTH_UM = 4.0
RADIUS_UM = 5.0
SAMPLE_INTERVAL = 250
SNAPSHOT_STEPS = (3000, 5000, 7000, 10000)


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _classify(q, ever_liquid, shape):
    solid = np.asarray(q >= SOLID_Q_MIN).reshape(shape)
    melted = np.asarray(ever_liquid, dtype=bool).reshape(shape)
    labels, _ = ndimage.label(
        solid, structure=ndimage.generate_binary_structure(3, 1)
    )
    source_labels = np.unique(labels[solid & (~melted)])
    source_labels = source_labels[source_labels > 0]
    track_solid = solid & melted
    connected = np.isin(labels, source_labels) & track_solid
    disconnected = track_solid & (~connected)
    return solid, melted, connected, disconnected


def _metrics(
    step,
    q,
    dominant,
    ever_liquid,
    initial_orientation,
    shape,
    spacing_um,
    num_orientations,
):
    solid, melted, connected, disconnected = _classify(
        q, ever_liquid, shape
    )
    track_solid = solid & melted
    melted_count = int(np.count_nonzero(melted))
    solid_count = int(np.count_nonzero(track_solid))
    connected_count = int(np.count_nonzero(connected))
    disconnected_count = int(np.count_nonzero(disconnected))
    initial = np.asarray(initial_orientation).reshape(shape)
    dominant_field = np.asarray(dominant).reshape(shape)
    residual_mask = melted & (~solid)
    residual_q = np.asarray(q).reshape(shape)[residual_mask]
    source = solid & (~melted)
    source_distance_um = ndimage.distance_transform_edt(
        ~source, sampling=spacing_um
    )
    disconnected_distance = source_distance_um[disconnected]
    disconnected_initial = initial[disconnected]
    disconnected_dominant = dominant_field[disconnected]
    orientation_matches = int(
        np.count_nonzero(disconnected_dominant == disconnected_initial)
    )
    if disconnected_count:
        initial_frequency = np.bincount(
            disconnected_initial, minlength=num_orientations
        ) / disconnected_count
        dominant_frequency = np.bincount(
            disconnected_dominant, minlength=num_orientations
        ) / disconnected_count
        independent_match = float(
            np.sum(initial_frequency * dominant_frequency)
        )
        match_standard_deviation = np.sqrt(
            disconnected_count * independent_match * (1.0 - independent_match)
        )
        match_z_score = (
            orientation_matches - disconnected_count * independent_match
        ) / max(match_standard_deviation, 1e-30)
    else:
        independent_match = 0.0
        match_z_score = 0.0
    return {
        "step": int(step),
        "time_ms": float(step * 2e-7 * 1e3),
        "ever_liquid_cell_count": melted_count,
        "track_solid_cell_count": solid_count,
        "connected_track_cell_count": connected_count,
        "disconnected_track_cell_count": disconnected_count,
        "track_solid_fraction": solid_count / max(melted_count, 1),
        "connected_over_melted_fraction": connected_count
        / max(melted_count, 1),
        "disconnected_over_melted_fraction": disconnected_count
        / max(melted_count, 1),
        "connected_track_fraction": connected_count / max(solid_count, 1),
        "disconnected_initial_orientation_match_count": orientation_matches,
        "disconnected_initial_orientation_match_fraction": orientation_matches
        / max(disconnected_count, 1),
        "disconnected_independent_match_fraction": independent_match,
        "disconnected_orientation_match_z_score": float(match_z_score),
        "residual_cell_count": int(residual_q.size),
        "residual_q_min": float(np.min(residual_q))
        if residual_q.size
        else 0.0,
        "residual_q_median": float(np.median(residual_q))
        if residual_q.size
        else 0.0,
        "residual_q_p95": float(np.percentile(residual_q, 95.0))
        if residual_q.size
        else 0.0,
        "disconnected_source_distance_min_um": float(
            np.min(disconnected_distance)
        )
        if disconnected_count
        else 0.0,
        "disconnected_source_distance_median_um": float(
            np.median(disconnected_distance)
        )
        if disconnected_count
        else 0.0,
        "disconnected_source_distance_max_um": float(
            np.max(disconnected_distance)
        )
        if disconnected_count
        else 0.0,
    }, (solid, melted, connected, disconnected)


def _run_case(problem, kinetic_scale):
    model = problem["config"]
    sphere = CompactSphereConfig(
        radius_um=RADIUS_UM,
        interface_width_um=INTERFACE_WIDTH_UM,
        ac_substeps=AC_SUBSTEPS,
    )
    m_g, kappa_g = compact_sphere_interface_parameters(
        INTERFACE_WIDTH_UM
    )
    parameters = CompactSphereParameters(
        m_g=m_g,
        kappa_g=kappa_g,
        kinetic_scale=kinetic_scale,
        anisotropy_epsilon=0.0,
    )
    integrate = make_subcycled_ac_integrator(model, sphere)
    temperature_at_step = problem["temperature_at_step"]
    thermal = problem["thermal_parameters"]

    @jax.jit
    def run_chunk(eta, previous, ever_liquid, step_start):
        def thermal_step(carry, offset):
            values, temperature_previous, melted = carry
            current = jnp.reshape(
                temperature_at_step(step_start + offset + 1, thermal), (-1,)
            )
            values = integrate(values, temperature_previous, current, parameters)
            return (
                values,
                current,
                melted
                | (current >= model.nucleation.liquidus_temperature),
            ), None

        result, _ = jax.lax.scan(
            thermal_step,
            (eta, previous, ever_liquid),
            jnp.arange(CHUNK, dtype=jnp.int32),
        )
        return result

    eta = problem["initial_eta"]
    previous = jnp.reshape(temperature_at_step(0, thermal), (-1,))
    ever_liquid = jnp.zeros((eta.shape[0],), dtype=bool)
    shape = tuple(model.grid_shape)
    spacing_um = tuple(1000.0 * float(value) for value in model.spacing)
    initial_orientation = problem["initial_orientation_indices"]
    rows = []
    snapshots = {}
    final_fields = None
    for step_start in range(0, N_STEPS, CHUNK):
        eta, previous, ever_liquid = run_chunk(
            eta,
            previous,
            ever_liquid,
            jnp.asarray(step_start, dtype=jnp.int32),
        )
        step = step_start + CHUNK
        if step % SAMPLE_INTERVAL != 0:
            continue
        q_device = jnp.sum(eta**2, axis=1)
        eta_sum_device = jnp.sum(eta, axis=1)
        dominant_device = jnp.argmax(eta, axis=1).astype(jnp.int16)
        q, eta_sum, dominant, melted = jax.device_get(
            (q_device, eta_sum_device, dominant_device, ever_liquid)
        )
        row, fields = _metrics(
            step,
            np.asarray(q),
            np.asarray(dominant),
            np.asarray(melted),
            initial_orientation,
            shape,
            spacing_um,
            model.num_orientations,
        )
        row["kinetic_scale"] = kinetic_scale
        rows.append(row)
        if step in SNAPSHOT_STEPS:
            solid, melted_field, connected, disconnected = fields
            classification = np.zeros(shape, dtype=np.uint8)
            classification[melted_field & (~solid)] = 1
            classification[connected] = 2
            classification[disconnected] = 3
            snapshots[f"step_{step}_classification"] = classification
            snapshots[f"step_{step}_q"] = np.asarray(q, dtype=np.float32).reshape(
                shape
            )
        final_fields = (
            np.asarray(q, dtype=np.float32).reshape(shape),
            np.asarray(dominant, dtype=np.int16).reshape(shape),
            *fields,
        )
        final_eta_sum = np.asarray(eta_sum, dtype=np.float32).reshape(shape)
        print(json.dumps(row), flush=True)
    return rows, snapshots, final_fields, final_eta_sum, (m_g, kappa_g)


def _style():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.fallback": "stix",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 8,
            "axes.linewidth": 0.9,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": False,
            "ytick.right": False,
        }
    )


def _apply_frame(axes):
    for axis in axes:
        axis.grid(False)
        axis.tick_params(
            direction="in", top=False, right=False, width=0.99, colors="#222222"
        )
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_color("#222222")
            spine.set_linewidth(0.99)


def _plot(case_results, spacing_um, output_base):
    _style()
    colors = ("#D5D5D5", "#FFFFFF", "#3977A8", "#C84A43")
    cmap = ListedColormap(colors)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.8))
    for panel, (kinetic_scale, result) in enumerate(case_results.items()):
        q, dominant, solid, melted, connected, disconnected = result["final"]
        counts = np.count_nonzero(disconnected, axis=(0, 2))
        y_index = int(np.argmax(counts))
        classification = np.zeros(q.shape, dtype=np.uint8)
        classification[melted & (~solid)] = 1
        classification[connected] = 2
        classification[disconnected] = 3
        axis = axes[0, panel]
        axis.imshow(
            classification[:, y_index, :],
            origin="lower",
            interpolation="nearest",
            cmap=cmap,
            vmin=-0.5,
            vmax=3.5,
            extent=(
                0.0,
                q.shape[2] * spacing_um[2],
                0.0,
                q.shape[0] * spacing_um[0],
            ),
            aspect="equal",
        )
        axis.text(
            0.04,
            0.94,
            f"k = {kinetic_scale:g}; y = {(y_index + 0.5) * spacing_um[1]:.0f} µm",
            transform=axis.transAxes,
            ha="left",
            va="top",
            color="#222222",
            fontsize=8,
        )
        axis.set_xlabel("x (µm)")
        axis.set_ylabel("z (µm)")

    axis = axes[1, 0]
    line_colors = {5.5: "#3977A8", 6.0: "#D88432"}
    for kinetic_scale, result in case_results.items():
        rows = result["rows"]
        time_ms = [row["time_ms"] for row in rows]
        axis.plot(
            time_ms,
            [100.0 * row["connected_over_melted_fraction"] for row in rows],
            color=line_colors[kinetic_scale],
            linewidth=1.5,
            label=f"k = {kinetic_scale:g}, connected",
        )
        axis.plot(
            time_ms,
            [100.0 * row["disconnected_over_melted_fraction"] for row in rows],
            color=line_colors[kinetic_scale],
            linewidth=1.5,
            linestyle="--",
            label=f"k = {kinetic_scale:g}, disconnected",
        )
    axis.set_xlabel("Time (ms)")
    axis.set_ylabel("Melted volume (%)")
    axis.set_ylim(bottom=0.0)
    axis.legend(frameon=False, fontsize=7, loc="upper left")

    axis = axes[1, 1]
    for kinetic_scale, result in case_results.items():
        rows = result["rows"]
        values = np.asarray(
            [
                row["residual_q_median"]
                if row["residual_cell_count"] > 0
                and row["residual_q_median"] > 0.0
                else np.nan
                for row in rows
            ]
        )
        axis.semilogy(
            [row["time_ms"] for row in rows],
            values,
            color=line_colors[kinetic_scale],
            linewidth=1.5,
            label=f"k = {kinetic_scale:g}",
        )
    axis.axhline(SOLID_Q_MIN, color="#555555", linewidth=1.0, linestyle=":")
    axis.set_xlabel("Time (ms)")
    axis.set_ylabel("Residual q")
    axis.legend(frameon=False, fontsize=7, loc="lower right")

    labels = ("a", "b", "c", "d")
    for label, axis in zip(labels, axes.reshape(-1)):
        axis.text(
            -0.14,
            1.06,
            label,
            transform=axis.transAxes,
            fontsize=10,
            fontweight="bold",
            va="top",
            ha="left",
            color="#111111",
        )
    legend = [
        Patch(facecolor=colors[0], edgecolor="#444444", label="Never melted"),
        Patch(facecolor=colors[1], edgecolor="#444444", label="Melted, q < 0.5"),
        Patch(facecolor=colors[2], edgecolor="#444444", label="Connected solid"),
        Patch(facecolor=colors[3], edgecolor="#444444", label="Disconnected solid"),
    ]
    fig.legend(
        handles=legend,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=4,
        frameon=False,
        fontsize=7,
    )
    fig.subplots_adjust(
        left=0.10, right=0.98, bottom=0.10, top=0.90, wspace=0.28, hspace=0.34
    )
    _apply_frame(axes.reshape(-1))
    fig.savefig(output_base.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def run(out_dir):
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
        radius_um=RADIUS_UM,
        interface_width_um=INTERFACE_WIDTH_UM,
        ac_substeps=AC_SUBSTEPS,
    )
    problem = build_compact_sphere_case0_problem(
        n_steps=N_STEPS,
        chunk=CHUNK,
        proposal_density_m3=0.0,
        sphere_config=sphere,
    )
    shape = tuple(problem["config"].grid_shape)
    spacing_um = tuple(
        1000.0 * float(value) for value in problem["config"].spacing
    )
    started = time.perf_counter()
    all_rows = []
    case_results = {}
    summaries = []
    for kinetic_scale in KINETIC_SCALES:
        (
            rows,
            snapshots,
            final_fields,
            final_eta_sum,
            interface_parameters,
        ) = _run_case(problem, kinetic_scale)
        all_rows.extend(rows)
        final_row = rows[-1]
        first_disconnected = next(
            (
                row
                for row in rows
                if row["disconnected_track_cell_count"] > 0
            ),
            None,
        )
        summary = {
            "kinetic_scale": kinetic_scale,
            "first_disconnected_step": first_disconnected["step"]
            if first_disconnected
            else -1,
            "first_disconnected_time_ms": first_disconnected["time_ms"]
            if first_disconnected
            else -1.0,
            **{
                key: value
                for key, value in final_row.items()
                if key not in ("step", "time_ms", "kinetic_scale")
            },
        }
        summaries.append(summary)
        q, dominant, solid, melted, connected, disconnected = final_fields
        np.savez_compressed(
            numpy_dir / f"stage_c_k{kinetic_scale:g}_fields.npz",
            q=q,
            eta_sum=final_eta_sum,
            dominant=dominant,
            initial_orientation=np.asarray(
                problem["initial_orientation_indices"], dtype=np.int16
            ).reshape(shape),
            ever_liquid=melted,
            connected=connected,
            disconnected=disconnected,
            **snapshots,
        )
        case_results[kinetic_scale] = {
            "rows": rows,
            "final": final_fields,
        }
    _write_csv(reports / "connectivity_timeline.csv", all_rows)
    m_g, kappa_g = compact_sphere_interface_parameters(INTERFACE_WIDTH_UM)
    report = {
        "diagnostic": "compact-sphere Stage-C connectivity",
        "complete": True,
        "initial_hypothesis": (
            "Nonzero orientation memory in melted cells regrows away from the "
            "substrate-connected columnar front."
        ),
        "orientation_memory_test": (
            "Compare final same-cell initial/dominant orientation matches in "
            "disconnected solid with the independent match probability from "
            "their empirical orientation marginals; require a positive z-score "
            "above 3 for direct local-memory evidence."
        ),
        "direct_local_orientation_memory_supported": any(
            row["disconnected_orientation_match_z_score"] > 3.0
            for row in summaries
        ),
        "grid_shape": shape,
        "spacing_um": spacing_um,
        "n_steps": N_STEPS,
        "sample_interval": SAMPLE_INTERVAL,
        "kinetic_scales": KINETIC_SCALES,
        "ac_substeps": AC_SUBSTEPS,
        "interface_width_um": INTERFACE_WIDTH_UM,
        "radius_um": RADIUS_UM,
        "m_g": m_g,
        "kappa_g": kappa_g,
        "summaries": summaries,
        "elapsed_seconds": time.perf_counter() - started,
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
    }
    (reports / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    _plot(
        case_results,
        spacing_um,
        figures / "stage_c_connectivity_probe",
    )
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    arguments = parser.parse_args()
    run(arguments.out_dir)


if __name__ == "__main__":
    main()
