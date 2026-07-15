"""Replay the best VGG parameters and diagnose fragmented grains in the melt pool."""
import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as np
import matplotlib
import numpy as onp
from scipy import ndimage

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.pf.allen_cahn import make_allen_cahn_rhs
from src.pf.calibration.boundary import hard_boundary_from_ids
from src.pf.config import ModelParameters
from src.pf.solver import initialize_state, phase_field_step


DEFAULT_CALIBRATION = Path(
    "data/local_results/pf/vgg_soft_experimental_noclip_lr0p01_iter300/"
    "reports/calibration.json"
)


def _best_row(calibration):
    return min(calibration["history"], key=lambda row: row["soft_vgg_loss"])


def _liquidus_temperature(config):
    value = getattr(config.nucleation, "liquidus_temperature", None)
    return config.material.melting_temperature if value is None else value


def _make_forward(problem, seed):
    config = problem["config"]
    temperature_at_step = problem["temperature_at_step"]
    thermal_parameters = np.asarray(problem["thermal_parameters"])
    initial_eta = problem["initial_eta"]
    n_steps = int(problem["n_steps"])
    rhs = make_allen_cahn_rhs(config)
    liquidus = _liquidus_temperature(config)
    initial_state = initialize_state(
        initial_eta,
        temperature_at_step(0, thermal_parameters),
        jax.random.PRNGKey(seed),
        config,
    )
    initial_seed_any = np.zeros((initial_eta.shape[0],), dtype=bool)

    def simulate(parameters):
        def step(carry, step_id):
            state, seed_any = carry
            temperature = temperature_at_step(step_id + 1, thermal_parameters)
            next_state, diagnostics = phase_field_step(
                state,
                temperature,
                parameters,
                config,
                step_id + 1,
                rhs,
            )
            seed = diagnostics.seed_hard
            candidate = diagnostics.candidate_hard
            undercooling = liquidus - np.reshape(temperature, (-1,))
            seed_count = np.sum(seed.astype(np.float32))
            candidate_count = np.sum(candidate.astype(np.float32))
            seed_undercooling_sum = np.sum(
                np.where(seed, undercooling, 0.0)
            )
            seed_undercooling_min = np.min(
                np.where(seed, undercooling, np.inf)
            )
            seed_undercooling_max = np.max(
                np.where(seed, undercooling, -np.inf)
            )
            stats = np.stack(
                (
                    np.sum(diagnostics.new_episode.astype(np.float32)),
                    candidate_count,
                    seed_count,
                    np.sum(diagnostics.nucleus_hard.astype(np.float32)),
                    np.sum(diagnostics.truncated_seed_hard.astype(np.float32)),
                    seed_undercooling_sum,
                    seed_undercooling_min,
                    seed_undercooling_max,
                )
            )
            return (next_state, seed_any | seed), stats

        return jax.lax.scan(
            step,
            (initial_state, initial_seed_any),
            np.arange(n_steps, dtype=np.int32),
        )

    return jax.jit(simulate)


def _component_statistics(orientation_ids, mask, boundary):
    structure = ndimage.generate_binary_structure(2, 1)
    areas = []
    for orientation in onp.unique(orientation_ids[mask]):
        labels, count = ndimage.label(
            mask & (orientation_ids == orientation), structure=structure
        )
        if count:
            areas.extend(onp.bincount(labels.ravel())[1:].tolist())
    areas = onp.asarray(areas, dtype=onp.int64)
    masked_cells = int(mask.sum())
    return {
        "melted_slice_cells": masked_cells,
        "orientation_components": int(areas.size),
        "unique_orientation_ids": int(onp.unique(orientation_ids[mask]).size),
        "component_area_mean_cells": float(areas.mean()) if areas.size else 0.0,
        "component_area_median_cells": float(onp.median(areas)) if areas.size else 0.0,
        "component_area_p90_cells": float(onp.percentile(areas, 90)) if areas.size else 0.0,
        "components_le_4_cells": int(onp.sum(areas <= 4)),
        "components_le_9_cells": int(onp.sum(areas <= 9)),
        "fraction_components_le_9_cells": (
            float(onp.mean(areas <= 9)) if areas.size else 0.0
        ),
        "fraction_melted_cells_in_components_le_9": (
            float(areas[areas <= 9].sum() / max(masked_cells, 1))
        ),
        "hard_boundary_density_in_melted_slice": (
            float(boundary[mask].mean()) if masked_cells else 0.0
        ),
    }


def _summarize_case(name, output, problem, elapsed_seconds):
    (state, seed_any), step_stats = jax.device_get(output)
    config = problem["config"]
    nz, ny, nx = config.grid_shape
    x_slice = nx // 2
    eta = onp.asarray(state.eta).reshape(
        nz, ny, nx, config.num_orientations
    )
    orientation_ids = onp.argmax(eta[:, :, x_slice], axis=-1)
    melted = onp.asarray(state.hard.melted_any).reshape(nz, ny, nx)
    nucleus = onp.asarray(state.hard.nucleus_any).reshape(nz, ny, nx)
    seed_grid = onp.asarray(seed_any).reshape(nz, ny, nx)
    boundary = onp.asarray(hard_boundary_from_ids(orientation_ids))
    stats = onp.asarray(step_stats)
    seed_count_by_step = stats[:, 2]
    seed_steps = onp.flatnonzero(seed_count_by_step > 0.0)
    total_seeds = float(seed_count_by_step.sum())
    finite_seed_min = stats[:, 6][onp.isfinite(stats[:, 6])]
    finite_seed_max = stats[:, 7][onp.isfinite(stats[:, 7])]
    melted_count = int(melted.sum())
    nucleus_count = int(nucleus.sum())
    summary = {
        "name": name,
        "elapsed_seconds": float(elapsed_seconds),
        "melted_cells_3d": melted_count,
        "nucleus_cells_3d": nucleus_count,
        "nucleus_fraction_of_domain": float(nucleus.mean()),
        "nucleus_coverage_of_melted_cells": float(
            onp.sum(nucleus & melted) / max(melted_count, 1)
        ),
        "seed_centers_3d": int(seed_grid.sum()),
        "summed_seed_events": int(total_seeds),
        "nucleus_cells_per_seed": float(nucleus_count / max(total_seeds, 1.0)),
        "new_liquid_episodes_cell_count": int(stats[:, 0].sum()),
        "candidate_cell_steps": int(stats[:, 1].sum()),
        "truncated_seed_events": int(stats[:, 4].sum()),
        "first_seed_step": int(seed_steps[0] + 1) if seed_steps.size else None,
        "last_seed_step": int(seed_steps[-1] + 1) if seed_steps.size else None,
        "steps_with_seed_events": int(seed_steps.size),
        "maximum_seeds_in_one_step": int(seed_count_by_step.max()),
        "seed_undercooling_mean_K": (
            float(stats[:, 5].sum() / total_seeds) if total_seeds else None
        ),
        "seed_undercooling_min_K": (
            float(finite_seed_min.min()) if finite_seed_min.size else None
        ),
        "seed_undercooling_max_K": (
            float(finite_seed_max.max()) if finite_seed_max.size else None
        ),
        "nucleus_coverage_of_melted_slice": float(
            onp.sum(nucleus[:, :, x_slice] & melted[:, :, x_slice])
            / max(int(melted[:, :, x_slice].sum()), 1)
        ),
        **_component_statistics(
            orientation_ids, melted[:, :, x_slice], boundary
        ),
    }
    arrays = {
        "orientation_ids": orientation_ids,
        "melted_slice": melted[:, :, x_slice],
        "nucleus_slice": nucleus[:, :, x_slice],
        "seed_slice": seed_grid[:, :, x_slice],
        "hard_boundary": boundary,
        "step_stats": stats,
    }
    return summary, arrays


def _orientation_rgb(ids, colors):
    return onp.rot90(colors[ids], 2)


def _save_figure(path, legacy_volume, corrected_si, no_nucleation, problem, dt):
    colors = onp.asarray(problem["poly"].unique_oris_rgb)[2]
    if colors.max() > 1.0:
        colors = colors / 255.0
    panels = (
        _orientation_rgb(legacy_volume["orientation_ids"], colors),
        _orientation_rgb(corrected_si["orientation_ids"], colors),
        _orientation_rgb(no_nucleation["orientation_ids"], colors),
        onp.rot90(legacy_volume["hard_boundary"], 2),
        onp.rot90(corrected_si["hard_boundary"], 2),
    )
    titles = (
        r"legacy volume ($\times 10^9$)",
        "corrected SI",
        "CNT disabled",
        "legacy hard boundary",
        "corrected-SI boundary",
    )
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.5))
    for axis, image, title in zip(axes.flat[:5], panels, titles):
        axis.imshow(image, cmap="gray" if image.ndim == 2 else None)
        axis.set_title(title, fontsize=13)
        axis.set_xticks([])
        axis.set_yticks([])

    legacy_mask = onp.rot90(legacy_volume["melted_slice"], 2)
    corrected_mask = onp.rot90(corrected_si["melted_slice"], 2)
    no_nuc_mask = onp.rot90(no_nucleation["melted_slice"], 2)
    axes[0, 0].contour(legacy_mask, levels=[0.5], colors="cyan", linewidths=0.8)
    axes[0, 1].contour(corrected_mask, levels=[0.5], colors="cyan", linewidths=0.8)
    axes[0, 2].contour(no_nuc_mask, levels=[0.5], colors="cyan", linewidths=0.8)
    seed_y, seed_x = onp.nonzero(onp.rot90(legacy_volume["seed_slice"], 2))
    axes[0, 0].scatter(seed_x, seed_y, s=7, facecolors="none", edgecolors="white")

    stats = legacy_volume["step_stats"]
    seed_counts = stats[:, 2]
    steps = onp.arange(seed_counts.size) + 1
    time_us = steps * dt * 1e6
    seed_steps = seed_counts > 0.0
    mean_undercooling = onp.divide(
        stats[:, 5],
        seed_counts,
        out=onp.full_like(seed_counts, onp.nan),
        where=seed_steps,
    )
    axis = axes[1, 2]
    axis.plot(time_us, seed_counts, color="tab:blue", linewidth=1.0)
    axis.set_title("legacy seed events", fontsize=13)
    axis.set_xlabel("time (microseconds)", fontsize=10)
    axis.set_ylabel("seed centers / step", color="tab:blue", fontsize=10)
    axis.tick_params(axis="both", labelsize=9)
    axis.tick_params(axis="y", labelcolor="tab:blue")
    axis.grid(alpha=0.25)
    twin = axis.twinx()
    twin.scatter(
        time_us[seed_steps],
        mean_undercooling[seed_steps],
        s=5,
        color="tab:red",
        alpha=0.5,
    )
    twin.set_ylabel("mean seed undercooling (K)", color="tab:red", fontsize=10)
    twin.tick_params(axis="y", labelcolor="tab:red", labelsize=9)
    fig.suptitle(
        "VGG best fragmentation: legacy volume versus corrected SI",
        fontsize=16,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run(calibration_path, out_dir, seed):
    from src.pf.calibration.ambbench_case0 import build_case0_problem

    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    best_row = _best_row(calibration)
    best_parameters = ModelParameters(
        m_g=best_row["m_g"],
        kappa_g=best_row["kappa_g"],
        rate_scale=best_row["rate_scale"],
    )
    legacy_volume_parameters = best_parameters._replace(
        rate_scale=best_parameters.rate_scale * 1e9
    )
    no_nucleation_parameters = best_parameters._replace(rate_scale=1e-30)
    config_data = calibration["config"]
    problem = build_case0_problem(config_data["n_steps"], config_data["chunk"])
    simulate = _make_forward(problem, seed)

    results = {}
    arrays = {}
    for name, parameters in (
        ("best_legacy_mm_volume_equivalent", legacy_volume_parameters),
        ("best_corrected_si_volume", best_parameters),
        ("best_no_nucleation", no_nucleation_parameters),
    ):
        start = time.time()
        output = simulate(parameters)
        jax.block_until_ready(output)
        summary, case_arrays = _summarize_case(
            name, output, problem, time.time() - start
        )
        results[name] = summary
        arrays[name] = case_arrays
        print(
            f"{name}: seeds={summary['seed_centers_3d']} "
            f"nucleus/melted={summary['nucleus_coverage_of_melted_cells']:.6f} "
            f"components={summary['orientation_components']}",
            flush=True,
        )

    base = calibration["base_parameters"]
    width_ratio = onp.sqrt(
        (best_parameters.kappa_g / best_parameters.m_g)
        / (base["kappa_g"] / base["m_g"])
    )
    energy_ratio = onp.sqrt(
        (best_parameters.kappa_g * best_parameters.m_g)
        / (base["kappa_g"] * base["m_g"])
    )
    report = {
        "source_calibration": str(calibration_path),
        "calibration_seed": int(seed),
        "best_iteration": int(best_row["iteration"]),
        "best_soft_vgg_loss": float(best_row["soft_vgg_loss"]),
        "best_parameters": best_parameters._asdict(),
        "base_parameters": base,
        "model_temperatures_K": {
            "phase_field": float(problem["config"].material.melting_temperature),
            "cnt_liquidus": float(_liquidus_temperature(problem["config"])),
        },
        "legacy_mm_volume_intensity_factor": 1e9,
        "source_run_final_logged": {
            "hard_nucleus_fraction": calibration["history"][-1][
                "hard_nucleus_fraction"
            ],
            "melted_fraction": calibration["history"][-1]["melted_fraction"],
        },
        "interface_scaling_proxies": {
            "sqrt_kappa_over_m_relative_to_base": float(width_ratio),
            "sqrt_kappa_times_m_relative_to_base": float(energy_ratio),
        },
        "cases": results,
    }

    figure_dir = out_dir / "figures"
    report_dir = out_dir / "reports"
    numpy_dir = out_dir / "numpy"
    figure_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    numpy_dir.mkdir(parents=True, exist_ok=True)
    figure_path = figure_dir / "best_fragmentation_diagnostic.png"
    report_path = report_dir / "best_fragmentation_diagnostic.json"
    numpy_path = numpy_dir / "best_fragmentation_diagnostic.npz"
    _save_figure(
        figure_path,
        arrays["best_legacy_mm_volume_equivalent"],
        arrays["best_corrected_si_volume"],
        arrays["best_no_nucleation"],
        problem,
        problem["config"].dt,
    )
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    onp.savez(
        numpy_path,
        **{
            f"{case}_{name}": value
            for case, case_arrays in arrays.items()
            for name, value in case_arrays.items()
        },
    )
    print(f"saved {figure_path}")
    print(f"saved {report_path}")
    print(f"saved {numpy_path}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    namespace = parse_args()
    run(namespace.calibration, namespace.out_dir, namespace.seed)
