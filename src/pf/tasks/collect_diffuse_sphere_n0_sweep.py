"""Run a CRN full-size N0 sweep for Gaussian diffuse-sphere nucleation."""
import argparse
import csv
import json
from pathlib import Path
import resource
import sys
import time

import jax
import jax.numpy as jnp
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from figures.icces_figs.plot_style import apply_relative_frame_style
from src.pf.calibration import data_alignment
from src.pf.gaussian_nucleation.ambbench_case0 import (
    N_STEPS,
    build_gaussian_case0_problem,
)
from src.pf.gaussian_nucleation.bank import summarize_gaussian_bank
from src.pf.gaussian_nucleation.config import GaussianModelParameters
from src.pf.gaussian_nucleation.crn_density import (
    REFERENCE_SITE_DENSITY_M3,
    build_nested_gaussian_bank,
)
from src.pf.gaussian_nucleation.diffuse_sphere.config import (
    GaussianDiffuseSphereConfig,
)
from src.pf.gaussian_nucleation.diffuse_sphere.stencil import (
    build_diffuse_sphere_stencil,
)
from src.pf.gaussian_nucleation.record_diffuse_sphere_full_trajectory import (
    _initialize_record,
    _make_chunk_runner,
)
from src.pf.gaussian_nucleation.solver import make_gaussian_stepper
from src.pf.tasks.analyze_vgg_boundary_statistics import (
    EXPERIMENTAL_MEAN_AGI_UM,
    align_hard_boundary,
    band_agi,
    directional_cld,
    global_boundary_intercept_density,
    hard_boundary_from_ids,
)


CHUNK = 75
PARAMETERS = GaussianModelParameters()
COARSE_DENSITIES_M3 = (
    1.0e13,
    2.0e13,
    4.0e13,
    8.0e13,
    1.6e14,
    2.65e14,
)


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _experimental_targets():
    bbox = data_alignment.DEFAULT_BBOX
    real_full, exp0, mask_roi, _ = data_alignment.load_real_and_mask(
        bbox
    )
    experimental = (
        data_alignment.crop(real_full, bbox) > 0.5
    ) & mask_roi
    _, cdf = directional_cld(experimental, mask_roi)
    return {
        "bbox": bbox,
        "mask_roi": mask_roi,
        "flip_surface_up": bool(exp0[0].sum() < exp0[-1].sum()),
        "agi_um": np.asarray(EXPERIMENTAL_MEAN_AGI_UM),
        "boundary_density_per_um": float(
            global_boundary_intercept_density(
                experimental, mask_roi
            )
        ),
        "cld_cdf": cdf,
    }


def _section_statistics(orientation_ids, targets):
    agi_rows = []
    density_rows = []
    cdf_rows = []
    for section in np.moveaxis(orientation_ids, 2, 0):
        boundary = hard_boundary_from_ids(section)
        aligned = align_hard_boundary(
            boundary,
            targets["bbox"],
            targets["mask_roi"],
            targets["flip_surface_up"],
        )
        agi_rows.append(band_agi(aligned, targets["mask_roi"]))
        density_rows.append(
            global_boundary_intercept_density(
                aligned, targets["mask_roi"]
            )
        )
        _, cdf = directional_cld(aligned, targets["mask_roi"])
        cdf_rows.append(cdf)
    agi = np.asarray(agi_rows)
    density = np.asarray(density_rows)
    cdf = np.asarray(cdf_rows)
    median_agi = np.median(agi, axis=0)
    median_density = float(np.median(density))
    median_cdf = np.median(cdf, axis=0)
    agi_relative_error = np.abs(
        median_agi - targets["agi_um"]
    ) / targets["agi_um"]
    density_relative_error = abs(
        median_density - targets["boundary_density_per_um"]
    ) / targets["boundary_density_per_um"]
    cld_cdf_l2 = float(
        np.mean(
            np.sqrt(
                np.mean(
                    (
                        median_cdf
                        - targets["cld_cdf"]
                    )
                    ** 2,
                    axis=1,
                )
            )
        )
    )
    morphology_score = float(
        np.mean(agi_relative_error)
        + density_relative_error
        + cld_cdf_l2 / 0.01
    )
    return {
        "section_count": int(agi.shape[0]),
        "agi_width_median_um": float(median_agi[0]),
        "agi_depth_median_um": float(median_agi[1]),
        "agi_width_q25_um": float(np.quantile(agi[:, 0], 0.25)),
        "agi_width_q75_um": float(np.quantile(agi[:, 0], 0.75)),
        "agi_depth_q25_um": float(np.quantile(agi[:, 1], 0.25)),
        "agi_depth_q75_um": float(np.quantile(agi[:, 1], 0.75)),
        "agi_mean_relative_error": float(
            np.mean(agi_relative_error)
        ),
        "boundary_density_median_per_um": median_density,
        "boundary_density_q25_per_um": float(
            np.quantile(density, 0.25)
        ),
        "boundary_density_q75_per_um": float(
            np.quantile(density, 0.75)
        ),
        "boundary_density_relative_error": float(
            density_relative_error
        ),
        "cld_mean_cdf_l2": cld_cdf_l2,
        "morphology_score": morphology_score,
    }


def _run_one(base_problem, density, bank_seed, sphere, targets):
    config = base_problem["config"]._replace(
        nucleation=base_problem["config"].nucleation._replace(
            site_density_m3=float(density)
        )
    )
    bank = build_nested_gaussian_bank(config, bank_seed)
    stencil = build_diffuse_sphere_stencil(config, bank, sphere)
    initialize, step = make_gaussian_stepper(
        config,
        bank,
        implantation="diffuse_sphere",
        diffuse_sphere_config=sphere,
    )
    initial_temperature = base_problem["temperature_at_step"](
        0, base_problem["thermal_parameters"]
    )
    record = _initialize_record(
        base_problem["initial_eta"],
        initial_temperature,
        initialize,
        stencil,
    )
    run_chunk = _make_chunk_runner(
        base_problem["temperature_at_step"],
        PARAMETERS,
        config,
        stencil,
        step,
        CHUNK,
    )
    started = time.perf_counter()
    for step_start in range(0, N_STEPS, CHUNK):
        record = run_chunk(
            record,
            base_problem["thermal_parameters"],
            jnp.asarray(step_start, dtype=jnp.int32),
        )
    jax.block_until_ready(record)
    elapsed = time.perf_counter() - started
    (
        raw_step,
        raw_temperature,
        implant_step,
        implant_temperature,
        capture_step,
        support_step,
        overlap_ever,
        q_max,
        final_eta,
    ) = jax.device_get(
        (
            record.raw_step,
            record.raw_temperature,
            record.implant_step,
            record.implant_temperature,
            record.capture_step,
            record.support_step,
            record.overlap_ever,
            record.q_max,
            record.state.eta,
        )
    )
    raw_step = np.asarray(raw_step)
    raw_temperature = np.asarray(raw_temperature)
    implant_step = np.asarray(implant_step)
    implant_temperature = np.asarray(implant_temperature)
    capture_step = np.asarray(capture_step)
    support_step = np.asarray(support_step)
    overlap_ever = np.asarray(overlap_ever, dtype=bool)
    final_eta = np.asarray(final_eta)
    valid_site = np.asarray(stencil.site_valid)
    accepted = valid_site & (implant_step >= 0)
    raw = valid_site & (raw_step >= 0)
    captured = valid_site & (capture_step >= 0)
    eta_squared = final_eta**2
    final_q = np.sum(eta_squared, axis=1)
    ordered = np.sort(eta_squared, axis=1)
    secondary_fraction = ordered[:, -2] / (final_q + 1e-12)
    mixed = overlap_ever & (secondary_fraction >= 0.1)
    mixed_low = mixed & (final_q >= 0.05) & (final_q < 0.5)
    mixed_solid = mixed & (final_q >= 0.5)

    accepted_indices = np.flatnonzero(accepted)
    accepted_cells = np.asarray(
        stencil.site_linear_indices
    )[accepted_indices]
    accepted_orientations = np.asarray(
        stencil.orientations
    )[accepted_indices]
    visible_centers = (
        eta_squared[
            accepted_cells, accepted_orientations
        ]
        >= 0.5
    )
    orientation_ids = np.argmax(final_eta, axis=1).astype(
        np.uint8
    ).reshape(config.grid_shape)
    morphology = _section_statistics(orientation_ids, targets)
    raw_temperatures = raw_temperature[raw]
    implant_temperatures = implant_temperature[accepted]
    raw_std = (
        float(np.std(raw_temperatures))
        if raw_temperatures.size >= 2
        else 0.0
    )
    implant_std = (
        float(np.std(implant_temperatures))
        if implant_temperatures.size >= 2
        else 0.0
    )
    temperature_retention = (
        implant_std / raw_std if raw_std > 0.0 else 0.0
    )
    memory_stats = jax.devices()[0].memory_stats()
    if memory_stats and "peak_bytes_in_use" in memory_stats:
        peak_memory_bytes = int(memory_stats["peak_bytes_in_use"])
        peak_memory_scope = "device"
    else:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_memory_bytes = int(
            peak if sys.platform == "darwin" else peak * 1024
        )
        peak_memory_scope = "process_ru_maxrss"
    finite = bool(np.all(np.isfinite(final_eta)))
    q_bound = bool(float(q_max) <= 1.0 + 1e-5)
    unresolved_count = int(
        np.count_nonzero(mixed_low) + np.count_nonzero(mixed_solid)
    )
    overlap_count = int(np.count_nonzero(overlap_ever))
    unresolved_overlap_fraction = float(
        unresolved_count / max(overlap_count, 1)
    )
    low_mixed_fraction = float(
        np.count_nonzero(mixed_low) / final_q.size
    )
    unresolved_domain_fraction = float(
        unresolved_count / final_q.size
    )
    eligible = bool(
        finite
        and q_bound
        and np.count_nonzero(visible_centers) > 0
        and unresolved_overlap_fraction < 0.1
        and unresolved_domain_fraction < 0.001
        and temperature_retention >= 0.8
    )
    report = {
        "site_density_m3": float(density),
        "bank_seed": int(bank_seed),
        "bank_summary": summarize_gaussian_bank(bank, config),
        "sphere_config": sphere._asdict(),
        "raw_event_count": int(np.count_nonzero(raw)),
        "actual_implant_event_count": int(np.count_nonzero(accepted)),
        "captured_before_implant_count": int(
            np.count_nonzero(captured)
        ),
        "visible_center_count": int(
            np.count_nonzero(visible_centers)
        ),
        "initial_nucleus_cell_count": int(
            np.count_nonzero(support_step >= 0)
        ),
        "overlap_cell_count": overlap_count,
        "mixed_low_cell_count": int(np.count_nonzero(mixed_low)),
        "mixed_solid_cell_count": int(
            np.count_nonzero(mixed_solid)
        ),
        "mixed_low_domain_fraction": low_mixed_fraction,
        "mixed_solid_domain_fraction": float(
            np.count_nonzero(mixed_solid) / final_q.size
        ),
        "unresolved_overlap_fraction": unresolved_overlap_fraction,
        "unresolved_domain_fraction": unresolved_domain_fraction,
        "raw_temperature_std_K": raw_std,
        "implant_temperature_std_K": implant_std,
        "temperature_std_retention": temperature_retention,
        "eta_all_finite": finite,
        "q_max": float(q_max),
        "q_bound_pass": q_bound,
        "eligible": eligible,
        "elapsed_seconds": elapsed,
        "peak_memory_bytes": peak_memory_bytes,
        "peak_memory_scope": peak_memory_scope,
        **morphology,
    }
    arrays = {
        "orientation_ids": orientation_ids,
        "q": final_q.reshape(config.grid_shape).astype(np.float32),
        "overlap_ever": overlap_ever.reshape(config.grid_shape),
        "mixed_low": mixed_low.reshape(config.grid_shape),
        "mixed_solid": mixed_solid.reshape(config.grid_shape),
    }
    return report, arrays


def _aggregate(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["site_density_m3"], []).append(row)
    summaries = []
    for density, group in sorted(groups.items()):
        scores = np.asarray(
            [row["morphology_score"] for row in group]
        )
        summaries.append(
            {
                "site_density_m3": float(density),
                "seed_count": len(group),
                "all_eligible": bool(
                    all(row["eligible"] for row in group)
                ),
                "eligible_seed_count": int(
                    sum(row["eligible"] for row in group)
                ),
                "score_median": float(np.median(scores)),
                "score_q25": float(np.quantile(scores, 0.25)),
                "score_q75": float(np.quantile(scores, 0.75)),
                "visible_centers_median": float(
                    np.median(
                        [row["visible_center_count"] for row in group]
                    )
                ),
                "implants_median": float(
                    np.median(
                        [
                            row["actual_implant_event_count"]
                            for row in group
                        ]
                    )
                ),
                "agi_width_median_um": float(
                    np.median(
                        [row["agi_width_median_um"] for row in group]
                    )
                ),
                "agi_depth_median_um": float(
                    np.median(
                        [row["agi_depth_median_um"] for row in group]
                    )
                ),
                "boundary_density_median_per_um": float(
                    np.median(
                        [
                            row["boundary_density_median_per_um"]
                            for row in group
                        ]
                    )
                ),
                "mixed_low_fraction_median": float(
                    np.median(
                        [
                            row["mixed_low_domain_fraction"]
                            for row in group
                        ]
                    )
                ),
            }
        )
    eligible = [
        row for row in summaries if row["all_eligible"]
    ]
    pool = eligible if eligible else summaries
    selected = min(pool, key=lambda row: row["score_median"])
    return summaries, selected, bool(eligible)


def _configure_plotting():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "DejaVu Sans",
                "sans-serif",
            ],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.fallback": "stix",
            "font.size": 7,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.grid": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def _plot(summary, targets, output):
    _configure_plotting()
    density = np.asarray(
        [row["site_density_m3"] for row in summary]
    )
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.3))
    axes = axes.ravel()
    axes[0].plot(
        density,
        [row["implants_median"] for row in summary],
        "o-",
        color="#355f8d",
        label="Implanted",
    )
    axes[0].plot(
        density,
        [row["visible_centers_median"] for row in summary],
        "s-",
        color="#c45a3c",
        label="Visible centers",
    )
    axes[0].set_ylabel("Event count")
    axes[0].legend()

    axes[1].plot(
        density,
        [row["agi_width_median_um"] for row in summary],
        "o-",
        color="#355f8d",
        label="Width",
    )
    axes[1].plot(
        density,
        [row["agi_depth_median_um"] for row in summary],
        "s-",
        color="#c45a3c",
        label="Depth",
    )
    axes[1].axhline(
        targets["agi_um"][0], color="#355f8d", linestyle="--"
    )
    axes[1].axhline(
        targets["agi_um"][1], color="#c45a3c", linestyle="--"
    )
    axes[1].set_ylabel("AGI (µm)")
    axes[1].legend()

    axes[2].plot(
        density,
        [
            row["boundary_density_median_per_um"]
            for row in summary
        ],
        "o-",
        color="#3f7d6c",
    )
    axes[2].axhline(
        targets["boundary_density_per_um"],
        color="#333333",
        linestyle="--",
    )
    axes[2].set_ylabel(r"Boundary density ($\mathrm{\mu m}^{-1}$)")

    axes[3].plot(
        density,
        [row["score_median"] for row in summary],
        "o-",
        color="#6f4e7c",
    )
    axes[3].fill_between(
        density,
        [row["score_q25"] for row in summary],
        [row["score_q75"] for row in summary],
        color="#6f4e7c",
        alpha=0.18,
        linewidth=0,
    )
    axes[3].set_ylabel("Morphology score")

    for index, axis in enumerate(axes):
        axis.set_xscale("log")
        axis.set_xlabel(r"$N_0$ (m$^{-3}$)")
        axis.text(
            -0.13,
            1.05,
            chr(ord("a") + index),
            transform=axis.transAxes,
            fontsize=10,
            fontweight="bold",
        )
    fig.tight_layout(w_pad=1.5, h_pad=1.4)
    apply_relative_frame_style(axes)
    fig.savefig(
        output.with_suffix(".png"),
        dpi=600,
        bbox_inches="tight",
    )
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def collect(out_dir, densities, seeds, sphere):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    for child in ("logs", "reports", "numpy", "figures"):
        (out_dir / child).mkdir(parents=True, exist_ok=True)
    targets = _experimental_targets()
    rows = []
    for seed in seeds:
        base_problem = build_gaussian_case0_problem(
            n_steps=N_STEPS,
            chunk=CHUNK,
            bank_seed=seed,
            implantation="single_cell",
        )
        for density in densities:
            print(
                f"N0 sweep seed={seed} density={density:.6e}",
                flush=True,
            )
            report, arrays = _run_one(
                base_problem,
                density,
                seed,
                sphere,
                targets,
            )
            run_name = (
                f"seed{seed:02d}_N0_"
                f"{density:.6e}".replace("+", "")
            )
            _write_json(
                out_dir / "reports" / f"{run_name}.json", report
            )
            np.savez_compressed(
                out_dir / "numpy" / f"{run_name}.npz", **arrays
            )
            rows.append(report)
            print(json.dumps(report), flush=True)
    summary, selected, has_fully_eligible = _aggregate(rows)
    _write_csv(out_dir / "reports" / "runs.csv", rows)
    _write_csv(out_dir / "reports" / "summary.csv", summary)
    aggregate = {
        "model": "Gaussian diffuse-sphere N0 CRN calibration",
        "densities_m3": [float(value) for value in densities],
        "bank_seeds": [int(seed) for seed in seeds],
        "experimental_targets": {
            "agi_width_um": float(targets["agi_um"][0]),
            "agi_depth_um": float(targets["agi_um"][1]),
            "boundary_density_per_um": targets[
                "boundary_density_per_um"
            ],
        },
        "sphere_config": sphere._asdict(),
        "has_fully_eligible_candidate": has_fully_eligible,
        "selected": selected,
        "summary": summary,
    }
    _write_json(out_dir / "reports" / "selection.json", aggregate)
    _plot(
        summary,
        targets,
        out_dir / "figures" / "n0_sweep",
    )
    print(json.dumps(aggregate, indent=2), flush=True)
    return aggregate


def _float_list(value):
    return tuple(float(item) for item in value.split(",") if item)


def _int_list(value):
    return tuple(int(item) for item in value.split(",") if item)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--densities",
        type=_float_list,
        default=COARSE_DENSITIES_M3,
    )
    parser.add_argument(
        "--bank-seeds", type=_int_list, default=(0,)
    )
    parser.add_argument("--radius-um", type=float, default=10.0)
    parser.add_argument("--closure-K", type=float, default=60.0)
    arguments = parser.parse_args()
    collect(
        arguments.out_dir,
        arguments.densities,
        arguments.bank_seeds,
        GaussianDiffuseSphereConfig(
            radius_um=arguments.radius_um,
            closure_undercooling_K=arguments.closure_K,
        ),
    )


if __name__ == "__main__":
    main()
