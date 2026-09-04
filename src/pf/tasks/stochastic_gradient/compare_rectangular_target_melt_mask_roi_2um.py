"""Compare rectangular and fixed Target-melt-masked Native-VGG ROIs.

Figure contract:
    Core conclusion: determine whether one fixed Target-defined melt-pool mask
        makes the loss separate a poor constant-power baseline from the closer
        12-DoF B-spline fit more clearly than the production rectangular ROI.
    Evidence: matched Native-VGG components plus exact rectangular/masked
        boundary-map panels for Target, baseline, and B-spline fit.
    Archetype/backend/export: image plate plus quant, Python/matplotlib,
        editable SVG/PDF plus 600 dpi PNG.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from figures.icces_figs.plot_style import apply_relative_frame_style
from src.pf.tasks.stochastic_gradient import (
    evaluate_bspline_hard_target_reachability_2um as reachability,
)

plt.switch_backend("Agg")


EXPECTED_REACHABILITY_SHA256 = (
    "e002c09ff76410546a3a4461769416530534e694687dba943e0a7aad7b1f565d"
)
EXPECTED_REACHABILITY_COMMIT = "ef6436eaca673ad8812a11b5cfd1a8856b056481"
STATE_ORDER = ("target", "constant_190_W_baseline", "bspline_fit")
STATE_LABELS = {
    "target": "Target",
    "constant_190_W_baseline": "Constant 190 W",
    "bspline_fit": "B-spline fit",
}
MODE_ORDER = ("rectangular", "target_melt_masked")
MODE_LABELS = {
    "rectangular": "Rectangular ROI",
    "target_melt_masked": "Target-masked ROI",
}
FRAME_COLOR = "#202124"


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_reachability_inputs(path, *, expected_sha256=EXPECTED_REACHABILITY_SHA256):
    archive_path = Path(path).expanduser().resolve()
    observed_sha256 = _sha256(archive_path)
    if observed_sha256 != expected_sha256:
        raise RuntimeError(
            "reachability archive SHA256 changed: "
            f"expected {expected_sha256}, observed {observed_sha256}"
        )
    states = reachability.load_reachability_archive(
        archive_path,
        expected_shape=reachability.EXPECTED_SHAPE_ZYX,
    )
    checks = {
        "source_commit": str(states["source_commit"])
        == EXPECTED_REACHABILITY_COMMIT,
        "target_source_commit": str(states["target_source_commit"])
        == reachability.TARGET_SOURCE_COMMIT,
        "bbox": states["fixed_observation_bbox"]
        == reachability.FIXED_OBSERVATION_BBOX,
        "boundary_shape": states["soft_boundaries"].shape
        == (2, *reachability.EXPECTED_BOUNDARY_SHAPE),
        "baseline_shape": states["baseline_boundary"].shape
        == reachability.EXPECTED_BOUNDARY_SHAPE,
        "normalizers": bool(
            np.isclose(
                float(states["S0"]),
                reachability.EXPECTED_S0,
                rtol=0.0,
                atol=1.0e-12,
            )
            and np.isclose(
                float(states["C0"]),
                reachability.EXPECTED_C0,
                rtol=0.0,
                atol=1.0e-12,
            )
        ),
    }
    if not all(checks.values()):
        raise RuntimeError(f"reachability input contract changed: {checks}")
    states["sha256"] = observed_sha256
    return states


def target_melt_cell_mask(states):
    """Return the fixed Target liquidus-crossing support inside the bbox."""
    shape = tuple(int(value) for value in states["shape_zyx"])
    xz_index = int(states["xz_index"])
    z0, z1, x0, x1 = (
        int(value) for value in states["fixed_observation_bbox"]
    )
    maximum_temperature = np.asarray(states["maximum_temperature"])
    if maximum_temperature.shape != (2, int(np.prod(shape))):
        raise ValueError("maximum_temperature does not match the retained states")
    target_maximum_xz = maximum_temperature[0].reshape(shape)[:, xz_index, :]
    target_melted_xz = target_maximum_xz >= float(states["liquidus_temperature"])
    support = np.asarray(target_melted_xz[z0:z1, x0:x1], dtype=bool)
    expected_shape = (z1 - z0, x1 - x0)
    if support.shape != expected_shape or not np.any(support):
        raise RuntimeError(
            f"invalid Target melt-pool support: shape={support.shape}, "
            f"occupied={int(np.count_nonzero(support))}"
        )
    return support


def edge_centered_union_support(cell_support):
    """Map melted cells to the union of their closed edge-grid footprints."""
    cells = np.asarray(cell_support, dtype=bool)
    if cells.ndim != 2 or not np.any(cells):
        raise ValueError("cell_support must be a nonempty two-dimensional mask")
    nz, nx = cells.shape
    support = np.zeros((2 * nz + 1, 2 * nx + 1), dtype=bool)
    for z_offset in (0, 1, 2):
        for x_offset in (0, 1, 2):
            support[
                z_offset : z_offset + 2 * nz : 2,
                x_offset : x_offset + 2 * nx : 2,
            ] |= cells
    return support


def boundary_maps(states):
    maps = {
        "target": np.asarray(states["soft_boundaries"][0], dtype=np.float32),
        "constant_190_W_baseline": np.asarray(
            states["baseline_boundary"], dtype=np.float32
        ),
        "bspline_fit": np.asarray(
            states["soft_boundaries"][1], dtype=np.float32
        ),
    }
    expected_shape = reachability.EXPECTED_BOUNDARY_SHAPE
    checks = {
        name: values.shape == expected_shape
        and bool(np.all(np.isfinite(values)))
        and float(np.min(values)) >= 0.0
        and float(np.max(values)) <= 1.0
        for name, values in maps.items()
    }
    if not all(checks.values()):
        raise RuntimeError(f"invalid retained boundary maps: {checks}")
    return maps


def apply_fixed_mask(boundaries, edge_support):
    support = np.asarray(edge_support, dtype=bool)
    masked = {}
    for name in STATE_ORDER:
        values = np.asarray(boundaries[name], dtype=np.float32)
        if values.shape != support.shape:
            raise ValueError(
                f"{name} boundary shape {values.shape} differs from mask "
                f"shape {support.shape}"
            )
        result = np.where(support, values, np.float32(0.0))
        if np.any(result[~support] != 0.0) or not np.array_equal(
            result[support], values[support]
        ):
            raise RuntimeError(f"fixed-mask application failed for {name}")
        masked[name] = result
    return masked


def _components_against_target(target_boundary, boundaries):
    from src.pf.ss316l_design.roi_vgg_design import configure_vgg_target
    from src.pf.vgg_design import vgg_bridge

    configure_vgg_target(
        target_boundary,
        device="cpu",
        vertical_flip=True,
        preprocessing="native",
    )
    return {
        name: vgg_bridge.components_np(values[None, ...])
        for name, values in boundaries.items()
    }


def evaluate_vgg_ab(boundaries, edge_support, S0, C0):
    masked = apply_fixed_mask(boundaries, edge_support)
    mode_boundaries = {
        "rectangular": boundaries,
        "target_melt_masked": masked,
    }
    losses = {}
    for mode in MODE_ORDER:
        values = mode_boundaries[mode]
        components = _components_against_target(values["target"], values)
        losses[mode] = {
            name: reachability.compose_native_vgg_loss(
                components[name]["style"],
                components[name]["content"],
                S0,
                C0,
            )
            for name in STATE_ORDER
        }
        target_total = losses[mode]["target"]["weighted_total"]
        if target_total > 1.0e-8:
            raise RuntimeError(
                f"Target self-loss is not zero under {mode}: {target_total}"
            )
    return losses, mode_boundaries


def comparison_metrics(losses):
    metrics = {}
    for mode in MODE_ORDER:
        baseline = losses[mode]["constant_190_W_baseline"]
        spline = losses[mode]["bspline_fit"]
        baseline_total = float(baseline["weighted_total"])
        spline_total = float(spline["weighted_total"])
        if not np.all(np.isfinite((baseline_total, spline_total))):
            raise RuntimeError(f"non-finite total loss under {mode}")
        if baseline_total <= 0.0:
            raise RuntimeError(f"baseline total must be positive under {mode}")
        metrics[mode] = {
            "baseline_minus_bspline_total": baseline_total - spline_total,
            "bspline_relative_improvement": (
                baseline_total - spline_total
            )
            / baseline_total,
            "baseline_to_bspline_ratio": baseline_total / spline_total,
            "style_gap": float(baseline["style_raw"] - spline["style_raw"]),
            "content_gap": float(
                baseline["content_raw"] - spline["content_raw"]
            ),
        }
    rectangular_gap = metrics["rectangular"]["baseline_minus_bspline_total"]
    masked_gap = metrics["target_melt_masked"][
        "baseline_minus_bspline_total"
    ]
    metrics["masked_vs_rectangular"] = {
        "absolute_gap_change": masked_gap - rectangular_gap,
        "gap_ratio": masked_gap / rectangular_gap,
        "relative_improvement_change": (
            metrics["target_melt_masked"]["bspline_relative_improvement"]
            - metrics["rectangular"]["bspline_relative_improvement"]
        ),
    }
    return metrics


def removed_boundary_energy(boundaries, edge_support):
    support = np.asarray(edge_support, dtype=bool)
    report = {}
    for name in STATE_ORDER:
        values = np.asarray(boundaries[name], dtype=np.float64)
        total = float(np.sum(values * values))
        outside = float(np.sum(values[~support] ** 2))
        report[name] = {
            "total_squared_boundary_energy": total,
            "outside_mask_squared_boundary_energy": outside,
            "outside_mask_energy_fraction": outside / total if total else 0.0,
        }
    return report


def _configure_style():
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
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "font.size": 7.0,
            "axes.labelsize": 7.5,
            "xtick.labelsize": 6.0,
            "ytick.labelsize": 6.0,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.grid": False,
        }
    )


def _style_axis(axis):
    axis.grid(False)
    axis.tick_params(
        axis="both",
        which="both",
        direction="in",
        color=FRAME_COLOR,
        top=False,
        right=False,
    )
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color(FRAME_COLOR)


def _save_figure(figure, png_path):
    destination = Path(png_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination.with_suffix(".svg"), facecolor="white")
    figure.savefig(destination.with_suffix(".pdf"), facecolor="white")
    figure.savefig(destination, dpi=600, facecolor="white")
    plt.close(figure)


def _physical_extent(states):
    z0, z1, x0, x1 = (
        int(value) for value in states["fixed_observation_bbox"]
    )
    dz_um, _, dx_um = (
        1000.0 * float(value) for value in states["spacing_mm"]
    )
    return (x0 * dx_um, x1 * dx_um, z0 * dz_um, z1 * dz_um)


def _draw_map(axis, values, extent):
    axis.imshow(
        np.asarray(values),
        origin="lower",
        extent=extent,
        cmap="gray",
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
        aspect="equal",
    )
    axis.set_xlim(extent[0], extent[1])
    axis.set_ylim(extent[2], extent[3])
    _style_axis(axis)


def render_target_mask_figure(states, boundaries, edge_support, path):
    _configure_style()
    extent = _physical_extent(states)
    target_masked = np.where(edge_support, boundaries["target"], 0.0)
    panels = (
        boundaries["target"],
        np.asarray(edge_support, dtype=np.float32),
        target_masked,
    )
    labels = (
        "Target rectangular ROI",
        "Fixed target melt mask",
        "Target masked ROI",
    )
    figure, axes = plt.subplots(
        1,
        3,
        figsize=(183.0 / 25.4, 42.0 / 25.4),
    )
    for index, (axis, values, label) in enumerate(
        zip(axes, panels, labels, strict=True)
    ):
        _draw_map(axis, values, extent)
        axis.text(
            0.5,
            1.08,
            label,
            transform=axis.transAxes,
            ha="center",
            va="bottom",
            fontsize=7.0,
            color=FRAME_COLOR,
        )
        axis.set_xlabel(r"$x$ (µm)")
        axis.set_ylabel(r"$z$ (µm)" if index == 0 else "")
        axis.tick_params(labelleft=index == 0)
    figure.subplots_adjust(left=0.065, right=0.995, bottom=0.24, top=0.78, wspace=0.13)
    apply_relative_frame_style(axes)
    _save_figure(figure, path)


def render_ab_figure(states, mode_boundaries, path):
    _configure_style()
    extent = _physical_extent(states)
    figure, axes = plt.subplots(
        3,
        2,
        figsize=(183.0 / 25.4, 82.0 / 25.4),
    )
    for row, state_name in enumerate(STATE_ORDER):
        for column, mode in enumerate(MODE_ORDER):
            axis = axes[row, column]
            _draw_map(axis, mode_boundaries[mode][state_name], extent)
            axis.tick_params(
                labelbottom=row == len(STATE_ORDER) - 1,
                labelleft=column == 0,
            )
            axis.set_xlabel(
                r"$x$ (µm)" if row == len(STATE_ORDER) - 1 else ""
            )
            axis.set_ylabel(r"$z$ (µm)" if column == 0 else "")
            if column == 0:
                axis.text(
                    -0.13,
                    0.5,
                    STATE_LABELS[state_name],
                    transform=axis.transAxes,
                    ha="right",
                    va="center",
                    rotation=90,
                    fontsize=7.0,
                    color=FRAME_COLOR,
                )
            if row == 0:
                axis.text(
                    0.5,
                    1.08,
                    MODE_LABELS[mode],
                    transform=axis.transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=7.0,
                    color=FRAME_COLOR,
                )
    figure.subplots_adjust(
        left=0.09,
        right=0.995,
        bottom=0.15,
        top=0.91,
        hspace=0.24,
        wspace=0.10,
    )
    apply_relative_frame_style(axes.ravel())
    _save_figure(figure, path)


def _jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value


def _atomic_json(path, payload):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, destination)


def evaluate(reachability_archive, output_dir, source_commit):
    states = load_reachability_inputs(reachability_archive)
    output = Path(output_dir).expanduser().resolve()
    figures = output / "figures"
    reports = output / "reports"
    figures.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    cells = target_melt_cell_mask(states)
    edge_support = edge_centered_union_support(cells)
    boundaries = boundary_maps(states)
    if edge_support.shape != reachability.EXPECTED_BOUNDARY_SHAPE:
        raise RuntimeError(
            f"edge-centered mask shape changed: {edge_support.shape}"
        )
    losses, mode_boundaries = evaluate_vgg_ab(
        boundaries,
        edge_support,
        float(states["S0"]),
        float(states["C0"]),
    )
    metrics = comparison_metrics(losses)

    target_mask_figure = figures / "target_melt_pool_mask.png"
    ab_figure = figures / "rectangular_vs_target_melt_mask_roi.png"
    render_target_mask_figure(
        states,
        boundaries,
        edge_support,
        target_mask_figure,
    )
    render_ab_figure(states, mode_boundaries, ab_figure)

    spacing_z_mm, _, spacing_x_mm = (
        float(value) for value in states["spacing_mm"]
    )
    summary = {
        "complete": True,
        "kind": "fixed Target-melt-mask versus rectangular Native-VGG ROI",
        "source_commit": str(source_commit),
        "input": {
            "reachability_archive": states["path"],
            "sha256": states["sha256"],
            "reachability_source_commit": str(states["source_commit"]),
            "target_source_commit": str(states["target_source_commit"]),
        },
        "configuration": {
            "fixed_observation_bbox": states["fixed_observation_bbox"],
            "boundary_shape": reachability.EXPECTED_BOUNDARY_SHAPE,
            "boundary_beta": reachability.BOUNDARY_BETA,
            "preprocessing": "native",
            "vertical_flip": True,
            "vgg_device": "cpu",
            "style_layers": ["conv2_1", "conv3_1"],
            "content_layers": ["conv5_2"],
            "S0": float(states["S0"]),
            "C0": float(states["C0"]),
            "style_weight": reachability.STYLE_WEIGHT,
            "content_weight": reachability.CONTENT_WEIGHT,
            "normalizers_recomputed": False,
            "physics_forward_calls": 0,
            "gradient_or_backward_calls": 0,
        },
        "target_mask": {
            "definition": (
                "Target center-XZ maximum_temperature >= liquidus_temperature"
            ),
            "candidate_dependent": False,
            "cell_to_edge_mapping": (
                "union of closed footprints of Target-melted cells on the "
                "existing doubled edge-centered grid"
            ),
            "cell_shape": cells.shape,
            "edge_shape": edge_support.shape,
            "melted_cell_count": int(np.count_nonzero(cells)),
            "cell_fraction": float(np.mean(cells)),
            "physical_area_um2": float(
                np.count_nonzero(cells)
                * (1000.0 * spacing_z_mm)
                * (1000.0 * spacing_x_mm)
            ),
            "edge_pixel_count": int(np.count_nonzero(edge_support)),
            "edge_fraction": float(np.mean(edge_support)),
        },
        "losses": losses,
        "comparisons": metrics,
        "removed_boundary_energy": removed_boundary_energy(
            boundaries, edge_support
        ),
        "outputs": {
            "target_mask_figure": {
                "png": target_mask_figure,
                "svg": target_mask_figure.with_suffix(".svg"),
                "pdf": target_mask_figure.with_suffix(".pdf"),
            },
            "ab_figure": {
                "png": ab_figure,
                "svg": ab_figure.with_suffix(".svg"),
                "pdf": ab_figure.with_suffix(".pdf"),
            },
        },
    }
    summary_path = reports / "target_melt_mask_roi_ab_summary.json"
    _atomic_json(summary_path, summary)

    for mode in MODE_ORDER:
        print(MODE_LABELS[mode], flush=True)
        for name in STATE_ORDER:
            values = losses[mode][name]
            print(
                f"  {STATE_LABELS[name]}: "
                f"Style={values['style_raw']:.10g} "
                f"Content={values['content_raw']:.10g} "
                f"WeightedStyle={values['weighted_style']:.10g} "
                f"WeightedContent={values['weighted_content']:.10g} "
                f"Total={values['weighted_total']:.10g}",
                flush=True,
            )
        print(
            "  baseline_to_bspline: "
            f"gap={metrics[mode]['baseline_minus_bspline_total']:.10g} "
            f"relative_improvement="
            f"{metrics[mode]['bspline_relative_improvement']:.10g}",
            flush=True,
        )
    print(
        "masked_vs_rectangular: "
        f"gap_ratio={metrics['masked_vs_rectangular']['gap_ratio']:.10g} "
        f"relative_improvement_change="
        f"{metrics['masked_vs_rectangular']['relative_improvement_change']:.10g}",
        flush=True,
    )
    print(f"target_mask_figure={target_mask_figure}", flush=True)
    print(f"ab_figure={ab_figure}", flush=True)
    print(f"summary={summary_path}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reachability-archive", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    arguments = parser.parse_args()
    evaluate(
        arguments.reachability_archive,
        arguments.output_dir,
        arguments.source_commit,
    )


if __name__ == "__main__":
    main()
