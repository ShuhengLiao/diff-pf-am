"""Evaluate one B-spline fit to the retained 600-to-100 W hard Target.

Figure contract:
    Core conclusion: test whether the best bounded 12-DoF cubic B-spline
        approximation can move the seed-2 Candidate morphology toward the
        retained seed-1 hard-switch Target.
    Evidence: one power-space fit and one matched Target/Candidate ROI plate.
    Archetype/backend/export: image plate plus quant, Python/matplotlib,
        600 dpi PNG only.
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
from scipy.optimize import lsq_linear

from figures.icces_figs.plot_style import apply_relative_frame_style
from src.pf.tasks.stochastic_gradient.diagnose_bspline_time_control_2um import (
    NUM_COEFFICIENTS,
    NUM_TIME_BINS,
    _build_basis,
)

SCHEMA_VERSION = 1
TARGET_SOURCE_COMMIT = "9c65f1a00d160f9c5c527aacd1a304f7c468ec8a"
TARGET_SHA256 = "c7f420fb5f9ea6dc4f3a36730dbb7186baa55393610fae637f2585c76a1e4ad7"
CANDIDATE_TESR_SHA256 = (
    "23711c80e8246d189be6f49fec68673aa219fc579af3af5a440813d34289c817"
)
BASELINE_SHA256 = "da63b7142364751add730c929f5ef738a9b0a5cb421dd164e14214e9a200c0a8"
NORMALIZER_SHA256 = (
    "672614a7b1219813c0370c85aed33d3f3556b2d1bc103eab4f3096220b483bbb"
)

TARGET_HIGH_POWER_W = 600.0
TARGET_LOW_POWER_W = 100.0
COEFFICIENT_MIN_W = 0.0
COEFFICIENT_MAX_W = 700.0
FIXED_VELOCITY_MM_PER_S = 700.0
TARGET_SEED = 1
CANDIDATE_SEED = 2
N_STEPS = 14167
CAPACITY = 16
Q_OCC_MAX = 0.1
MEAN_UNDERCOOLING_K = 8.0
STD_UNDERCOOLING_K = 4.0
BOUNDARY_BETA = 10.0
FIXED_OBSERVATION_BBOX = (0, 50, 4, 253)
EXPECTED_SHAPE_ZYX = (50, 100, 260)
EXPECTED_SPACING_MM = (0.002, 0.002, 0.002)
EXPECTED_XZ_INDEX = 50
EXPECTED_BOUNDARY_SHAPE = (101, 499)
EXPECTED_S0 = 27.35407257080078
EXPECTED_C0 = 37.7912483215332
STYLE_WEIGHT = 0.5
CONTENT_WEIGHT = 1.5

FRAME_COLOR = "#202124"
TARGET_COLOR = "#4D4D4D"
FIT_COLOR = "#2166AC"
CONTROL_COLOR = "#D55E00"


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
            "axes.labelsize": 8.0,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.5,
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


def _save_png(figure, path):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_sha256(path, expected, label):
    observed = _sha256(path)
    if observed != expected:
        raise RuntimeError(
            f"{label} SHA256 changed: expected {expected}, observed {observed}"
        )
    return observed


def _require_fields(archive, required, label):
    missing = [name for name in required if name not in archive.files]
    if missing:
        raise RuntimeError(f"{label} is missing fields {missing}")


def _target_schedule_checks(power):
    values = np.asarray(power, dtype=np.float32)
    return {
        "shape": values.shape == (NUM_TIME_BINS,),
        "front_67_bins_600_W": np.array_equal(
            values[:67], np.full(67, TARGET_HIGH_POWER_W, dtype=np.float32)
        ),
        "back_67_bins_100_W": np.array_equal(
            values[67:], np.full(67, TARGET_LOW_POWER_W, dtype=np.float32)
        ),
    }


def load_hard_target(
    path,
    *,
    expected_sha256=TARGET_SHA256,
    expected_shape=EXPECTED_SHAPE_ZYX,
):
    target_path = Path(path).expanduser().resolve()
    observed_sha256 = _validate_sha256(
        target_path, expected_sha256, "600-to-100 W Target archive"
    )
    required = (
        "eta",
        "maximum_temperature",
        "colors",
        "tau_active",
        "tau_visual",
        "P_active",
        "P_visual",
        "fixed_velocity_mm_per_s",
        "target_seed",
        "shape_zyx",
        "spacing_mm",
        "xz_index",
        "liquidus_temperature",
        "fixed_observation_bbox",
        "source_commit",
    )
    with np.load(target_path, allow_pickle=False) as archive:
        _require_fields(archive, required, "600-to-100 W Target archive")
        target = {name: np.asarray(archive[name]) for name in required}

    shape = tuple(int(value) for value in target["shape_zyx"])
    spacing = tuple(float(value) for value in target["spacing_mm"])
    bbox = tuple(int(value) for value in target["fixed_observation_bbox"])
    colors = np.asarray(target["colors"])
    eta = np.asarray(target["eta"])
    maximum_temperature = np.asarray(target["maximum_temperature"])
    schedule_checks = _target_schedule_checks(target["P_active"])
    checks = {
        **schedule_checks,
        "target_seed": int(target["target_seed"]) == TARGET_SEED,
        "velocity": float(target["fixed_velocity_mm_per_s"])
        == FIXED_VELOCITY_MM_PER_S,
        "shape_zyx": shape == tuple(expected_shape),
        "spacing_mm": np.allclose(
            spacing, EXPECTED_SPACING_MM, rtol=0.0, atol=1.0e-12
        ),
        "xz_index": int(target["xz_index"]) == EXPECTED_XZ_INDEX,
        "bbox": bbox == FIXED_OBSERVATION_BBOX,
        "source_commit": str(target["source_commit"]) == TARGET_SOURCE_COMMIT,
        "colors": colors.ndim == 2 and colors.shape[1] == 3,
        "eta_shape": eta.shape
        == (int(np.prod(shape)), int(colors.shape[0])),
        "maximum_temperature_shape": maximum_temperature.shape
        == (int(np.prod(shape)),),
        "fields_finite": bool(
            np.all(np.isfinite(eta))
            and np.all(np.isfinite(maximum_temperature))
            and np.all(np.isfinite(colors))
        ),
    }
    if not all(checks.values()):
        raise RuntimeError(f"invalid 600-to-100 W Target archive: {checks}")
    target.update(
        {
            "path": target_path,
            "sha256": observed_sha256,
            "shape_zyx": shape,
            "spacing_mm": spacing,
            "fixed_observation_bbox": bbox,
            "xz_index": int(target["xz_index"]),
            "liquidus_temperature": float(target["liquidus_temperature"]),
            "target_seed": int(target["target_seed"]),
            "fixed_velocity_mm_per_s": float(
                target["fixed_velocity_mm_per_s"]
            ),
            "source_commit": str(target["source_commit"]),
        }
    )
    return target


def load_baseline_boundary(path, *, expected_sha256=BASELINE_SHA256):
    baseline_path = Path(path).expanduser().resolve()
    observed_sha256 = _validate_sha256(
        baseline_path, expected_sha256, "seed-2 190 W baseline archive"
    )
    required = (
        "reference_boundary",
        "reference_maximum_xz",
        "shape_zyx",
        "fixed_observation_bbox",
        "reference_seed",
        "reference_power_W",
        "fixed_velocity_mm_per_s",
    )
    with np.load(baseline_path, allow_pickle=False) as archive:
        _require_fields(archive, required, "seed-2 190 W baseline archive")
        baseline = {name: np.asarray(archive[name]) for name in required}
    checks = {
        "boundary_shape": baseline["reference_boundary"].shape
        == EXPECTED_BOUNDARY_SHAPE,
        "maximum_xz_shape": baseline["reference_maximum_xz"].shape
        == (EXPECTED_SHAPE_ZYX[0], EXPECTED_SHAPE_ZYX[2]),
        "shape_zyx": tuple(int(v) for v in baseline["shape_zyx"])
        == EXPECTED_SHAPE_ZYX,
        "bbox": tuple(int(v) for v in baseline["fixed_observation_bbox"])
        == FIXED_OBSERVATION_BBOX,
        "reference_seed": int(baseline["reference_seed"]) == CANDIDATE_SEED,
        "reference_power_W": float(baseline["reference_power_W"]) == 190.0,
        "velocity": float(baseline["fixed_velocity_mm_per_s"])
        == FIXED_VELOCITY_MM_PER_S,
        "finite": bool(
            np.all(np.isfinite(baseline["reference_boundary"]))
            and np.all(np.isfinite(baseline["reference_maximum_xz"]))
        ),
    }
    if not all(checks.values()):
        raise RuntimeError(f"invalid seed-2 190 W baseline archive: {checks}")
    baseline["path"] = baseline_path
    baseline["sha256"] = observed_sha256
    return baseline


def load_native_normalizers(path, *, expected_sha256=NORMALIZER_SHA256):
    normalizer_path = Path(path).expanduser().resolve()
    observed_sha256 = _validate_sha256(
        normalizer_path, expected_sha256, "Native-VGG normalizer archive"
    )
    required = (
        "schema_version",
        "preprocessing",
        "boundary_shape",
        "S0",
        "C0",
        "target_seed",
        "target_high_power_W",
        "target_low_power_W",
        "reference_seed",
        "reference_power_W",
        "fixed_velocity_mm_per_s",
        "fixed_observation_bbox",
    )
    with np.load(normalizer_path, allow_pickle=False) as archive:
        _require_fields(archive, required, "Native-VGG normalizer archive")
        values = {name: np.asarray(archive[name]) for name in required}
    S0 = float(values["S0"])
    C0 = float(values["C0"])
    checks = {
        "schema_version": int(values["schema_version"]) == 1,
        "preprocessing": str(values["preprocessing"]) == "native",
        "boundary_shape": tuple(int(v) for v in values["boundary_shape"])
        == EXPECTED_BOUNDARY_SHAPE,
        "normalizers": bool(
            np.all(np.isfinite((S0, C0)))
            and S0 > 0.0
            and C0 > 0.0
            and np.isclose(S0, EXPECTED_S0, rtol=0.0, atol=1.0e-12)
            and np.isclose(C0, EXPECTED_C0, rtol=0.0, atol=1.0e-12)
        ),
        "normalizer_target": (
            int(values["target_seed"]) == TARGET_SEED
            and float(values["target_high_power_W"]) == 500.0
            and float(values["target_low_power_W"]) == 100.0
        ),
        "normalizer_reference": (
            int(values["reference_seed"]) == CANDIDATE_SEED
            and float(values["reference_power_W"]) == 190.0
        ),
        "velocity": float(values["fixed_velocity_mm_per_s"])
        == FIXED_VELOCITY_MM_PER_S,
        "bbox": tuple(int(v) for v in values["fixed_observation_bbox"])
        == FIXED_OBSERVATION_BBOX,
    }
    if not all(checks.values()):
        raise RuntimeError(f"invalid Native-VGG normalizer archive: {checks}")
    return {
        "path": normalizer_path,
        "sha256": observed_sha256,
        "S0": S0,
        "C0": C0,
        "preprocessing": "native",
    }


def fit_hard_target(power_target):
    target = np.asarray(power_target, dtype=np.float64)
    schedule_checks = _target_schedule_checks(target)
    if not all(schedule_checks.values()):
        raise RuntimeError(f"invalid hard Target schedule: {schedule_checks}")
    tau, knots, basis, greville = _build_basis()
    solution = lsq_linear(
        basis,
        target,
        bounds=(COEFFICIENT_MIN_W, COEFFICIENT_MAX_W),
        method="bvls",
        tol=1.0e-12,
    )
    if not solution.success:
        raise RuntimeError(f"bounded B-spline fit failed: {solution.message}")
    coefficients = np.asarray(solution.x, dtype=np.float64)
    power_fit = basis @ coefficients
    errors = power_fit - target
    maximum_error = float(np.max(np.abs(errors)))
    maximum_error_bins = np.flatnonzero(
        np.isclose(np.abs(errors), maximum_error, rtol=0.0, atol=1.0e-10)
    )
    coefficient_overshoot = bool(
        float(np.min(power_fit)) < float(np.min(coefficients)) - 1.0e-10
        or float(np.max(power_fit)) > float(np.max(coefficients)) + 1.0e-10
    )
    plateau_overshoot = bool(
        float(np.min(power_fit)) < TARGET_LOW_POWER_W - 1.0e-10
        or float(np.max(power_fit)) > TARGET_HIGH_POWER_W + 1.0e-10
    )
    if coefficient_overshoot:
        raise RuntimeError("B-spline fit exceeds its coefficient range")
    metrics = {
        "target_min_W": float(np.min(target)),
        "target_max_W": float(np.max(target)),
        "target_mean_W": float(np.mean(target)),
        "fit_min_W": float(np.min(power_fit)),
        "fit_max_W": float(np.max(power_fit)),
        "fit_mean_W": float(np.mean(power_fit)),
        "mse_W2": float(np.mean(errors**2)),
        "rmse_W": float(np.sqrt(np.mean(errors**2))),
        "maximum_absolute_error_W": maximum_error,
        "maximum_absolute_error_bins_1based": (maximum_error_bins + 1).tolist(),
        "coefficient_range_overshoot": coefficient_overshoot,
        "target_plateau_overshoot": plateau_overshoot,
        "solver_cost": float(solution.cost),
        "solver_optimality": float(solution.optimality),
        "solver_active_mask": np.asarray(solution.active_mask, dtype=np.int32),
    }
    return {
        "tau": tau,
        "knots": knots,
        "basis": basis,
        "greville": greville,
        "coefficients_W": coefficients,
        "power_fit_W": power_fit,
        "metrics": metrics,
    }


def compose_native_vgg_loss(style_raw, content_raw, S0, C0):
    values = np.asarray((style_raw, content_raw, S0, C0), dtype=np.float64)
    if not np.all(np.isfinite(values)) or S0 <= 0.0 or C0 <= 0.0:
        raise ValueError("Native-VGG components and normalizers must be finite")
    weighted_style = STYLE_WEIGHT * float(style_raw) / float(S0)
    weighted_content = CONTENT_WEIGHT * float(content_raw) / float(C0)
    return {
        "style_raw": float(style_raw),
        "content_raw": float(content_raw),
        "weighted_style": weighted_style,
        "weighted_content": weighted_content,
        "weighted_total": weighted_style + weighted_content,
    }


def _atomic_savez(path, **arrays):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, destination)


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


def load_reachability_archive(path, *, expected_shape=None):
    archive_path = Path(path).expanduser().resolve()
    required = (
        "schema_version",
        "labels",
        "state_roles",
        "eta",
        "maximum_temperature",
        "colors",
        "shape_zyx",
        "spacing_mm",
        "xz_index",
        "liquidus_temperature",
        "fixed_observation_bbox",
        "state_seeds",
        "power_schedules_W",
        "basis_tau",
        "knots",
        "basis_matrix",
        "greville",
        "coefficients_W",
        "power_fit_float64_W",
        "soft_boundaries",
        "baseline_boundary",
        "S0",
        "C0",
    )
    with np.load(archive_path, allow_pickle=False) as archive:
        _require_fields(archive, required, "B-spline reachability archive")
        states = {name: np.asarray(archive[name]) for name in archive.files}
    shape = tuple(int(value) for value in states["shape_zyx"])
    if expected_shape is not None and shape != tuple(expected_shape):
        raise RuntimeError("B-spline reachability archive domain changed")
    checks = {
        "schema_version": int(states["schema_version"]) == SCHEMA_VERSION,
        "labels": tuple(str(value) for value in states["labels"])
        == ("Target", "B-spline fit"),
        "roles": tuple(str(value) for value in states["state_roles"])
        == ("target", "bspline_fit"),
        "eta_shape": states["eta"].shape[:1] == (2,)
        and states["eta"].shape[1]
        == int(np.prod(shape)),
        "temperature_shape": states["maximum_temperature"].shape
        == (2, int(np.prod(shape))),
        "colors": states["colors"].shape
        == (states["eta"].shape[-1], 3),
        "state_seeds": np.array_equal(
            states["state_seeds"], np.asarray((TARGET_SEED, CANDIDATE_SEED))
        ),
        "power_schedules": states["power_schedules_W"].shape
        == (2, NUM_TIME_BINS),
        "basis": states["basis_matrix"].shape
        == (NUM_TIME_BINS, NUM_COEFFICIENTS),
        "coefficients": states["coefficients_W"].shape
        == (NUM_COEFFICIENTS,),
        "soft_boundaries": states["soft_boundaries"].shape
        == (2, *EXPECTED_BOUNDARY_SHAPE),
        "baseline_boundary": states["baseline_boundary"].shape
        == EXPECTED_BOUNDARY_SHAPE,
        "finite": bool(
            all(
                np.all(np.isfinite(states[name]))
                for name in (
                    "eta",
                    "maximum_temperature",
                    "colors",
                    "power_schedules_W",
                    "basis_matrix",
                    "coefficients_W",
                    "soft_boundaries",
                    "baseline_boundary",
                )
            )
        ),
    }
    if not all(checks.values()):
        raise RuntimeError(f"invalid B-spline reachability archive: {checks}")
    states["path"] = archive_path
    states["shape_zyx"] = shape
    states["spacing_mm"] = tuple(float(v) for v in states["spacing_mm"])
    states["fixed_observation_bbox"] = tuple(
        int(v) for v in states["fixed_observation_bbox"]
    )
    states["xz_index"] = int(states["xz_index"])
    states["liquidus_temperature"] = float(states["liquidus_temperature"])
    return states


def render_power_figure(states, path):
    _configure_style()
    tau = np.asarray(states["basis_tau"], dtype=np.float64)
    target = np.asarray(states["power_schedules_W"][0], dtype=np.float64)
    fit = np.asarray(states["power_fit_float64_W"], dtype=np.float64)
    greville = np.asarray(states["greville"], dtype=np.float64)
    coefficients = np.asarray(states["coefficients_W"], dtype=np.float64)
    figure, axis = plt.subplots(figsize=(89.0 / 25.4, 64.0 / 25.4))
    axis.step(
        tau,
        target,
        where="mid",
        color=TARGET_COLOR,
        linewidth=1.35,
        label="Hard target",
    )
    axis.plot(
        tau,
        fit,
        color=FIT_COLOR,
        linewidth=1.65,
        label="12-DoF B-spline fit",
    )
    axis.scatter(
        greville,
        coefficients,
        s=18.0,
        facecolor="white",
        edgecolor=CONTROL_COLOR,
        linewidth=0.9,
        zorder=3,
        clip_on=False,
        label="Fitted control values",
    )
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 720.0)
    axis.set_xlabel(r"Normalized time $\tau$")
    axis.set_ylabel(r"$P$ (W)")
    axis.legend(loc="best", frameon=False)
    _style_axis(axis)
    figure.subplots_adjust(left=0.18, right=0.985, bottom=0.20, top=0.97)
    apply_relative_frame_style(axis)
    _save_png(figure, path)


def _morphology_fields(eta, maximum_temperature, states):
    from src.pf.calibration import boundary as boundary_ops

    shape = states["shape_zyx"]
    eta_array = np.asarray(eta)
    eta_grid = eta_array.reshape((*shape, eta_array.shape[-1]))
    eta_xz = eta_grid[:, states["xz_index"], :, :]
    dominant_xz = np.argmax(eta_xz, axis=-1)
    maximum_xz = np.asarray(maximum_temperature).reshape(shape)[
        :, states["xz_index"], :
    ]
    melted_xz = maximum_xz >= states["liquidus_temperature"]
    orientation_rgb = np.ones((*dominant_xz.shape, 3), dtype=np.float32)
    orientation_rgb[melted_xz] = np.asarray(states["colors"], dtype=np.float32)[
        dominant_xz[melted_xz]
    ]
    boundary = np.asarray(
        boundary_ops.hard_boundary_from_ids(
            dominant_xz,
            boundary_renderer=boundary_ops.EDGE_CENTERED_RENDERER,
        ),
        dtype=np.float32,
    )
    boundary_rgba = np.zeros((*boundary.shape, 4), dtype=np.float32)
    boundary_rgba[..., :3] = np.asarray(mpl.colors.to_rgb(FRAME_COLOR))
    boundary_rgba[..., 3] = np.clip(boundary, 0.0, 1.0)
    return {
        "orientation_rgb": orientation_rgb,
        "boundary_rgba": boundary_rgba,
        "melted_xz": melted_xz,
    }


def _crop_morphology_fields(fields, bbox):
    z0, z1, x0, x1 = (int(value) for value in bbox)
    return {
        "orientation_rgb": np.asarray(fields["orientation_rgb"])[
            z0:z1, x0:x1
        ],
        "boundary_rgba": np.asarray(fields["boundary_rgba"])[
            2 * z0 : 2 * z1 + 1, 2 * x0 : 2 * x1 + 1
        ],
        "melted_xz": np.asarray(fields["melted_xz"])[z0:z1, x0:x1],
    }


def render_morphology_figure(states, path):
    _configure_style()
    bbox = states["fixed_observation_bbox"]
    z0, z1, x0, x1 = bbox
    dz_um, _, dx_um = (1000.0 * value for value in states["spacing_mm"])
    extent = (x0 * dx_um, x1 * dx_um, z0 * dz_um, z1 * dz_um)
    fields = [
        _crop_morphology_fields(
            _morphology_fields(
                states["eta"][index],
                states["maximum_temperature"][index],
                states,
            ),
            bbox,
        )
        for index in range(2)
    ]
    figure, axes = plt.subplots(
        1,
        2,
        squeeze=False,
        figsize=(183.0 / 25.4, 47.0 / 25.4),
        gridspec_kw={"wspace": 0.12},
    )
    for index, (axis, field, label) in enumerate(
        zip(axes[0], fields, ("Target", "B-spline fit"), strict=True)
    ):
        axis.imshow(
            field["orientation_rgb"],
            origin="lower",
            interpolation="nearest",
            extent=extent,
            aspect="equal",
        )
        axis.imshow(
            field["boundary_rgba"],
            origin="lower",
            interpolation="nearest",
            extent=extent,
            aspect="equal",
        )
        axis.set_xlim(extent[0], extent[1])
        axis.set_ylim(extent[2], extent[3])
        axis.set_xlabel(r"$x$ (µm)")
        axis.set_ylabel(r"$z$ (µm)" if index == 0 else "")
        axis.tick_params(labelleft=index == 0)
        axis.text(
            0.5,
            1.04,
            label,
            transform=axis.transAxes,
            ha="center",
            va="bottom",
            fontsize=7.0,
            color="#111111",
        )
        _style_axis(axis)
    figure.subplots_adjust(
        left=0.07,
        right=0.995,
        bottom=0.24,
        top=0.84,
        wspace=0.12,
    )
    apply_relative_frame_style(axes[0])
    _save_png(figure, path)


def render_figures_from_archive(archive_path, figure_dir):
    states = load_reachability_archive(archive_path)
    figures = Path(figure_dir).expanduser().resolve()
    power_path = figures / "bspline_fit_to_hard_target_power.png"
    morphology_path = figures / "target_vs_bspline_fit_morphology.png"
    render_power_figure(states, power_path)
    render_morphology_figure(states, morphology_path)
    return {"power": power_path, "morphology": morphology_path}


def _soft_boundary(eta, shape, xz_index, bbox):
    import jax.numpy as jnp

    from src.pf.ss316l_design.roi_vgg_design import roi_soft_boundary

    eta_array = np.asarray(eta)
    eta_xz = eta_array.reshape((*shape, eta_array.shape[-1]))[
        :, int(xz_index), :, :
    ]
    fixed_roi = np.zeros((shape[0], shape[2]), dtype=np.float32)
    z0, z1, x0, x1 = bbox
    fixed_roi[z0:z1, x0:x1] = 1.0
    boundary = np.asarray(
        roi_soft_boundary(
            jnp.asarray(eta_xz),
            jnp.asarray(fixed_roi),
            bbox,
            beta=BOUNDARY_BETA,
        ),
        dtype=np.float32,
    )
    if boundary.shape != EXPECTED_BOUNDARY_SHAPE or not np.all(
        np.isfinite(boundary)
    ):
        raise RuntimeError(
            f"invalid Native-VGG soft boundary: shape={boundary.shape}"
        )
    return boundary


def _run_candidate_forward(initial_tesr, power_fit_W):
    import jax
    import jax.numpy as jnp

    from src.pf.gaussian_nucleation.hard_v2.solver import make_hard_v2_forward
    from src.pf.ss316l_design.roi_vgg_design import make_differentiable_temperature
    from src.pf.tasks.stochastic_gradient.run_hard_v2_fixed_bbox_different_init_50step_2um import (
        build_different_init_problems,
    )
    from src.pf.tasks.stochastic_gradient.run_hard_v2_mlp_time_control_50step_2um import (
        _run_compiled,
    )

    candidate_problem, _, source_metadata = build_different_init_problems(
        initial_tesr
    )
    candidate_problem = dict(candidate_problem)
    shape = tuple(int(value) for value in candidate_problem["shape_zyx"])
    spacing = tuple(float(value) for value in candidate_problem["config"].spacing)
    checks = {
        "shape": shape == EXPECTED_SHAPE_ZYX,
        "spacing": np.allclose(
            spacing, EXPECTED_SPACING_MM, rtol=0.0, atol=1.0e-12
        ),
        "xz_index": int(candidate_problem["xz_index"]) == EXPECTED_XZ_INDEX,
    }
    if not all(checks.values()):
        raise RuntimeError(f"Candidate problem contract changed: {checks}")
    candidate_problem["temperature_for_process"] = make_differentiable_temperature(
        candidate_problem["centroids"],
        NUM_TIME_BINS,
        kernel=candidate_problem.get("thermal_kernel", "dense"),
        shape_zyx=shape,
        fixed_velocity_mm_per_s=FIXED_VELOCITY_MM_PER_S,
    )
    parameters = candidate_problem["parameters"]._replace(
        mean_undercooling_K=MEAN_UNDERCOOLING_K,
        std_undercooling_K=STD_UNDERCOOLING_K,
    )
    forward = make_hard_v2_forward(
        candidate_problem,
        n_steps=N_STEPS,
        capacity=CAPACITY,
        q_occ_max=Q_OCC_MAX,
    )
    power_device = jnp.asarray(power_fit_W, dtype=jnp.float32)
    compiled = jax.jit(lambda power: forward(power, parameters)).lower(
        power_device
    ).compile()
    result_device, forward_seconds = _run_compiled(compiled, power_device)
    result = jax.device_get(result_device)
    valid = bool(
        np.asarray(result["finite"])
        and int(np.asarray(result["overflow_count"])) == 0
        and int(np.asarray(result["invalid_time_count"])) == 0
        and int(np.asarray(result["ordering_error_count"])) == 0
        and np.all(np.isfinite(np.asarray(result["eta"])))
        and np.all(np.isfinite(np.asarray(result["maximum_temperature"])))
    )
    if not valid:
        raise RuntimeError("B-spline Candidate forward failed the hard-result gate")
    monitors = {
        "software_valid": valid,
        "forward_seconds": float(forward_seconds),
        "fired": int(np.count_nonzero(result["state"].fired)),
        "blocked": int(np.count_nonzero(result["blocked"])),
        "overflow_count": int(np.asarray(result["overflow_count"])),
        "invalid_time_count": int(np.asarray(result["invalid_time_count"])),
        "ordering_error_count": int(np.asarray(result["ordering_error_count"])),
    }
    return candidate_problem, result, source_metadata, monitors


def evaluate(
    initial_tesr,
    target_archive,
    baseline_archive,
    normalizer_archive,
    output_dir,
    source_commit,
):
    from src.pf.tasks.stochastic_gradient.run_hard_v2_mlp_time_control_50step_2um import (
        _prepare_output,
        configure_global_fp32,
    )

    configure_global_fp32()
    import jax

    from src.pf.ss316l_design.roi_vgg_design import configure_vgg_target
    from src.pf.vgg_design import vgg_bridge

    _, paths = _prepare_output(output_dir)
    initial_path = Path(initial_tesr).expanduser().resolve()
    candidate_sha256 = _validate_sha256(
        initial_path, CANDIDATE_TESR_SHA256, "seed-2 Candidate TESR"
    )
    target = load_hard_target(target_archive)
    baseline = load_baseline_boundary(baseline_archive)
    normalizers = load_native_normalizers(normalizer_archive)
    fit = fit_hard_target(target["P_active"])

    print("Fitted coefficients (W):", flush=True)
    print(
        np.array2string(
            fit["coefficients_W"],
            precision=12,
            separator=", ",
            max_line_width=120,
        ),
        flush=True,
    )
    for name, value in fit["metrics"].items():
        print(f"power_fit.{name}={value}", flush=True)

    candidate_problem, candidate_result, source_metadata, forward_monitors = (
        _run_candidate_forward(initial_path, fit["power_fit_W"])
    )
    shape = tuple(int(value) for value in candidate_problem["shape_zyx"])
    if (
        shape != target["shape_zyx"]
        or tuple(float(v) for v in candidate_problem["config"].spacing)
        != target["spacing_mm"]
        or int(candidate_problem["xz_index"]) != target["xz_index"]
    ):
        raise RuntimeError("Candidate and retained Target domains differ")

    target_boundary = _soft_boundary(
        target["eta"],
        shape,
        target["xz_index"],
        target["fixed_observation_bbox"],
    )
    candidate_boundary = _soft_boundary(
        candidate_result["eta"],
        shape,
        target["xz_index"],
        target["fixed_observation_bbox"],
    )
    baseline_boundary = np.asarray(baseline["reference_boundary"], dtype=np.float32)
    configure_vgg_target(
        target_boundary,
        device="cpu",
        vertical_flip=True,
        preprocessing="native",
    )
    candidate_components = vgg_bridge.components_np(candidate_boundary[None, ...])
    baseline_components = vgg_bridge.components_np(baseline_boundary[None, ...])
    target_components = vgg_bridge.components_np(target_boundary[None, ...])
    candidate_loss = compose_native_vgg_loss(
        candidate_components["style"],
        candidate_components["content"],
        normalizers["S0"],
        normalizers["C0"],
    )
    baseline_loss = compose_native_vgg_loss(
        baseline_components["style"],
        baseline_components["content"],
        normalizers["S0"],
        normalizers["C0"],
    )
    target_self_loss = compose_native_vgg_loss(
        target_components["style"],
        target_components["content"],
        normalizers["S0"],
        normalizers["C0"],
    )
    all_losses = np.asarray(
        tuple(candidate_loss.values())
        + tuple(baseline_loss.values())
        + tuple(target_self_loss.values()),
        dtype=np.float64,
    )
    if not np.all(np.isfinite(all_losses)):
        raise RuntimeError("Native-VGG evaluation produced a non-finite value")
    if target_self_loss["weighted_total"] > 1.0e-8:
        raise RuntimeError("retained Target does not have zero self-loss")
    baseline_total = baseline_loss["weighted_total"]
    improvement = baseline_total - candidate_loss["weighted_total"]
    improvement_fraction = improvement / baseline_total

    state_path = paths["numpy"] / "bspline_hard_target_reachability_states.npz"
    _atomic_savez(
        state_path,
        schema_version=np.asarray(SCHEMA_VERSION, dtype=np.int32),
        labels=np.asarray(("Target", "B-spline fit")),
        state_roles=np.asarray(("target", "bspline_fit")),
        eta=np.stack(
            (
                np.asarray(target["eta"]),
                np.asarray(candidate_result["eta"]),
            ),
            axis=0,
        ),
        maximum_temperature=np.stack(
            (
                np.asarray(target["maximum_temperature"]),
                np.asarray(candidate_result["maximum_temperature"]),
            ),
            axis=0,
        ),
        colors=np.asarray(target["colors"]),
        shape_zyx=np.asarray(shape, dtype=np.int32),
        spacing_mm=np.asarray(target["spacing_mm"], dtype=np.float64),
        xz_index=np.asarray(target["xz_index"], dtype=np.int32),
        liquidus_temperature=np.asarray(
            target["liquidus_temperature"], dtype=np.float64
        ),
        fixed_observation_bbox=np.asarray(
            target["fixed_observation_bbox"], dtype=np.int32
        ),
        state_seeds=np.asarray((TARGET_SEED, CANDIDATE_SEED), dtype=np.int32),
        power_schedules_W=np.stack(
            (
                np.asarray(target["P_active"], dtype=np.float32),
                np.asarray(fit["power_fit_W"], dtype=np.float32),
            ),
            axis=0,
        ),
        fixed_velocity_mm_per_s=np.asarray(
            FIXED_VELOCITY_MM_PER_S, dtype=np.float32
        ),
        basis_tau=np.asarray(fit["tau"], dtype=np.float64),
        target_tau_active=np.asarray(target["tau_active"], dtype=np.float32),
        knots=np.asarray(fit["knots"], dtype=np.float64),
        basis_matrix=np.asarray(fit["basis"], dtype=np.float64),
        greville=np.asarray(fit["greville"], dtype=np.float64),
        coefficients_W=np.asarray(fit["coefficients_W"], dtype=np.float64),
        power_fit_float64_W=np.asarray(fit["power_fit_W"], dtype=np.float64),
        soft_boundaries=np.stack(
            (target_boundary, candidate_boundary), axis=0
        ),
        baseline_boundary=baseline_boundary,
        S0=np.asarray(normalizers["S0"], dtype=np.float64),
        C0=np.asarray(normalizers["C0"], dtype=np.float64),
        style_weight=np.asarray(STYLE_WEIGHT, dtype=np.float64),
        content_weight=np.asarray(CONTENT_WEIGHT, dtype=np.float64),
        target_input_sha256=np.asarray(target["sha256"]),
        candidate_tesr_sha256=np.asarray(candidate_sha256),
        baseline_input_sha256=np.asarray(baseline["sha256"]),
        normalizer_input_sha256=np.asarray(normalizers["sha256"]),
        target_source_commit=np.asarray(target["source_commit"]),
        source_commit=np.asarray(str(source_commit)),
    )
    load_reachability_archive(state_path, expected_shape=EXPECTED_SHAPE_ZYX)
    figure_paths = render_figures_from_archive(state_path, paths["figures"])

    summary = {
        "complete": True,
        "software_valid": forward_monitors["software_valid"],
        "kind": "seed-2 B-spline power-fit reachability against seed-1 hard Target",
        "source_commit": str(source_commit),
        "device": str(jax.devices()[0]),
        "target": {
            "archive": target["path"],
            "sha256": target["sha256"],
            "source_commit": target["source_commit"],
            "seed": TARGET_SEED,
            "front_bins": 67,
            "back_bins": 67,
            "front_power_W": TARGET_HIGH_POWER_W,
            "back_power_W": TARGET_LOW_POWER_W,
            "switch_between_bins_1based": [67, 68],
            "switch_tau": 0.5,
        },
        "candidate": {
            "initial_tesr": initial_path,
            "initial_tesr_sha256": candidate_sha256,
            "seed": CANDIDATE_SEED,
            "fixed_velocity_mm_per_s": FIXED_VELOCITY_MM_PER_S,
            "forward": forward_monitors,
            "source_metadata": source_metadata,
        },
        "power_fit": {
            "coefficients_W": fit["coefficients_W"],
            **fit["metrics"],
        },
        "native_vgg": {
            "preprocessing": "native",
            "vertical_flip": True,
            "boundary_beta": BOUNDARY_BETA,
            "boundary_shape": EXPECTED_BOUNDARY_SHAPE,
            "fixed_observation_bbox": FIXED_OBSERVATION_BBOX,
            "S0": normalizers["S0"],
            "C0": normalizers["C0"],
            "style_weight": STYLE_WEIGHT,
            "content_weight": CONTENT_WEIGHT,
            "normalizer_archive": normalizers["path"],
            "normalizer_sha256": normalizers["sha256"],
            "bspline_fit": candidate_loss,
            "constant_190_W_baseline": {
                **baseline_loss,
                "archive": baseline["path"],
                "sha256": baseline["sha256"],
            },
            "target_self": target_self_loss,
            "improvement_over_baseline": improvement,
            "improvement_fraction": improvement_fraction,
        },
        "outputs": {
            "state_archive": state_path,
            "power_figure": figure_paths["power"],
            "morphology_figure": figure_paths["morphology"],
        },
    }
    summary_path = paths["reports"] / "bspline_hard_target_reachability_summary.json"
    _atomic_json(summary_path, summary)
    print(
        "Native VGG B-spline fit: "
        f"Style={candidate_loss['style_raw']:.10g} "
        f"Content={candidate_loss['content_raw']:.10g} "
        f"total={candidate_loss['weighted_total']:.10g}",
        flush=True,
    )
    print(
        "Native VGG constant-190 W baseline: "
        f"Style={baseline_loss['style_raw']:.10g} "
        f"Content={baseline_loss['content_raw']:.10g} "
        f"total={baseline_loss['weighted_total']:.10g}",
        flush=True,
    )
    print(f"state_archive={state_path}", flush=True)
    print(f"power_figure={figure_paths['power']}", flush=True)
    print(f"morphology_figure={figure_paths['morphology']}", flush=True)
    print(f"summary={summary_path}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-tesr", required=True, type=Path)
    parser.add_argument("--target-archive", required=True, type=Path)
    parser.add_argument("--baseline-archive", required=True, type=Path)
    parser.add_argument("--normalizer-archive", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    arguments = parser.parse_args()
    evaluate(
        arguments.initial_tesr,
        arguments.target_archive,
        arguments.baseline_archive,
        arguments.normalizer_archive,
        arguments.output_dir,
        arguments.source_commit,
    )


if __name__ == "__main__":
    main()
