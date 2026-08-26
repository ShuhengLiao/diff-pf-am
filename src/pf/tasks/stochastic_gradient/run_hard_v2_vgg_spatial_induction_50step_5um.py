"""Run a 50-update high-contrast hard-V2 spatial VGG induction POC.

Figure contract:
    Core conclusion: test whether normalized VGG style/content plus a direct
        spatial boundary term moves a fine/CET-like hard morphology toward a
        strongly columnar real hard-V2 target.
    Evidence: raw and best image/boundary histories plus a common-scale
        Initial/Best/Target hard-boundary morphology plate.
    Archetype: quantitative trend plus image plate; Python/matplotlib, PNG only.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import optax

from src.pf.gaussian_nucleation.hard_v2.backward_solver import (
    make_hard_v2_backward_forward,
)
from src.pf.gaussian_nucleation.hard_v2.solver import make_hard_v2_forward
from src.pf.orientations import build_orientation_bank
from src.pf.ss316l_design.roi_vgg_design import (
    configure_vgg_target,
    melt_soft_mask,
    roi_bounding_box,
    roi_soft_boundary,
)
from src.pf.tasks.stochastic_gradient.hard_v2_real_target_vgg_induction_long import (
    _hard_maximum_xz,
    center_xz_artificial_boundary_mask,
    make_center_xz_thermal_monitor,
    melt_guard_from_xz_maximum,
    xz_melt_metrics,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_backward_comparison_5um import (
    MEAN_UNDERCOOLING_K,
    POC_N_STEPS,
    Q_OCC_MAX,
    STD_UNDERCOOLING_K,
    _backward_result_valid,
    _eta_xz,
    _hard_result_valid,
    _run_compiled,
    _write_json,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_event_time_poc_5um import (
    REMAT_CHUNK_STEPS,
    _hard_counts,
    _morphology_observation_masks,
    _save_morphology_figure,
    _save_morphology_fields_figure,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_pv_cet_map_5um import (
    _boundary_rgba,
    _configure_style,
    hard_orientation_boundary,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_real_target_vgg_induction_20step_5um import (
    EXPECTED_BANK_SHA256,
    common_fixed_roi,
)
from src.pf.vgg_design import vgg_bridge


INITIAL_PROCESS = (190.0, 700.0)
TARGET_PROCESS = (310.0, 300.0)
N_UPDATES = 50
CAPACITY = 16
BOUNDARY_BETA = 100.0
LEARNING_RATE = 0.00625
BETA1 = 0.9
BETA2 = 0.999
ADAM_EPSILON = 1.0e-8
MELT_GUARD_ZERO_TOLERANCE = 1.0e-12
TARGET_IMAGE_TOLERANCE = 1.0e-8
INITIAL_IMAGE_RTOL = 1.0e-5
INITIAL_IMAGE_ATOL = 1.0e-6
GRADIENT_RELEVANCE_TOLERANCE = 1.0e-12
CHECKPOINT_SCHEMA_VERSION = 1
MELT_MASK_TAU_K = 2.0
DEFAULT_MORPHOLOGY_WEIGHTS = (0.5, 0.5, 1.0)
VGG_ONLY_MORPHOLOGY_WEIGHTS = (1.0, 1.0, 0.0)
CONTENT_HEAVY_VGG_MORPHOLOGY_WEIGHTS = (0.5, 1.5, 0.0)
CONTENT_ONLY_VGG_MORPHOLOGY_WEIGHTS = (0.0, 1.0, 0.0)

CSV_FIELDS = (
    "update",
    "global_update",
    "segment_update",
    "boundary_beta",
    "qP",
    "qv",
    "delta_qP",
    "delta_qv",
    "qP_plus_qv",
    "power_W",
    "velocity_mm_per_s",
    "total_loss",
    "image_loss",
    "style_loss_raw",
    "content_loss_raw",
    "boundary_mse_raw",
    "S0",
    "C0",
    "B0",
    "normalized_style",
    "normalized_content",
    "normalized_boundary",
    "melt_guard",
    "gradient_qP",
    "gradient_qv",
    "gradient_norm",
    "fired_count",
    "blocked_count",
    "maximum_opportunities",
    "melt_x_extent_um",
    "melt_depth_um",
    "touches_x_boundary",
    "touches_bottom",
    "best_image_loss_so_far",
    "best_image_update_so_far",
    "best_boundary_so_far",
    "best_boundary_update_so_far",
    "gradient_runtime_seconds",
)

SCHEDULE_CSV_FIELDS = CSV_FIELDS + (
    "lambda_mask",
    "mask_hat",
    "weighted_mask_loss",
    "L_opt",
    "image_gradient_norm",
    "vgg_loss",
    "vgg_gradient_norm",
    "mask_gradient_norm",
    "weighted_mask_gradient_norm",
    "guard_gradient_norm",
    "scientific_best_image",
)

CROSS_INIT_CSV_FIELDS = CSV_FIELDS + (
    "mask_hat",
    "L_opt",
    "P_W",
    "v_mm_per_s",
    "style_hat",
    "content_hat",
    "L_VGG",
    "boundary_hat",
    "L_guard",
    "fired",
    "blocked",
    "software_valid",
    "best_L_VGG_so_far",
)

CONTENT_ONLY_CSV_FIELDS = CSV_FIELDS + (
    "mask_hat",
    "L_opt",
    "P_W",
    "v_mm_per_s",
    "style_hat",
    "content_hat",
    "L_content",
    "boundary_hat",
    "L_guard",
    "fired",
    "blocked",
    "software_valid",
    "best_content_so_far",
)


def validate_morphology_weights(weights):
    """Return one of the frozen morphology objectives."""
    values = tuple(float(value) for value in weights)
    if values not in (
        DEFAULT_MORPHOLOGY_WEIGHTS,
        VGG_ONLY_MORPHOLOGY_WEIGHTS,
        CONTENT_HEAVY_VGG_MORPHOLOGY_WEIGHTS,
        CONTENT_ONLY_VGG_MORPHOLOGY_WEIGHTS,
    ):
        raise ValueError(
            "morphology weights must be (0.5, 0.5, 1.0), "
            "(1.0, 1.0, 0.0), (0.5, 1.5, 0.0), or (0.0, 1.0, 0.0)"
        )
    return values


def morphology_formula(weights):
    values = validate_morphology_weights(weights)
    if values == DEFAULT_MORPHOLOGY_WEIGHTS:
        return "0.5*style/S0 + 0.5*content/C0 + boundary/B0"
    if values == VGG_ONLY_MORPHOLOGY_WEIGHTS:
        return "style/S0 + content/C0"
    if values == CONTENT_HEAVY_VGG_MORPHOLOGY_WEIGHTS:
        return "0.5*style/S0 + 1.5*content/C0"
    return "content/C0"


def compose_morphology_loss(weighted_vgg, boundary_mse, boundary_scale, weight):
    """Add boundary loss only when it belongs to the frozen objective."""
    if float(weight) == 0.0:
        return weighted_vgg
    return weighted_vgg + jnp.asarray(weight, dtype=jnp.asarray(weighted_vgg).dtype) * (
        boundary_mse / boundary_scale
    )


def compose_monitor_only_loss(
    image_loss, melt_guard, mask_hat, *, melt_guard_in_objective=True
):
    """Return the configured image objective with detached thermal monitors."""
    image_loss = jnp.asarray(image_loss)
    melt_guard = jnp.asarray(melt_guard, dtype=image_loss.dtype)
    total_loss = (
        image_loss + melt_guard if melt_guard_in_objective else image_loss
    )
    return total_loss, jax.lax.stop_gradient(
        jnp.asarray(mask_hat, dtype=image_loss.dtype)
    )


def linear_hold_mask_weight(update, start=50, full=80, maximum=0.5):
    """Return the fixed late-mask ramp without adaptive behavior."""
    if not all(
        isinstance(value, int) and not isinstance(value, bool)
        for value in (update, start, full)
    ):
        raise TypeError("update, start, and full must be integers")
    if full <= start:
        raise ValueError("full update must follow start update")
    if not np.isfinite(maximum) or maximum < 0.0:
        raise ValueError("maximum mask weight must be finite and nonnegative")
    if update <= start:
        return 0.0
    if update >= full:
        return float(maximum)
    return float(maximum) * float(update - start) / float(full - start)


def mask_weight_at_update(update, *, mask_schedule=None, fixed_mask_weight=None):
    """Return the frozen mask coefficient for one optimizer state."""
    if mask_schedule is not None and fixed_mask_weight is not None:
        raise ValueError("mask schedule and fixed mask weight are mutually exclusive")
    if fixed_mask_weight is not None:
        if not np.isfinite(fixed_mask_weight) or fixed_mask_weight < 0.0:
            raise ValueError("fixed mask weight must be finite and nonnegative")
        return float(fixed_mask_weight)
    if mask_schedule is not None:
        return linear_hold_mask_weight(update, *mask_schedule)
    return 0.0


def normalized_mask_mse(candidate, target, initial_scale):
    """Return Target-matching mask MSE normalized by Initial-to-Target MSE."""
    left = jnp.asarray(candidate)
    right = jnp.asarray(target)
    scale = jnp.asarray(initial_scale, dtype=left.dtype)
    if left.shape != right.shape or left.ndim != 2:
        raise ValueError("melt masks must share one two-dimensional shape")
    return jnp.mean((left - right) ** 2) / scale


def compose_scheduled_gradient(image, mask, guard, lambda_mask):
    """Compose the exact optimizer gradient from independent objectives."""
    image_values = jnp.asarray(image)
    mask_values = jnp.asarray(mask)
    guard_values = jnp.asarray(guard)
    if (
        image_values.shape != (2,)
        or mask_values.shape != (2,)
        or guard_values.shape != (2,)
    ):
        raise ValueError("all q-gradients must have shape (2,)")
    return (
        image_values
        + jnp.asarray(lambda_mask, dtype=image_values.dtype) * mask_values
        + guard_values
    )


def validate_schedule_configuration(
    mask_schedule,
    *,
    n_updates,
    resume_from,
    prefix_history_path,
    stitched_history_filename,
):
    """Validate fresh and update-50-resumed schedule entry contracts."""
    if mask_schedule is None:
        if prefix_history_path is not None or stitched_history_filename is not None:
            raise ValueError("prefix and stitched histories require a mask schedule")
        return False
    schedule = tuple(mask_schedule)
    supported_horizons = {
        (50, 80, 0.5): 100,
        (25, 40, 0.5): 50,
    }
    if schedule not in supported_horizons:
        raise ValueError(
            "the supported mask schedules are fixed at (50, 80, 0.5) "
            "and (25, 40, 0.5)"
        )
    prefix_schedule = prefix_history_path is not None
    if prefix_schedule != (stitched_history_filename is not None):
        raise ValueError("prefix and stitched histories must be provided together")
    if prefix_schedule and resume_from is None:
        raise ValueError("a prefixed schedule requires an update-50 checkpoint")
    if n_updates != supported_horizons[schedule]:
        raise ValueError(
            f"mask schedule {schedule} requires {supported_horizons[schedule]} updates"
        )
    if schedule == (25, 40, 0.5) and (
        resume_from is not None or prefix_schedule
    ):
        raise ValueError("the content-heavy late-mask schedule must start fresh")
    return prefix_schedule


def validate_mask_configuration(
    *,
    mask_schedule,
    fixed_mask_weight,
    n_updates,
    resume_from,
    prefix_history_path,
    stitched_history_filename,
):
    """Validate the two mutually exclusive frozen melt-mask policies."""
    if mask_schedule is not None and fixed_mask_weight is not None:
        raise ValueError("mask schedule and fixed mask weight are mutually exclusive")
    if fixed_mask_weight is not None:
        if not np.isfinite(fixed_mask_weight) or fixed_mask_weight <= 0.0:
            raise ValueError("fixed mask weight must be positive and finite")
        if prefix_history_path is not None or stitched_history_filename is not None:
            raise ValueError("fixed mask runs cannot use stitched prefix history")
        return "fixed"
    validate_schedule_configuration(
        mask_schedule,
        n_updates=n_updates,
        resume_from=resume_from,
        prefix_history_path=prefix_history_path,
        stitched_history_filename=stitched_history_filename,
    )
    return "schedule" if mask_schedule is not None else None


def update_scalar_best(best, record, update, *, key):
    """Track a strict guard-zero scalar diagnostic, retaining the earliest tie."""
    if key not in ("L_opt", "mask_hat"):
        raise ValueError("diagnostic best key must be L_opt or mask_hat")
    if not _eligible(record) or not np.isfinite(float(record[key])):
        return best, False
    if best is not None and float(record[key]) >= float(best[key]):
        return best, False
    output = {
        "update": int(update),
        "q": np.asarray(record["q"], dtype=np.float64).tolist(),
        "process": np.asarray(record["process"], dtype=np.float64).tolist(),
        "L_opt": float(record["L_opt"]),
        "image_loss": float(record["image_loss"]),
        "mask_hat": float(record["mask_hat"]),
        "lambda_mask": float(record["lambda_mask"]),
        "normalized_boundary": float(record["normalized_boundary"]),
        "melt_guard": float(record["melt_guard"]),
    }
    return output, True


def process_from_q(q):
    values = jnp.asarray(q)
    if values.shape != (2,):
        raise ValueError("q must have shape (2,)")
    return jnp.asarray(INITIAL_PROCESS, dtype=values.dtype) * jnp.exp(values)


def fixed_rectangle_observation(shape_zyx, bounding_box, spacing_um):
    """Return one full rectangular XZ support and its physical cell-edge range."""
    shape = tuple(int(value) for value in shape_zyx)
    if len(shape) != 3 or any(value <= 0 for value in shape):
        raise ValueError("shape_zyx must contain three positive dimensions")
    if bounding_box is None or len(tuple(bounding_box)) != 4:
        raise ValueError("fixed observation bbox must contain z0,z1,x0,x1")
    z0, z1, x0, x1 = (int(value) for value in bounding_box)
    if not (0 <= z0 < z1 <= shape[0] and 0 <= x0 < x1 <= shape[2]):
        raise ValueError("fixed observation bbox lies outside the native XZ grid")
    spacing = np.asarray(spacing_um, dtype=np.float64)
    if spacing.ndim == 0:
        z_spacing = x_spacing = float(spacing)
    elif spacing.shape == (3,):
        z_spacing = float(spacing[0])
        x_spacing = float(spacing[2])
    else:
        raise ValueError("spacing must be a scalar or a z,y,x triple")
    if not np.all(np.isfinite((z_spacing, x_spacing))) or min(
        z_spacing, x_spacing
    ) <= 0.0:
        raise ValueError("spacing must be positive and finite")
    support = np.zeros((shape[0], shape[2]), dtype=bool)
    support[z0:z1, x0:x1] = True
    return support, (z0, z1, x0, x1), {
        "x_um": (x_spacing * x0, x_spacing * x1),
        "z_um": (z_spacing * z0, z_spacing * z1),
    }


def normalized_image_components(
    style,
    content,
    boundary,
    normalizers,
    morphology_weights=DEFAULT_MORPHOLOGY_WEIGHTS,
):
    values = np.asarray((style, content, boundary), dtype=np.float64)
    scales = np.asarray(normalizers, dtype=np.float64)
    if values.shape != (3,) or not np.all(np.isfinite(values)):
        raise ValueError("image components must be three finite scalars")
    if scales.shape != (3,) or not np.all(np.isfinite(scales)) or np.any(scales <= 0):
        raise ValueError("normalizers must be three positive finite scalars")
    weights = np.asarray(
        validate_morphology_weights(morphology_weights), dtype=np.float64
    )
    normalized = values / scales
    return {
        "normalized_style": float(normalized[0]),
        "normalized_content": float(normalized[1]),
        "normalized_boundary": float(normalized[2]),
        "image_loss": float(np.dot(weights, normalized)),
    }


def endpoint_image_gate(
    initial_image_loss,
    target_image_loss,
    normalizers,
    initial_guard,
    *,
    expected_initial=2.0,
    melt_guard_in_objective=True,
):
    """Validate image normalization and q0 guard without gating Target melt."""
    scales = np.asarray(normalizers, dtype=np.float64)
    initial_key = (
        "initial_image_two"
        if float(expected_initial) == 2.0
        else "initial_image_expected"
    )
    checks = {
        "target_image_zero": bool(
            abs(float(target_image_loss)) <= TARGET_IMAGE_TOLERANCE
        ),
        initial_key: bool(
            np.isclose(
                float(initial_image_loss),
                float(expected_initial),
                rtol=INITIAL_IMAGE_RTOL,
                atol=INITIAL_IMAGE_ATOL,
            )
        ),
        "positive_finite_normalizers": bool(
            scales.shape == (3,)
            and np.all(np.isfinite(scales))
            and np.all(scales > 0.0)
        ),
    }
    if melt_guard_in_objective:
        checks["initial_guard_zero"] = bool(
            float(initial_guard) <= MELT_GUARD_ZERO_TOLERANCE
        )
    return checks


def _eligible(record, *, require_guard_zero=True):
    eligible = bool(
        record["software_valid"]
        and np.isfinite(float(record["image_loss"]))
        and np.isfinite(float(record["melt_guard"]))
    )
    if require_guard_zero:
        eligible = eligible and bool(
            float(record["melt_guard"]) <= MELT_GUARD_ZERO_TOLERANCE
        )
    return eligible


def update_best(best, record, update, *, key, require_guard_zero=True):
    if key not in ("image_loss", "normalized_boundary"):
        raise ValueError("best key must be image_loss or normalized_boundary")
    if not _eligible(record, require_guard_zero=require_guard_zero):
        return best, False
    value = float(record[key])
    if best is not None and value >= float(best[key]):
        return best, False
    output = {
        "update": int(update),
        "q": np.asarray(record["q"], dtype=np.float64).tolist(),
        "qP_plus_qv": float(np.sum(np.asarray(record["q"], dtype=np.float64))),
        "process": np.asarray(record["process"], dtype=np.float64).tolist(),
        "image_loss": float(record["image_loss"]),
        "normalized_style": float(record["normalized_style"]),
        "normalized_content": float(record["normalized_content"]),
        "normalized_boundary": float(record["normalized_boundary"]),
        "total_loss": float(record["total_loss"]),
        "melt_guard": float(record["melt_guard"]),
        "fired_count": int(record["fired_count"]),
        "blocked_count": int(record["blocked_count"]),
        "maximum_opportunities": int(record["maximum_opportunities"]),
        "melt_x_extent_um": float(record["melt_x_extent_um"]),
        "melt_depth_um": float(record["melt_depth_um"]),
        "touches_x_boundary": bool(record["touches_x_boundary"]),
        "touches_bottom": bool(record["touches_bottom"]),
    }
    if "mask_hat" in record:
        output["mask_hat"] = float(record["mask_hat"])
        output["L_opt"] = float(record.get("L_opt", record["total_loss"]))
    return output, True


def history_row(
    update,
    record,
    best_image,
    best_boundary,
    delta_q=(0.0, 0.0),
    *,
    segment_start=0,
    boundary_beta=BOUNDARY_BETA,
    normalizers=(1.0, 1.0, 1.0),
):
    gradient = record["gradient"]
    delta = np.asarray(delta_q, dtype=np.float64)
    scales = np.asarray(normalizers, dtype=np.float64)
    if delta.shape != (2,) or not np.all(np.isfinite(delta)):
        raise ValueError("delta_q must contain two finite values")
    if (
        scales.shape != (3,)
        or not np.all(np.isfinite(scales))
        or np.any(scales <= 0.0)
    ):
        raise ValueError("normalizers must contain three positive finite values")
    return {
        "update": int(update),
        "global_update": int(update),
        "segment_update": int(update) - int(segment_start),
        "boundary_beta": float(boundary_beta),
        "qP": float(record["q"][0]),
        "qv": float(record["q"][1]),
        "delta_qP": float(delta[0]),
        "delta_qv": float(delta[1]),
        "qP_plus_qv": float(record["q"][0] + record["q"][1]),
        "power_W": float(record["process"][0]),
        "velocity_mm_per_s": float(record["process"][1]),
        "total_loss": float(record["total_loss"]),
        "image_loss": float(record["image_loss"]),
        "style_loss_raw": float(
            record.get(
                "style_loss_raw", record["normalized_style"] * scales[0]
            )
        ),
        "content_loss_raw": float(
            record.get(
                "content_loss_raw", record["normalized_content"] * scales[1]
            )
        ),
        "boundary_mse_raw": float(
            record.get(
                "boundary_mse_raw", record["normalized_boundary"] * scales[2]
            )
        ),
        "S0": float(scales[0]),
        "C0": float(scales[1]),
        "B0": float(scales[2]),
        "normalized_style": float(record["normalized_style"]),
        "normalized_content": float(record["normalized_content"]),
        "normalized_boundary": float(record["normalized_boundary"]),
        "melt_guard": float(record["melt_guard"]),
        "gradient_qP": "" if gradient is None else float(gradient[0]),
        "gradient_qv": "" if gradient is None else float(gradient[1]),
        "gradient_norm": "" if gradient is None else float(np.linalg.norm(gradient)),
        "fired_count": int(record["fired_count"]),
        "blocked_count": int(record["blocked_count"]),
        "maximum_opportunities": int(record["maximum_opportunities"]),
        "melt_x_extent_um": float(record["melt_x_extent_um"]),
        "melt_depth_um": float(record["melt_depth_um"]),
        "touches_x_boundary": bool(record["touches_x_boundary"]),
        "touches_bottom": bool(record["touches_bottom"]),
        "best_image_loss_so_far": float(best_image["image_loss"]),
        "best_image_update_so_far": int(best_image["update"]),
        "best_boundary_so_far": float(best_boundary["normalized_boundary"]),
        "best_boundary_update_so_far": int(best_boundary["update"]),
        "gradient_runtime_seconds": (
            ""
            if record["gradient_runtime_seconds"] is None
            else float(record["gradient_runtime_seconds"])
        ),
    }


def scheduled_history_row(
    update,
    record,
    best_image,
    best_boundary,
    delta_q=(0.0, 0.0),
    *,
    segment_start=50,
    boundary_beta=10.0,
    normalizers=(1.0, 1.0, 1.0),
    morphology_weights=DEFAULT_MORPHOLOGY_WEIGHTS,
):
    weights = validate_morphology_weights(morphology_weights)
    row = history_row(
        update,
        record,
        best_image,
        best_boundary,
        delta_q=delta_q,
        segment_start=segment_start,
        boundary_beta=boundary_beta,
        normalizers=normalizers,
    )
    row.update(
        {
            "lambda_mask": float(record["lambda_mask"]),
            "mask_hat": float(record["mask_hat"]),
            "weighted_mask_loss": float(record["weighted_mask_loss"]),
            "L_opt": float(record["L_opt"]),
            "image_gradient_norm": (
                ""
                if record["image_gradient"] is None
                else float(np.linalg.norm(record["image_gradient"]))
            ),
            "vgg_loss": float(
                weights[0] * record["normalized_style"]
                + weights[1] * record["normalized_content"]
            ),
            "vgg_gradient_norm": (
                ""
                if record["image_gradient"] is None
                or weights[2] != 0.0
                else float(np.linalg.norm(record["image_gradient"]))
            ),
            "mask_gradient_norm": (
                ""
                if record["mask_gradient"] is None
                else float(np.linalg.norm(record["mask_gradient"]))
            ),
            "weighted_mask_gradient_norm": (
                ""
                if record["mask_gradient"] is None
                else float(
                    record["lambda_mask"]
                    * np.linalg.norm(record["mask_gradient"])
                )
            ),
            "guard_gradient_norm": (
                ""
                if record.get("guard_gradient") is None
                else float(np.linalg.norm(record["guard_gradient"]))
            ),
            "scientific_best_image": float(best_image["image_loss"]),
        }
    )
    return row


def cross_init_history_row(
    update,
    record,
    best_image,
    best_boundary,
    delta_q=(0.0, 0.0),
    *,
    segment_start=0,
    boundary_beta=10.0,
    normalizers=(1.0, 1.0, 1.0),
):
    """Return the pure-VGG cross-initial-structure monitoring contract."""
    row = history_row(
        update,
        record,
        best_image,
        best_boundary,
        delta_q=delta_q,
        segment_start=segment_start,
        boundary_beta=boundary_beta,
        normalizers=normalizers,
    )
    row.update(
        {
            "mask_hat": float(record["mask_hat"]),
            "L_opt": float(record.get("L_opt", record["total_loss"])),
            "P_W": float(record["process"][0]),
            "v_mm_per_s": float(record["process"][1]),
            "style_hat": float(record["normalized_style"]),
            "content_hat": float(record["normalized_content"]),
            "L_VGG": float(record["image_loss"]),
            "boundary_hat": float(record["normalized_boundary"]),
            "L_guard": float(record["melt_guard"]),
            "fired": int(record["fired_count"]),
            "blocked": int(record["blocked_count"]),
            "software_valid": bool(record["software_valid"]),
            "best_L_VGG_so_far": float(best_image["image_loss"]),
        }
    )
    return row


def content_only_history_row(
    update,
    record,
    best_image,
    best_boundary,
    delta_q=(0.0, 0.0),
    *,
    segment_start=0,
    boundary_beta=10.0,
    normalizers=(1.0, 1.0, 1.0),
):
    """Return the pure-Content trajectory with detached monitors."""
    row = history_row(
        update,
        record,
        best_image,
        best_boundary,
        delta_q=delta_q,
        segment_start=segment_start,
        boundary_beta=boundary_beta,
        normalizers=normalizers,
    )
    row.update(
        {
            "mask_hat": float(record["mask_hat"]),
            "L_opt": float(record.get("L_opt", record["total_loss"])),
            "P_W": float(record["process"][0]),
            "v_mm_per_s": float(record["process"][1]),
            "style_hat": float(record["normalized_style"]),
            "content_hat": float(record["normalized_content"]),
            "L_content": float(record["image_loss"]),
            "boundary_hat": float(record["normalized_boundary"]),
            "L_guard": float(record["melt_guard"]),
            "fired": int(record["fired_count"]),
            "blocked": int(record["blocked_count"]),
            "software_valid": bool(record["software_valid"]),
            "best_content_so_far": float(best_image["image_loss"]),
        }
    )
    return row


def validate_complete_history(rows, n_updates=N_UPDATES, *, segment_start=0):
    expected = int(n_updates) - int(segment_start)
    if len(rows) != expected + 1:
        raise RuntimeError(f"expected {expected + 1} states, found {len(rows)}")
    expected_updates = list(range(int(segment_start), int(n_updates) + 1))
    if [int(row["update"]) for row in rows] != expected_updates:
        raise RuntimeError(
            f"history updates must be exactly {segment_start}..{n_updates}"
        )
    for row in rows[:-1]:
        if row["gradient_qP"] == "" or row["gradient_runtime_seconds"] == "":
            raise RuntimeError("optimization states must contain gradient fields")
    if any(
        rows[-1][field] != ""
        for field in (
            "gradient_qP",
            "gradient_qv",
            "gradient_norm",
            "gradient_runtime_seconds",
        )
    ):
        raise RuntimeError("final pure-hard state must have empty gradient fields")
    trajectory = np.asarray(
        [
            (
                float(row["qP"]),
                float(row["qv"]),
                float(row["delta_qP"]),
                float(row["delta_qv"]),
                float(row["qP_plus_qv"]),
            )
            for row in rows
        ],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(trajectory)):
        raise RuntimeError("q trajectory fields must be finite")
    if not np.allclose(trajectory[:, 4], trajectory[:, 0] + trajectory[:, 1]):
        raise RuntimeError("qP_plus_qv does not match the q trajectory")
    if int(segment_start) == 0 and not np.allclose(trajectory[0, 2:4], 0.0):
        raise RuntimeError("update 0 must have zero q deltas")
    if len(rows) > 1 and not np.allclose(
        trajectory[1:, 2:4], np.diff(trajectory[:, :2], axis=0)
    ):
        raise RuntimeError("q deltas do not match consecutive q states")


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def adam_checkpoint_configuration(
    *,
    n_steps,
    learning_rate,
    boundary_beta,
    normalizers,
    morphology_weights=DEFAULT_MORPHOLOGY_WEIGHTS,
    mask_policy=None,
    remat_mode="two_level",
    remat_chunk_steps=REMAT_CHUNK_STEPS,
):
    weights = validate_morphology_weights(morphology_weights)
    configuration = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "initial_process": INITIAL_PROCESS,
        "target_process": TARGET_PROCESS,
        "n_steps": int(n_steps),
        "capacity": CAPACITY,
        "mean_undercooling_K": MEAN_UNDERCOOLING_K,
        "std_undercooling_K": STD_UNDERCOOLING_K,
        "q_occ_max": Q_OCC_MAX,
        "bank_sha256": EXPECTED_BANK_SHA256,
        "boundary_beta": float(boundary_beta),
        "normalizers": np.asarray(normalizers, dtype=np.float64).tolist(),
        "image_loss": morphology_formula(weights),
        "pf_integrator": "custom_vjp",
        "backward_kind": "time_only",
        "remat_mode": str(remat_mode),
        "remat_chunk_steps": int(remat_chunk_steps),
        "adam": {
            "learning_rate": float(learning_rate),
            "beta1": BETA1,
            "beta2": BETA2,
            "epsilon": ADAM_EPSILON,
            "dtype": "float32",
        },
    }
    if weights != DEFAULT_MORPHOLOGY_WEIGHTS:
        configuration["morphology_weights"] = list(weights)
    if mask_policy is not None:
        configuration["mask_policy"] = _jsonable(mask_policy)
    return configuration


def save_adam_checkpoint(
    path,
    *,
    q,
    previous_q,
    optimizer_state,
    next_update,
    segment_start,
    history,
    best_image,
    best_boundary,
    refreshes,
    configuration,
    accumulated_seconds,
    resume_count,
    resume_reference,
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    adam, empty = optimizer_state
    if not isinstance(adam, optax.ScaleByAdamState) or not isinstance(
        empty, optax.EmptyState
    ):
        raise TypeError("checkpoint only supports the frozen Optax Adam state")
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            q=np.asarray(q, dtype=np.float32),
            previous_q=np.asarray(previous_q, dtype=np.float32),
            adam_count=np.asarray(adam.count, dtype=np.int32),
            adam_mu=np.asarray(adam.mu, dtype=np.float32),
            adam_nu=np.asarray(adam.nu, dtype=np.float32),
            next_update=np.asarray(int(next_update), dtype=np.int32),
            segment_start=np.asarray(int(segment_start), dtype=np.int32),
            history_json=np.asarray(json.dumps(_jsonable(history), sort_keys=True)),
            best_image_json=np.asarray(
                json.dumps(_jsonable(best_image), sort_keys=True)
            ),
            best_boundary_json=np.asarray(
                json.dumps(_jsonable(best_boundary), sort_keys=True)
            ),
            refreshes_json=np.asarray(
                json.dumps(_jsonable(refreshes), sort_keys=True)
            ),
            configuration_json=np.asarray(
                json.dumps(_jsonable(configuration), sort_keys=True)
            ),
            accumulated_seconds=np.asarray(float(accumulated_seconds)),
            resume_count=np.asarray(int(resume_count), dtype=np.int32),
            resume_reference_json=np.asarray(
                json.dumps(_jsonable(resume_reference), sort_keys=True)
            ),
        )
    os.replace(temporary, path)


def retain_update_checkpoint(latest_path, next_update):
    """Hard-link one immutable update checkpoint beside the rolling latest file."""
    latest_path = Path(latest_path)
    if not isinstance(next_update, int) or isinstance(next_update, bool):
        raise TypeError("next checkpoint update must be an integer")
    if next_update <= 0:
        raise ValueError("next checkpoint update must be positive")
    stem = latest_path.stem
    base = stem.removesuffix("_latest")
    retained = latest_path.with_name(
        f"{base}_u{next_update:04d}{latest_path.suffix}"
    )
    os.link(latest_path, retained)
    return retained


def load_adam_checkpoint(path, configuration):
    with np.load(Path(path), allow_pickle=False) as archive:
        stored_configuration = json.loads(
            str(archive["configuration_json"].item())
        )
        if stored_configuration != _jsonable(configuration):
            raise RuntimeError("checkpoint configuration does not match this run")
        q = np.asarray(archive["q"], dtype=np.float32)
        previous_q = np.asarray(archive["previous_q"], dtype=np.float32)
        count = np.asarray(archive["adam_count"], dtype=np.int32)
        mu = np.asarray(archive["adam_mu"], dtype=np.float32)
        nu = np.asarray(archive["adam_nu"], dtype=np.float32)
        next_update = int(archive["next_update"])
        segment_start = int(archive["segment_start"])
        history = json.loads(str(archive["history_json"].item()))
        best_image = json.loads(str(archive["best_image_json"].item()))
        best_boundary = json.loads(str(archive["best_boundary_json"].item()))
        refreshes = json.loads(str(archive["refreshes_json"].item()))
        accumulated_seconds = float(archive["accumulated_seconds"])
        resume_count = int(archive["resume_count"])
        resume_reference = json.loads(
            str(archive["resume_reference_json"].item())
        )
    if q.shape != (2,) or previous_q.shape != (2,):
        raise RuntimeError("checkpoint q arrays have the wrong shape")
    if mu.shape != (2,) or nu.shape != (2,):
        raise RuntimeError("checkpoint Adam arrays have the wrong shape")
    if not all(
        np.all(np.isfinite(values))
        for values in (q, previous_q, mu, nu)
    ):
        raise RuntimeError("checkpoint contains non-finite Adam data")
    if int(count) != next_update:
        raise RuntimeError("checkpoint Adam count and next update differ")
    if next_update < segment_start:
        raise RuntimeError("checkpoint next update precedes its segment")
    expected_updates = list(range(segment_start, next_update))
    if [int(row["update"]) for row in history] != expected_updates:
        raise RuntimeError("checkpoint segment history is not contiguous")
    if any(row["gradient_qP"] == "" for row in history):
        raise RuntimeError("checkpoint history contains a terminal row")
    if not isinstance(refreshes, dict) or set(refreshes) != {"image", "boundary"}:
        raise RuntimeError("checkpoint refresh history is invalid")
    optimizer_state = (
        optax.ScaleByAdamState(
            count=jnp.asarray(count),
            mu=jnp.asarray(mu),
            nu=jnp.asarray(nu),
        ),
        optax.EmptyState(),
    )
    return {
        "q": q,
        "previous_q": previous_q,
        "optimizer_state": optimizer_state,
        "next_update": next_update,
        "segment_start": segment_start,
        "history": history,
        "best_image": best_image,
        "best_boundary": best_boundary,
        "refreshes": refreshes,
        "accumulated_seconds": accumulated_seconds,
        "resume_count": resume_count,
        "resume_reference": resume_reference,
    }


def _prepare_output(output_dir, *, resume_from=None):
    output = Path(output_dir).resolve()
    live_log = output / "logs" / "run.log"
    if resume_from is None and output.exists():
        existing = [
            path
            for path in output.rglob("*")
            if path.is_file() and path != live_log
        ]
        if existing:
            raise FileExistsError(f"refusing to overwrite nonempty {output}")
    reports = output / "reports"
    figures = output / "figures"
    checkpoints = output / "checkpoints"
    logs = output / "logs"
    reports.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    checkpoints.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    return output, reports, figures, checkpoints


def _write_history(path, rows, *, fieldnames=CSV_FIELDS):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _read_history(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def validate_prefix_history(rows, *, split_update=50):
    if len(rows) != split_update + 1:
        raise RuntimeError("prefix history must contain updates 0 through 50")
    if [int(row["update"]) for row in rows] != list(range(split_update + 1)):
        raise RuntimeError("prefix history updates must be exactly 0..50")
    if rows[-1]["gradient_qP"] != "":
        raise RuntimeError("prefix update 50 must be a pure-hard state")


def seed_best_from_prefix(rows, *, key):
    if key not in ("image_loss", "normalized_boundary"):
        raise ValueError("prefix best key must be image_loss or normalized_boundary")
    best = None
    for row in rows:
        guard = float(row["melt_guard"])
        value = float(row[key])
        if not np.isfinite(guard) or guard > MELT_GUARD_ZERO_TOLERANCE:
            continue
        if not np.isfinite(value) or (best is not None and value >= float(best[key])):
            continue
        best = {
            "update": int(row["update"]),
            "q": [float(row["qP"]), float(row["qv"])],
            "qP_plus_qv": float(row["qP_plus_qv"]),
            "process": [float(row["power_W"]), float(row["velocity_mm_per_s"])],
            "image_loss": float(row["image_loss"]),
            "normalized_style": float(row["normalized_style"]),
            "normalized_content": float(row["normalized_content"]),
            "normalized_boundary": float(row["normalized_boundary"]),
            "total_loss": float(row["total_loss"]),
            "melt_guard": guard,
            "fired_count": int(row["fired_count"]),
            "blocked_count": int(row["blocked_count"]),
            "maximum_opportunities": int(row["maximum_opportunities"]),
            "melt_x_extent_um": float(row["melt_x_extent_um"]),
            "melt_depth_um": float(row["melt_depth_um"]),
            "touches_x_boundary": str(row["touches_x_boundary"]).lower() == "true",
            "touches_bottom": str(row["touches_bottom"]).lower() == "true",
        }
    if best is None:
        raise RuntimeError("prefix history contains no guard-zero best state")
    return best


def stitch_schedule_history(prefix_rows, prefix_mask_hats, segment_rows):
    validate_prefix_history(prefix_rows)
    mask_values = np.asarray(prefix_mask_hats, dtype=np.float64)
    if mask_values.shape != (50,) or not np.all(np.isfinite(mask_values)):
        raise RuntimeError("prefix mask values must contain 50 finite entries")
    if [int(row["update"]) for row in segment_rows] != list(range(50, 101)):
        raise RuntimeError("schedule segment must contain updates 50..100")
    stitched = []
    for source, mask_hat in zip(prefix_rows[:50], mask_values, strict=True):
        row = {field: source.get(field, "") for field in SCHEDULE_CSV_FIELDS}
        row.update(
            {
                "lambda_mask": 0.0,
                "mask_hat": float(mask_hat),
                "weighted_mask_loss": 0.0,
                "L_opt": float(source["total_loss"]),
                "image_gradient_norm": float(source["gradient_norm"]),
                "mask_gradient_norm": "",
                "weighted_mask_gradient_norm": 0.0,
                "guard_gradient_norm": "",
                "scientific_best_image": float(source["best_image_loss_so_far"]),
            }
        )
        stitched.append(row)
    stitched.extend(dict(row) for row in segment_rows)
    if [int(row["update"]) for row in stitched] != list(range(101)):
        raise RuntimeError("stitched schedule history must contain updates 0..100")
    return stitched


def _boundary_image(
    eta,
    shape,
    fixed_roi,
    bounding_box,
    *,
    boundary_beta=BOUNDARY_BETA,
):
    return np.asarray(
        roi_soft_boundary(
            jnp.asarray(_eta_xz(eta, shape)),
            jnp.asarray(fixed_roi, dtype=jnp.float32),
            bounding_box,
            beta=boundary_beta,
        ),
        dtype=np.float32,
    )


def _boundary_mse(candidate, target):
    left = np.asarray(candidate, dtype=np.float64)
    right = np.asarray(target, dtype=np.float64)
    if left.shape != right.shape or left.ndim != 2:
        raise ValueError("boundary images must share one two-dimensional shape")
    return float(np.mean((left - right) ** 2))


def _software_valid(auxiliary, gradient):
    values = np.asarray(gradient, dtype=np.float64)
    return bool(
        values.shape == (2,)
        and np.all(np.isfinite(values))
        and _backward_result_valid(auxiliary)
    )


def _record_from_gradient(
    q,
    value,
    elapsed,
    normalizers,
    spacing_um,
    morphology_weights=DEFAULT_MORPHOLOGY_WEIGHTS,
):
    (total_loss, auxiliary), gradient = value
    gradient_host = np.asarray(gradient, dtype=np.float64)
    components = normalized_image_components(
        auxiliary["style_loss"],
        auxiliary["content_loss"],
        auxiliary["boundary_mse"],
        normalizers,
        morphology_weights,
    )
    record = {
        "q": np.asarray(q, dtype=np.float64),
        "process": np.asarray(auxiliary["process"], dtype=np.float64),
        "total_loss": float(total_loss),
        "style_loss_raw": float(auxiliary["style_loss"]),
        "content_loss_raw": float(auxiliary["content_loss"]),
        "boundary_mse_raw": float(auxiliary["boundary_mse"]),
        **components,
        "melt_guard": float(auxiliary["melt_guard"]),
        "gradient": gradient_host,
        "gradient_runtime_seconds": float(elapsed),
        "fired_count": int(np.count_nonzero(auxiliary["fired"])),
        "blocked_count": int(np.count_nonzero(auxiliary["blocked"])),
        "maximum_opportunities": int(auxiliary["maximum_opportunities"]),
        "software_valid": _software_valid(auxiliary, gradient_host),
        "overflow_count": int(auxiliary["overflow_count"]),
        "invalid_time_count": int(auxiliary["invalid_time_count"]),
        "ordering_error_count": int(auxiliary["ordering_error_count"]),
        **xz_melt_metrics(auxiliary["maximum_temperature_xz"], spacing_um),
    }
    if "mask_hat" in auxiliary:
        record.update(
            {
                "mask_hat": float(auxiliary["mask_hat"]),
                "L_opt": float(auxiliary.get("L_opt", total_loss)),
                "lambda_mask": float(auxiliary.get("lambda_mask", 0.0)),
                "weighted_mask_loss": float(
                    auxiliary.get("weighted_mask_loss", 0.0)
                ),
            }
        )
    if "image_gradient" in auxiliary:
        record.update(
            {
                "image_gradient": np.asarray(
                    auxiliary["image_gradient"], dtype=np.float64
                ),
                "mask_gradient": np.asarray(
                    auxiliary["mask_gradient"], dtype=np.float64
                ),
                "guard_gradient": np.asarray(
                    auxiliary["guard_gradient"], dtype=np.float64
                ),
                "image_gradient_runtime_seconds": float(
                    auxiliary["image_gradient_runtime_seconds"]
                ),
                "mask_gradient_runtime_seconds": float(
                    auxiliary["mask_gradient_runtime_seconds"]
                ),
                "guard_gradient_runtime_seconds": float(
                    auxiliary["guard_gradient_runtime_seconds"]
                ),
            }
        )
    return record


def _hard_record(
    q,
    result,
    *,
    fixed_roi,
    bounding_box,
    target_boundary,
    normalizers,
    shape,
    spacing_um,
    boundary_mask,
    boundary_beta,
    morphology_weights=DEFAULT_MORPHOLOGY_WEIGHTS,
    melt_guard_in_objective=True,
):
    boundary = _boundary_image(
        result["eta"],
        shape,
        fixed_roi,
        bounding_box,
        boundary_beta=boundary_beta,
    )
    components = vgg_bridge.components_np(boundary[None, ...])
    boundary_mse = _boundary_mse(boundary, target_boundary)
    normalized = normalized_image_components(
        components["style"],
        components["content"],
        boundary_mse,
        normalizers,
        morphology_weights,
    )
    maximum_xz = _hard_maximum_xz(result, shape)
    guard = float(melt_guard_from_xz_maximum(maximum_xz, boundary_mask))
    return {
        "q": np.asarray(q, dtype=np.float64),
        "process": np.asarray(process_from_q(q), dtype=np.float64),
        "total_loss": float(
            normalized["image_loss"]
            + (guard if melt_guard_in_objective else 0.0)
        ),
        "style_loss_raw": float(components["style"]),
        "content_loss_raw": float(components["content"]),
        "boundary_mse_raw": float(boundary_mse),
        **normalized,
        "melt_guard": guard,
        "gradient": None,
        "gradient_runtime_seconds": None,
        **_hard_counts(result),
        "maximum_opportunities": int(result["maximum_crossings"]),
        "software_valid": bool(_hard_result_valid(result)),
        "overflow_count": int(result["overflow_count"]),
        "invalid_time_count": int(result["invalid_time_count"]),
        "ordering_error_count": int(result["ordering_error_count"]),
        **xz_melt_metrics(maximum_xz, spacing_um),
    }


def _partial_summary(history, best_image, best_boundary, refreshes, *, task_name):
    return {
        "task": task_name,
        "complete": False,
        "completed_gradient_updates": len(history),
        "history_row_count": len(history),
        "best_image": best_image,
        "best_boundary": best_boundary,
        "best_refresh_sequence": refreshes,
    }


def _gradient_timing(rows, *, n_updates=N_UPDATES, segment_start=0):
    values = np.asarray(
        [float(row["gradient_runtime_seconds"]) for row in rows[:-1]],
        dtype=np.float64,
    )
    expected = int(n_updates) - int(segment_start)
    if values.shape != (expected,) or not np.all(np.isfinite(values)):
        raise RuntimeError(
            f"complete segment requires {expected} finite gradient runtimes"
        )
    return {
        "median_seconds": float(np.median(values)),
        "min_seconds": float(np.min(values)),
        "max_seconds": float(np.max(values)),
    }


def normalize_snapshot_updates(snapshot_updates, *, n_updates):
    values = tuple(snapshot_updates)
    if any(
        not isinstance(value, int) or isinstance(value, bool) for value in values
    ):
        raise ValueError("snapshot updates must be integers")
    if any(value < 0 or value > n_updates for value in values):
        raise ValueError(f"snapshot updates must lie within 0..{n_updates}")
    return tuple(sorted(set(values)))


def pure_vgg_milestone_update(n_updates):
    """Keep the 50-step midpoint while supporting focused short runs."""
    if not isinstance(n_updates, int) or isinstance(n_updates, bool):
        raise TypeError("n_updates must be an integer")
    if n_updates < 1:
        raise ValueError("n_updates must be positive")
    return 25 if n_updates >= 25 else 1


def missing_snapshot_updates(snapshot_updates, cached_updates):
    cached = set(cached_updates)
    return tuple(update for update in snapshot_updates if update not in cached)


def gradient_behavior(rows):
    gradient_rows = [row for row in rows if row["gradient_norm"] != ""]
    zero_updates = [
        int(row["update"])
        for row in gradient_rows
        if float(row["gradient_norm"]) == 0.0
    ]
    zero_intervals = []
    for update in zero_updates:
        if not zero_intervals or update != zero_intervals[-1][1] + 1:
            zero_intervals.append([update, update])
        else:
            zero_intervals[-1][1] = update
    first_zero = None if not zero_updates else zero_updates[0]
    reappearances = []
    if first_zero is not None:
        for row in gradient_rows:
            update = int(row["update"])
            norm = float(row["gradient_norm"])
            if update > first_zero and norm != 0.0:
                reappearances.append(
                    {
                        "update": update,
                        "gradient_norm": norm,
                        "gradient_qP": float(row["gradient_qP"]),
                        "gradient_qv": float(row["gradient_qv"]),
                        "power_W": float(row["power_W"]),
                        "velocity_mm_per_s": float(row["velocity_mm_per_s"]),
                    }
                )
    relevant_updates = [
        int(row["update"])
        for row in gradient_rows
        if float(row["gradient_norm"]) > GRADIENT_RELEVANCE_TOLERANCE
    ]
    irrelevant_updates = [
        int(row["update"])
        for row in gradient_rows
        if float(row["gradient_norm"]) <= GRADIENT_RELEVANCE_TOLERANCE
    ]
    irrelevant_intervals = []
    for update in irrelevant_updates:
        if not irrelevant_intervals or update != irrelevant_intervals[-1][1] + 1:
            irrelevant_intervals.append([update, update])
        else:
            irrelevant_intervals[-1][1] = update
    checkpoints = {}
    for row in gradient_rows:
        update = int(row["update"])
        if update in (0, 1, 2, 10, 20, 30, 40, 49):
            checkpoints[str(update)] = {
                "gradient_norm": float(row["gradient_norm"]),
                "gradient_qP": float(row["gradient_qP"]),
                "gradient_qv": float(row["gradient_qv"]),
            }
    late_rows = gradient_rows[-10:]
    late_norms = np.asarray(
        [float(row["gradient_norm"]) for row in late_rows], dtype=np.float64
    )
    return {
        "first_exact_zero_update": first_zero,
        "exact_zero_intervals": zero_intervals,
        "nonzero_reappearances_after_first_zero": reappearances,
        "relevance_tolerance": GRADIENT_RELEVANCE_TOLERANCE,
        "relevant_gradient_update_count": len(relevant_updates),
        "relevant_gradient_updates": relevant_updates,
        "irrelevant_gradient_intervals": irrelevant_intervals,
        "checkpoint_gradients": checkpoints,
        "last_ten_gradient_range": {
            "first_update": int(late_rows[0]["update"]),
            "last_update": int(late_rows[-1]["update"]),
            "minimum": float(np.min(late_norms)),
            "maximum": float(np.max(late_norms)),
            "median": float(np.median(late_norms)),
            "relevant_count": int(
                np.count_nonzero(late_norms > GRADIENT_RELEVANCE_TOLERANCE)
            ),
        },
    }


def _style_axis(axis):
    axis.grid(False)
    axis.tick_params(
        direction="in", width=0.88, length=3.0, top=False, right=False
    )
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("#202124")
        spine.set_linewidth(0.88)


def _save_loss_figure(path, rows, *, n_updates=N_UPDATES, segment_start=0):
    updates = np.asarray([row["update"] for row in rows], dtype=np.int32)
    style = np.asarray(
        [row["normalized_style"] for row in rows], dtype=np.float64
    )
    content = np.asarray(
        [row["normalized_content"] for row in rows], dtype=np.float64
    )
    boundary = np.asarray(
        [row["normalized_boundary"] for row in rows], dtype=np.float64
    )
    total = np.asarray(
        [row["total_loss"] for row in rows], dtype=np.float64
    )
    gradient_rows = [row for row in rows if row["gradient_norm"] != ""]
    gradient_updates = np.asarray(
        [row["update"] for row in gradient_rows], dtype=np.int32
    )
    gradient_norm = np.asarray(
        [row["gradient_norm"] for row in gradient_rows], dtype=np.float64
    )
    display_floor = float(np.nextafter(np.float32(0.0), np.float32(1.0)))
    gradient_display = np.maximum(gradient_norm, display_floor)
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(110.0 / 25.4, 85.0 / 25.4),
        sharex=True,
        gridspec_kw={"hspace": 0.10, "height_ratios": (1.15, 1.0)},
    )
    total_line = axes[0].plot(
        updates,
        total,
        color="#202124",
        linewidth=1.55,
        label="Total loss",
    )[0]
    component_axis = axes[0].twinx()
    style_line = component_axis.plot(
        updates,
        style,
        color="#2166AC",
        linewidth=1.25,
        label="Style",
    )[0]
    content_line = component_axis.plot(
        updates,
        content,
        color="#7B6BA8",
        linewidth=1.25,
        label="Content",
    )[0]
    boundary_line = component_axis.plot(
        updates,
        boundary,
        color="#B23A48",
        linewidth=1.25,
        label="Boundary",
    )[0]
    axes[0].set_ylabel("Total loss")
    component_axis.set_ylabel("Normalized component")
    component_axis.grid(False)
    component_axis.tick_params(
        axis="y",
        direction="in",
        width=0.88,
        length=3.0,
        left=False,
        right=True,
        labelleft=False,
        labelright=True,
        colors="#202124",
    )
    for name, spine in component_axis.spines.items():
        spine.set_visible(name == "right")
        spine.set_color("#202124")
        spine.set_linewidth(0.88)
    axes[0].legend(
        (style_line, content_line, boundary_line, total_line),
        ("Style", "Content", "Boundary", "Total"),
        loc="best",
        ncol=2,
        fontsize=6.5,
        frameon=False,
    )
    axes[1].plot(
        gradient_updates,
        gradient_display,
        color="#3C5488",
        linewidth=1.25,
    )
    axes[1].set_yscale("log")
    axes[1].set_ylabel(r"$\|dL/dq\|_2$")
    axes[1].set_xlabel("Update")
    for axis in axes:
        axis.set_xlim(segment_start, n_updates)
        _style_axis(axis)
    figure.savefig(path, dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _save_schedule_loss_figure(
    path, rows, *, morphology_label="Image", show_mask_weight=True
):
    updates = np.asarray([row["update"] for row in rows], dtype=np.int32)
    image = np.asarray([row["image_loss"] for row in rows], dtype=np.float64)
    best = np.asarray(
        [row["scientific_best_image"] for row in rows], dtype=np.float64
    )
    mask = np.asarray([row["mask_hat"] for row in rows], dtype=np.float64)
    figure, axis = plt.subplots(figsize=(150.0 / 25.4, 82.0 / 25.4))
    loss_label = r"$L_{VGG}$" if morphology_label == "VGG" else r"$L_{image}$"
    best_label = (
        r"Best $L_{VGG}$" if morphology_label == "VGG" else r"Best $L_{image}$"
    )
    image_line = axis.plot(
        updates, image, color="#202124", linewidth=1.55, label=loss_label
    )[0]
    best_line = axis.plot(
        updates,
        best,
        color="#B23A48",
        linewidth=1.35,
        linestyle="--",
        label=best_label,
    )[0]
    right = axis.twinx()
    mask_line = right.plot(
        updates, mask, color="#225EA8", linewidth=1.35, label=r"$\hat{L}_{mask}$"
    )[0]
    weight_line = None
    if show_mask_weight:
        weight = np.asarray(
            [row["lambda_mask"] for row in rows], dtype=np.float64
        )
        weight_line = right.plot(
            updates,
            weight,
            color="#409A99",
            linewidth=1.35,
            label=r"$\lambda_{mask}$",
        )[0]
    axis.set_xlabel("Update")
    axis.set_ylabel("VGG loss" if morphology_label == "VGG" else "Image loss")
    right.set_ylabel("Mask" if not show_mask_weight else "Mask / weight")
    axis.set_xlim(int(updates.min()), int(updates.max()))
    _style_axis(axis)
    right.grid(False)
    right.tick_params(
        axis="y", direction="in", width=0.88, length=3.0, left=False, right=True
    )
    for spine in right.spines.values():
        spine.set_visible(True)
        spine.set_color("#202124")
        spine.set_linewidth(0.88)
    handles = [image_line, best_line, mask_line]
    labels = [loss_label, best_label, r"$\hat{L}_{mask}$"]
    if weight_line is not None:
        handles.append(weight_line)
        labels.append(r"$\lambda_{mask}$")
    axis.legend(handles, labels, loc="best", ncol=2, frameon=False)
    figure.savefig(path, dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _save_boundary_monitor_figure(path, rows):
    updates = np.asarray([row["update"] for row in rows], dtype=np.int32)
    boundary = np.asarray(
        [row["normalized_boundary"] for row in rows], dtype=np.float64
    )
    if not np.all(np.isfinite(boundary)):
        raise RuntimeError("boundary monitor history must be finite")
    figure, axis = plt.subplots(figsize=(150.0 / 25.4, 82.0 / 25.4))
    axis.plot(
        updates,
        boundary,
        color="#225EA8",
        linewidth=1.55,
        label=r"$\hat{L}_{boundary}$",
    )
    axis.set_xlim(int(updates.min()), int(updates.max()))
    axis.set_xlabel("Update")
    axis.set_ylabel("Boundary monitor")
    axis.legend(loc="best", frameon=False)
    _style_axis(axis)
    figure.savefig(path, dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _save_cross_init_loss_figure(path, rows):
    updates = np.asarray([row["update"] for row in rows], dtype=np.int32)
    loss = np.asarray([row["image_loss"] for row in rows], dtype=np.float64)
    best = np.asarray(
        [row["best_image_loss_so_far"] for row in rows], dtype=np.float64
    )
    if not np.all(np.isfinite(loss)) or not np.all(np.isfinite(best)):
        raise RuntimeError("cross-init VGG loss history must be finite")
    figure, axis = plt.subplots(figsize=(118.0 / 25.4, 76.0 / 25.4))
    axis.plot(
        updates,
        loss,
        color="#202124",
        linewidth=1.7,
        label=r"$L_{VGG}$",
    )
    axis.plot(
        updates,
        best,
        color="#B23A48",
        linewidth=1.5,
        linestyle="--",
        label="Best so far",
    )
    axis.set_xlim(int(updates.min()), int(updates.max()))
    axis.set_xlabel("Update")
    axis.set_ylabel("VGG loss")
    axis.legend(loc="best", frameon=False)
    _style_axis(axis)
    figure.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _save_cross_init_monitor_figure(path, rows):
    updates = np.asarray([row["update"] for row in rows], dtype=np.int32)
    series = (
        ("normalized_style", "Style", "#2166AC"),
        ("normalized_content", "Content", "#7B6BA8"),
        ("normalized_boundary", "Boundary", "#B23A48"),
        ("mask_hat", "Mask", "#409A99"),
    )
    figure, axis = plt.subplots(figsize=(118.0 / 25.4, 76.0 / 25.4))
    for field, label, color in series:
        values = np.asarray([row[field] for row in rows], dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise RuntimeError(f"cross-init {field} history must be finite")
        axis.plot(updates, values, color=color, linewidth=1.45, label=label)
    axis.set_xlim(int(updates.min()), int(updates.max()))
    axis.set_xlabel("Update")
    axis.set_ylabel("Normalized monitor")
    axis.legend(loc="best", ncol=2, frameon=False)
    _style_axis(axis)
    figure.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _save_pure_vgg_loss_figure(path, rows):
    """Plot the frozen pure-VGG components and scientific running best."""
    updates = np.asarray([row["update"] for row in rows], dtype=np.int32)
    series = (
        ("normalized_style", "Style", "#2166AC", "-"),
        ("normalized_content", "Content", "#7B6BA8", "-"),
        ("image_loss", r"$L_{VGG}$", "#202124", "-"),
        ("best_image_loss_so_far", "Best so far", "#B23A48", "--"),
    )
    figure, axis = plt.subplots(figsize=(118.0 / 25.4, 76.0 / 25.4))
    for field, label, color, linestyle in series:
        values = np.asarray([row[field] for row in rows], dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise RuntimeError(f"pure-VGG {field} history must be finite")
        axis.plot(
            updates,
            values,
            color=color,
            linewidth=1.55,
            linestyle=linestyle,
            label=label,
        )
    axis.set_xlim(int(updates.min()), int(updates.max()))
    axis.set_xlabel("Update")
    axis.set_ylabel("Normalized loss")
    axis.legend(loc="best", ncol=2, frameon=False)
    _style_axis(axis)
    figure.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _save_fixed_rectangle_trajectory_figure(path, rows):
    """Plot the pure-VGG objective and normalized P/v trajectory."""
    updates = np.asarray([row["update"] for row in rows], dtype=np.int32)
    series = (
        ("normalized_style", "Style", "#2166AC", "-"),
        ("normalized_content", "Content", "#7B6BA8", "-"),
        ("image_loss", r"$L_{VGG}$", "#202124", "-"),
        ("best_image_loss_so_far", "Best so far", "#B23A48", "--"),
    )
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(128.0 / 25.4, 105.0 / 25.4),
        sharex=True,
        gridspec_kw={"height_ratios": (1.15, 1.0), "hspace": 0.10},
    )
    for field, label, color, linestyle in series:
        values = np.asarray([row[field] for row in rows], dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise RuntimeError(f"fixed-rectangle {field} history must be finite")
        axes[0].plot(
            updates,
            values,
            color=color,
            linewidth=1.55,
            linestyle=linestyle,
            label=label,
        )
    power = np.asarray([row["power_W"] for row in rows], dtype=np.float64)
    velocity = np.asarray(
        [row["velocity_mm_per_s"] for row in rows], dtype=np.float64
    )
    if not np.all(np.isfinite(power)) or not np.all(np.isfinite(velocity)):
        raise RuntimeError("fixed-rectangle process trajectory must be finite")
    axes[1].plot(
        updates,
        power / float(INITIAL_PROCESS[0]),
        color="#2166AC",
        linewidth=1.55,
        label=r"$P/P_0$",
    )
    axes[1].plot(
        updates,
        velocity / float(INITIAL_PROCESS[1]),
        color="#7B6BA8",
        linewidth=1.55,
        label=r"$v/v_0$",
    )
    axes[0].set_ylabel("Normalized loss")
    axes[0].legend(loc="best", ncol=2, frameon=False)
    axes[1].set_xlabel("Update")
    axes[1].set_ylabel("Process / initial")
    axes[1].legend(loc="best", ncol=2, frameon=False)
    for axis in axes:
        axis.set_xlim(int(updates.min()), int(updates.max()))
        _style_axis(axis)
    figure.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _save_content_only_loss_figure(path, rows):
    """Plot Content against its Style monitor and as the sole objective."""
    updates = np.asarray([row["update"] for row in rows], dtype=np.int32)
    content = np.asarray([row["content_hat"] for row in rows], dtype=np.float64)
    style = np.asarray([row["style_hat"] for row in rows], dtype=np.float64)
    if not np.all(np.isfinite(content)) or not np.all(np.isfinite(style)):
        raise RuntimeError("Content and Style histories must be finite")
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(180.0 / 25.4, 72.0 / 25.4),
        gridspec_kw={"wspace": 0.34},
    )
    axes[0].plot(
        updates, content, color="#7B6BA8", linewidth=1.55, label="Content"
    )
    axes[0].plot(
        updates, style, color="#2166AC", linewidth=1.55, label="Style monitor"
    )
    axes[0].set_ylabel("Normalized value")
    axes[0].legend(loc="best", frameon=False)
    axes[1].plot(updates, content, color="#202124", linewidth=1.7)
    axes[1].set_ylabel("Content loss")
    for axis in axes:
        axis.set_xlim(int(updates.min()), int(updates.max()))
        axis.set_xlabel("Update")
        _style_axis(axis)
    figure.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _save_pure_vgg_monitor_figure(path, rows):
    """Plot detached spatial monitors and the usable gradient history."""
    updates = np.asarray([row["update"] for row in rows], dtype=np.int32)
    boundary = np.asarray(
        [row["normalized_boundary"] for row in rows], dtype=np.float64
    )
    mask = np.asarray([row["mask_hat"] for row in rows], dtype=np.float64)
    gradient_rows = [row for row in rows if row["gradient_norm"] != ""]
    gradient_updates = np.asarray(
        [row["update"] for row in gradient_rows], dtype=np.int32
    )
    gradient = np.asarray(
        [row["gradient_norm"] for row in gradient_rows], dtype=np.float64
    )
    if (
        not np.all(np.isfinite(boundary))
        or not np.all(np.isfinite(mask))
        or not np.all(np.isfinite(gradient))
    ):
        raise RuntimeError("pure-VGG monitor histories must be finite")
    gradient = np.maximum(
        gradient,
        float(np.nextafter(np.float32(0.0), np.float32(1.0))),
    )
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(118.0 / 25.4, 86.0 / 25.4),
        sharex=True,
        gridspec_kw={"hspace": 0.12},
    )
    axes[0].plot(
        updates, boundary, color="#B23A48", linewidth=1.55, label="Boundary"
    )
    axes[0].plot(
        updates, mask, color="#409A99", linewidth=1.55, label="Melt mask"
    )
    axes[0].set_ylabel("Normalized monitor")
    axes[0].legend(loc="best", ncol=2, frameon=False)
    axes[1].plot(
        gradient_updates, gradient, color="#3C5488", linewidth=1.55
    )
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Gradient norm")
    axes[1].set_xlabel("Update")
    for axis in axes:
        axis.set_xlim(int(updates.min()), int(updates.max()))
        _style_axis(axis)
    figure.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _save_cross_init_morphology_figure(
    path,
    problem,
    panels,
    colors,
):
    labels = tuple(str(panel[0]) for panel in panels)
    cross_init_plate = (
        len(labels) == 3
        and labels[0] == "Initial A"
        and labels[1].startswith("Best")
        and labels[2] == "Target B"
    )
    content_only_plate = (
        len(labels) == 4
        and labels[0].startswith("Initial")
        and labels[1].startswith("Scientific Best")
        and labels[2].startswith("Final")
        and labels[3] == "Target"
    )
    if not cross_init_plate and not content_only_plate:
        raise ValueError(
            "morphology plate must be a canonical three- or four-state selection"
        )
    field_panels = tuple(
        (
            label,
            process,
            _cross_init_morphology_fields(problem, result, colors),
        )
        for label, process, result in panels
    )
    _save_morphology_fields_figure(path, field_panels, dpi=400)


def _cross_init_morphology_fields(problem, result, colors):
    """Color the melted ROI and outline every full-domain argmax region."""
    shape = tuple(int(value) for value in problem["shape_zyx"])
    eta = np.asarray(result["eta"])
    eta_grid = eta.reshape((*shape, eta.shape[-1]))
    y_index = int(problem["xz_index"])
    eta_xz = eta_grid[:, y_index, :, :]
    dominant_xz = np.argmax(eta_xz, axis=-1)
    liquidus = float(problem["config"].nucleation.liquidus_temperature)
    melted_xz = (
        np.asarray(result["maximum_temperature"]).reshape(shape)[:, y_index, :]
        >= liquidus
    )

    orientation_rgb = np.ones((*dominant_xz.shape, 3), dtype=np.float32)
    orientation_rgb[melted_xz] = np.asarray(colors, dtype=np.float32)[
        dominant_xz[melted_xz]
    ]
    boundary = hard_orientation_boundary(
        dominant_xz, np.ones_like(dominant_xz, dtype=bool)
    )
    return {
        "orientation_rgb": orientation_rgb,
        "boundary_rgba": _boundary_rgba(boundary),
        "melted_xz": melted_xz,
    }


def _save_cross_init_forward_states(
    path, problem, panels, colors, *, state_roles=None
):
    """Persist complete morphology-bearing hard-forward arrays for replotting."""
    labels = tuple(str(panel[0]) for panel in panels)
    if state_roles is None:
        if (
            len(labels) != 3
            or labels[0] != "Initial A"
            or not labels[1].startswith("Best")
            or labels[2] != "Target B"
        ):
            raise ValueError(
                "cross-init forward states must be Initial A, Best, Target B"
            )
        schema_version = 1
    else:
        state_roles = tuple(str(role) for role in state_roles)
        if len(state_roles) != len(labels):
            raise ValueError("state roles must match retained forward states")
        if sorted(state_roles) != ["best", "final", "initial", "target"]:
            raise ValueError(
                "retained states must contain Initial, Best, Final, and Target"
            )
        schema_version = 3
    eta = np.stack(
        tuple(np.asarray(panel[2]["eta"]) for panel in panels), axis=0
    )
    maximum_temperature = np.stack(
        tuple(
            np.asarray(panel[2]["maximum_temperature"]) for panel in panels
        ),
        axis=0,
    )
    processes = np.asarray(
        tuple(panel[1] for panel in panels), dtype=np.float64
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            schema_version=np.asarray(schema_version, dtype=np.int32),
            labels=np.asarray(labels),
            **(
                {"state_roles": np.asarray(state_roles)}
                if state_roles is not None
                else {}
            ),
            processes=processes,
            eta=eta,
            maximum_temperature=maximum_temperature,
            shape_zyx=np.asarray(problem["shape_zyx"], dtype=np.int32),
            spacing_mm=np.asarray(problem["config"].spacing, dtype=np.float64),
            xz_index=np.asarray(int(problem["xz_index"]), dtype=np.int32),
            liquidus_temperature=np.asarray(
                float(problem["config"].nucleation.liquidus_temperature),
                dtype=np.float64,
            ),
            colors=np.asarray(colors),
        )
    os.replace(temporary, path)


def _save_schedule_gradient_figure(path, rows, *, morphology_label="Image"):
    gradient_rows = [row for row in rows if row["gradient_norm"] != ""]
    updates = np.asarray([row["update"] for row in gradient_rows], dtype=np.int32)
    image = np.asarray(
        [row["image_gradient_norm"] for row in gradient_rows], dtype=np.float64
    )
    weighted_mask = np.asarray(
        [row["weighted_mask_gradient_norm"] for row in gradient_rows],
        dtype=np.float64,
    )
    combined = np.asarray(
        [row["gradient_norm"] for row in gradient_rows], dtype=np.float64
    )
    weighted_mask = np.where(weighted_mask > 0.0, weighted_mask, np.nan)
    if not np.all(np.isfinite(image)) or not np.all(np.isfinite(combined)):
        raise RuntimeError("image and combined gradient histories must be finite")
    figure, axis = plt.subplots(figsize=(150.0 / 25.4, 82.0 / 25.4))
    axis.plot(
        updates,
        image,
        color="#202124",
        linewidth=1.45,
        label="VGG" if morphology_label == "VGG" else "Image",
    )
    axis.plot(
        updates,
        weighted_mask,
        color="#225EA8",
        linewidth=1.45,
        label="Weighted mask",
    )
    axis.plot(updates, combined, color="#B23A48", linewidth=1.45, label="Combined")
    axis.set_yscale("log")
    axis.set_xlim(0, 100)
    axis.set_xlabel("Update")
    axis.set_ylabel("Gradient norm")
    axis.legend(loc="best", frameon=False)
    _style_axis(axis)
    figure.savefig(path, dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def run(
    output_dir,
    tesr_path,
    n_steps=POC_N_STEPS,
    *,
    n_updates=N_UPDATES,
    learning_rate=LEARNING_RATE,
    artifact_prefix=None,
    task_name="Stage V2-4F high-contrast spatial VGG induction POC",
    snapshot_updates=(),
    boundary_beta=BOUNDARY_BETA,
    expected_normalizers=None,
    expected_q0_gradient=None,
    resume_from=None,
    history_filename=None,
    checkpoint_filename=None,
    sanity_only=False,
    mask_schedule=None,
    fixed_mask_weight=None,
    prefix_history_path=None,
    stitched_history_filename=None,
    expected_mask_scale=None,
    morphology_weights=DEFAULT_MORPHOLOGY_WEIGHTS,
    morphology_label="Image",
    boundary_monitor_figure=False,
    morphology_anchor_update=None,
    prepared_problem=None,
    prepared_target_problem=None,
    expected_bank_sha256=EXPECTED_BANK_SHA256,
    monitor_mask_only=False,
    cross_init_outputs=False,
    pure_vgg_outputs=False,
    resolution="5um",
    expected_shape=None,
    expected_spacing_um=5.0,
    remat_mode="two_level",
    remat_chunk_steps=REMAT_CHUNK_STEPS,
    remat_inner_steps=32,
    remat_chunks_per_block=16,
    vgg_vertical_flip=False,
    fixed_observation_bbox=None,
    melt_guard_in_objective=True,
    experiment_metadata=None,
    retain_update_checkpoints=False,
):
    from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import build_poc_problem

    if (
        not isinstance(n_updates, int)
        or isinstance(n_updates, bool)
        or n_updates <= 0
    ):
        raise ValueError("n_updates must be a positive integer")
    if not np.isfinite(learning_rate) or learning_rate <= 0.0:
        raise ValueError("learning_rate must be positive and finite")
    if not np.isfinite(boundary_beta) or boundary_beta <= 0.0:
        raise ValueError("boundary_beta must be positive and finite")
    if not isinstance(sanity_only, bool):
        raise ValueError("sanity_only must be a boolean")
    if not isinstance(monitor_mask_only, bool):
        raise ValueError("monitor_mask_only must be a boolean")
    if not isinstance(cross_init_outputs, bool):
        raise ValueError("cross_init_outputs must be a boolean")
    if not isinstance(pure_vgg_outputs, bool):
        raise ValueError("pure_vgg_outputs must be a boolean")
    if not isinstance(retain_update_checkpoints, bool):
        raise ValueError("retain_update_checkpoints must be a boolean")
    if not isinstance(vgg_vertical_flip, bool):
        raise ValueError("vgg_vertical_flip must be a boolean")
    if not isinstance(melt_guard_in_objective, bool):
        raise ValueError("melt_guard_in_objective must be a boolean")
    if fixed_observation_bbox is not None:
        fixed_observation_bbox = tuple(fixed_observation_bbox)
        if len(fixed_observation_bbox) != 4:
            raise ValueError("fixed observation bbox must contain four indices")
    if resolution not in ("5um", "2um"):
        raise ValueError("resolution must be 5um or 2um")
    if not np.isfinite(expected_spacing_um) or expected_spacing_um <= 0.0:
        raise ValueError("expected spacing must be positive and finite")
    if remat_mode not in ("one_level", "two_level", "three_level"):
        raise ValueError(
            "remat mode must be one_level, two_level, or three_level"
        )
    if not isinstance(remat_chunk_steps, int) or remat_chunk_steps <= 0:
        raise ValueError("remat chunk steps must be a positive integer")
    if remat_inner_steps <= 0 or remat_chunks_per_block <= 0:
        raise ValueError("remat sizes must be positive")
    if artifact_prefix is not None and (
        not isinstance(artifact_prefix, str) or not artifact_prefix
    ):
        raise ValueError("artifact_prefix must be a nonempty string or None")
    morphology_weights = validate_morphology_weights(morphology_weights)
    if morphology_label not in ("Image", "VGG", "Content"):
        raise ValueError("morphology_label must be Image, VGG, or Content")
    if morphology_label in ("VGG", "Content") and morphology_weights[2] != 0.0:
        raise ValueError(
            "the VGG and Content labels require a boundary-zero objective"
        )
    if (
        morphology_label == "Content"
        and morphology_weights != CONTENT_ONLY_VGG_MORPHOLOGY_WEIGHTS
    ):
        raise ValueError("the Content label requires the content-only objective")
    mask_policy_kind = validate_mask_configuration(
        mask_schedule=mask_schedule,
        fixed_mask_weight=fixed_mask_weight,
        n_updates=n_updates,
        resume_from=resume_from,
        prefix_history_path=prefix_history_path,
        stitched_history_filename=stitched_history_filename,
    )
    schedule_enabled = mask_policy_kind == "schedule"
    mask_enabled = mask_policy_kind is not None
    if monitor_mask_only and mask_enabled:
        raise ValueError("monitor-only mask cannot be combined with a mask loss")
    if cross_init_outputs and not monitor_mask_only:
        raise ValueError("cross-init outputs require monitor-only mask")
    if cross_init_outputs and resume_from is not None:
        raise ValueError("cross-init induction must start from a fresh state")
    if pure_vgg_outputs and not monitor_mask_only:
        raise ValueError("pure-VGG outputs require monitor-only mask")
    if pure_vgg_outputs and cross_init_outputs:
        raise ValueError("pure-VGG and cross-init outputs are mutually exclusive")
    if pure_vgg_outputs and resume_from is not None:
        raise ValueError("pure-VGG induction must start from a fresh state")
    if not melt_guard_in_objective and not monitor_mask_only:
        raise ValueError("guard-free optimization requires monitor-only masks")
    mask_monitor_enabled = mask_enabled or monitor_mask_only
    if not isinstance(boundary_monitor_figure, bool):
        raise ValueError("boundary_monitor_figure must be a boolean")
    if boundary_monitor_figure and not mask_enabled:
        raise ValueError("the boundary monitor figure requires a mask-enabled run")
    if morphology_anchor_update is not None and (
        not isinstance(morphology_anchor_update, int)
        or isinstance(morphology_anchor_update, bool)
        or not 0 <= morphology_anchor_update <= n_updates
    ):
        raise ValueError("morphology anchor must be an update in the run horizon")
    snapshot_updates = normalize_snapshot_updates(
        snapshot_updates, n_updates=n_updates
    )

    output, reports, figures, checkpoints = _prepare_output(
        output_dir, resume_from=resume_from
    )
    _configure_style()
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "DejaVu Sans",
                "sans-serif",
            ],
        }
    )
    started = time.perf_counter()
    if artifact_prefix is None:
        history_path = reports / "vgg_spatial_induction_5um_50step.csv"
        summary_path = reports / "vgg_spatial_induction_5um_summary.json"
        loss_figure_path = figures / "vgg_spatial_induction_loss.png"
        morphology_figure_path = figures / "vgg_spatial_induction_morphology.png"
        snapshot_figure_path = figures / "vgg_spatial_induction_progression.png"
        gradient_figure_path = figures / "vgg_spatial_induction_gradient.png"
        boundary_monitor_figure_path = figures / "vgg_spatial_induction_boundary.png"
    else:
        history_path = reports / f"{artifact_prefix}_{n_updates}step.csv"
        summary_path = reports / f"{artifact_prefix}_summary.json"
        loss_figure_path = figures / f"{artifact_prefix}_loss.png"
        morphology_figure_path = figures / f"{artifact_prefix}_morphology.png"
        snapshot_figure_path = figures / f"{artifact_prefix}_progression.png"
        gradient_figure_path = figures / f"{artifact_prefix}_gradient.png"
        boundary_monitor_figure_path = figures / f"{artifact_prefix}_boundary.png"
    if pure_vgg_outputs:
        boundary_monitor_figure_path = figures / f"{artifact_prefix}_monitors.png"
    if history_filename is not None:
        history_path = reports / history_filename
    stitched_history_path = (
        None
        if stitched_history_filename is None
        else reports / stitched_history_filename
    )
    if checkpoint_filename is None:
        checkpoint_filename = (
            "vgg_spatial_induction_latest.npz"
            if artifact_prefix is None
            else f"{artifact_prefix}_latest.npz"
        )
    checkpoint_path = checkpoints / checkpoint_filename
    prefix_rows = None
    if prefix_history_path is not None:
        prefix_rows = _read_history(prefix_history_path)
        validate_prefix_history(prefix_rows)

    problem = (
        build_poc_problem(tesr_path)
        if prepared_problem is None
        else prepared_problem
    )
    target_problem = (
        problem if prepared_target_problem is None else prepared_target_problem
    )
    shape = tuple(int(value) for value in problem["shape_zyx"])
    target_shape = tuple(int(value) for value in target_problem["shape_zyx"])
    if target_shape != shape:
        raise RuntimeError(
            f"initial and target problem shapes differ: {shape} vs {target_shape}"
        )
    spacing_um = tuple(1000.0 * float(value) for value in problem["config"].spacing)
    target_spacing_um = tuple(
        1000.0 * float(value) for value in target_problem["config"].spacing
    )
    if expected_shape is not None and shape != tuple(int(v) for v in expected_shape):
        raise RuntimeError(f"unexpected {resolution} shape {shape}")
    if not np.allclose(spacing_um, (float(expected_spacing_um),) * 3):
        raise RuntimeError(
            f"spatial induction requires {expected_spacing_um:g} um spacing, "
            f"got {spacing_um}"
        )
    if not np.allclose(target_spacing_um, spacing_um):
        raise RuntimeError("initial and target problem spacing differs")
    if (
        expected_bank_sha256 is not None
        and problem["bank_sha256"] != expected_bank_sha256
    ):
        raise RuntimeError("candidate bank changed")
    parameters = problem["parameters"]._replace(
        mean_undercooling_K=MEAN_UNDERCOOLING_K,
        std_undercooling_K=STD_UNDERCOOLING_K,
    )
    target_parameters = target_problem["parameters"]._replace(
        mean_undercooling_K=MEAN_UNDERCOOLING_K,
        std_undercooling_K=STD_UNDERCOOLING_K,
    )
    liquidus = float(problem["config"].nucleation.liquidus_temperature)
    boundary_mask = center_xz_artificial_boundary_mask(shape)

    hard_forward = make_hard_v2_forward(
        problem, n_steps=n_steps, capacity=CAPACITY, q_occ_max=Q_OCC_MAX
    )

    def fixed_hard_forward(process):
        return hard_forward(process, parameters)

    target_hard_forward = make_hard_v2_forward(
        target_problem, n_steps=n_steps, capacity=CAPACITY, q_occ_max=Q_OCC_MAX
    )

    def fixed_target_hard_forward(process):
        return target_hard_forward(process, target_parameters)

    compile_started = time.perf_counter()
    hard_compiled = jax.jit(fixed_hard_forward).lower(
        jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)
    ).compile()
    target_hard_compiled = (
        hard_compiled
        if target_problem is problem
        else jax.jit(fixed_target_hard_forward)
        .lower(jnp.asarray(TARGET_PROCESS, dtype=jnp.float32))
        .compile()
    )
    hard_compile_seconds = time.perf_counter() - compile_started
    initial_device, initial_forward_seconds = _run_compiled(
        hard_compiled, jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)
    )
    target_device, target_forward_seconds = _run_compiled(
        target_hard_compiled, jnp.asarray(TARGET_PROCESS, dtype=jnp.float32)
    )
    initial, target = jax.device_get((initial_device, target_device))
    if not _hard_result_valid(initial) or not _hard_result_valid(target):
        raise RuntimeError("Initial or Target hard forward failed software gates")

    if fixed_observation_bbox is None:
        initial_melted, initial_solid = _morphology_observation_masks(
            problem, initial
        )
        target_melted, target_solid = _morphology_observation_masks(
            target_problem, target
        )
        fixed_roi = common_fixed_roi(
            initial_melted, initial_solid, target_melted, target_solid
        )
        bounding_box = roi_bounding_box(fixed_roi, padding=1)
        z0, z1, x0, x1 = bounding_box
        physical_range_um = {
            "x_um": (spacing_um * x0, spacing_um * x1),
            "z_um": (spacing_um * z0, spacing_um * z1),
        }
        observation_definition = "initial_target_intersection"
    else:
        fixed_roi, bounding_box, physical_range_um = fixed_rectangle_observation(
            shape, fixed_observation_bbox, spacing_um
        )
        observation_definition = "fixed_full_rectangle"
    initial_boundary = _boundary_image(
        initial["eta"],
        shape,
        fixed_roi,
        bounding_box,
        boundary_beta=boundary_beta,
    )
    target_boundary = _boundary_image(
        target["eta"],
        shape,
        fixed_roi,
        bounding_box,
        boundary_beta=boundary_beta,
    )
    print(
        json.dumps(
            {
                "event": "observation_window",
                "definition": observation_definition,
                "bbox_z0_z1_x0_x1": bounding_box,
                "physical_range_um": physical_range_um,
                "cell_count": int(np.count_nonzero(fixed_roi)),
                "native_crop_shape": target_boundary.shape,
            }
        ),
        flush=True,
    )
    configure_vgg_target(
        target_boundary,
        device="cpu",
        vertical_flip=vgg_vertical_flip,
    )
    initial_components = vgg_bridge.components_np(initial_boundary[None, ...])
    target_components = vgg_bridge.components_np(target_boundary[None, ...])
    boundary0 = _boundary_mse(initial_boundary, target_boundary)
    normalizers = np.asarray(
        (initial_components["style"], initial_components["content"], boundary0),
        dtype=np.float64,
    )
    if not np.all(np.isfinite(normalizers)) or np.any(normalizers <= 0.0):
        raise RuntimeError("S0, C0, and B0 must be positive finite values")
    print(
        json.dumps(
            {
                "event": "startup_normalizers",
                "S0": normalizers[0],
                "C0": normalizers[1],
                "B0": normalizers[2],
                "initial_process": INITIAL_PROCESS,
            }
        ),
        flush=True,
    )
    initial_image = normalized_image_components(
        initial_components["style"],
        initial_components["content"],
        boundary0,
        normalizers,
        morphology_weights,
    )
    target_image = normalized_image_components(
        target_components["style"],
        target_components["content"],
        _boundary_mse(target_boundary, target_boundary),
        normalizers,
        morphology_weights,
    )
    initial_maximum_xz = _hard_maximum_xz(initial, shape)
    target_maximum_xz = _hard_maximum_xz(target, shape)
    initial_guard = float(
        melt_guard_from_xz_maximum(initial_maximum_xz, boundary_mask)
    )
    target_guard = float(
        melt_guard_from_xz_maximum(target_maximum_xz, boundary_mask)
    )
    initial_melt = xz_melt_metrics(initial_maximum_xz, spacing_um)
    target_melt = xz_melt_metrics(target_maximum_xz, spacing_um)
    mask_scale = None
    target_mask = None
    initial_mask_hat = None
    target_mask_hat = None
    if mask_monitor_enabled:
        z0, z1, x0, x1 = (int(value) for value in bounding_box)
        initial_mask = melt_soft_mask(
            jnp.asarray(initial_maximum_xz), tau_K=MELT_MASK_TAU_K
        )[z0:z1, x0:x1]
        target_mask = melt_soft_mask(
            jnp.asarray(target_maximum_xz), tau_K=MELT_MASK_TAU_K
        )[z0:z1, x0:x1]
        mask_scale = float(jnp.mean((initial_mask - target_mask) ** 2))
        if not np.isfinite(mask_scale) or mask_scale <= 0.0:
            raise RuntimeError("Initial-to-Target mask MSE must be positive and finite")
        initial_mask_hat = float(
            normalized_mask_mse(initial_mask, target_mask, mask_scale)
        )
        target_mask_hat = float(
            normalized_mask_mse(target_mask, target_mask, mask_scale)
        )
        if not np.isclose(initial_mask_hat, 1.0, rtol=1.0e-6, atol=1.0e-7):
            raise RuntimeError("Initial mask normalization is not one")
        if not np.isclose(target_mask_hat, 0.0, rtol=0.0, atol=1.0e-8):
            raise RuntimeError("Target mask normalization is not zero")
        if expected_mask_scale is not None and not np.isclose(
            mask_scale, float(expected_mask_scale), rtol=1.0e-5, atol=1.0e-7
        ):
            raise RuntimeError("melt-mask normalizer differs from the fixed audit")

    fixed_roi_device = jax.lax.stop_gradient(
        jnp.asarray(fixed_roi, dtype=jnp.float32)
    )
    target_boundary_device = jax.lax.stop_gradient(
        jnp.asarray(target_boundary, dtype=jnp.float32)
    )
    weights_device = jax.lax.stop_gradient(
        jnp.asarray(
            (
                morphology_weights[0] / normalizers[0],
                morphology_weights[1] / normalizers[1],
            ),
            jnp.float32,
        )
    )
    boundary_scale_device = jax.lax.stop_gradient(
        jnp.asarray(normalizers[2], dtype=jnp.float32)
    )
    if mask_monitor_enabled:
        target_mask_device = jax.lax.stop_gradient(
            jnp.asarray(target_mask, dtype=jnp.float32)
        )
        mask_scale_device = jax.lax.stop_gradient(
            jnp.asarray(mask_scale, dtype=jnp.float32)
        )
    time_forward = make_hard_v2_backward_forward(
        problem,
        n_steps=n_steps,
        capacity=CAPACITY,
        backward_kind="time_only",
        q_occ_max=Q_OCC_MAX,
        remat_chunk_steps=remat_chunk_steps,
        remat_mode=remat_mode,
        remat_inner_steps=remat_inner_steps,
        remat_chunks_per_block=remat_chunks_per_block,
        pf_integrator="custom_vjp",
        fixed_pf_parameters=parameters,
    )
    thermal_monitor = make_center_xz_thermal_monitor(problem, n_steps)

    def image_objective(q):
        process = process_from_q(q)
        result = time_forward(process, parameters)
        with jax.named_scope("terminal_morphology_vgg"):
            rendered = roi_soft_boundary(
                _eta_xz(result["eta"], shape),
                fixed_roi_device,
                bounding_box,
                beta=boundary_beta,
            )
            weighted_vgg, (style_loss, content_loss) = (
                vgg_bridge.weighted_vgg_loss_with_aux(
                    rendered[None, ...], weights_device
                )
            )
            boundary_mse = jnp.mean((rendered - target_boundary_device) ** 2)
            image_loss = compose_morphology_loss(
                weighted_vgg,
                boundary_mse,
                boundary_scale_device,
                morphology_weights[2],
            )
        auxiliary = {
            "process": process,
            "style_loss": style_loss,
            "content_loss": content_loss,
            "boundary_mse": boundary_mse,
            "image_loss": image_loss,
            "fired": result["state"].fired,
            "blocked": result["blocked"],
            "maximum_opportunities": result["maximum_opportunities"],
            "finite": result["finite"],
            "overflow_count": result["overflow_count"],
            "invalid_time_count": result["invalid_time_count"],
            "ordering_error_count": result["ordering_error_count"],
        }
        return image_loss, auxiliary

    def thermal_values(q):
        process = process_from_q(q)
        maximum_xz, melt_guard = thermal_monitor(process)
        z0, z1, x0, x1 = (int(value) for value in bounding_box)
        current_mask = melt_soft_mask(maximum_xz, tau_K=MELT_MASK_TAU_K)[
            z0:z1, x0:x1
        ]
        mask_hat = normalized_mask_mse(
            current_mask, target_mask_device, mask_scale_device
        )
        return mask_hat, melt_guard, maximum_xz

    def mask_objective(q):
        mask_hat, melt_guard, maximum_xz = thermal_values(q)
        return mask_hat, {
            "melt_guard": melt_guard,
            "maximum_temperature_xz": maximum_xz,
        }

    def guard_objective(q):
        _, melt_guard, _ = thermal_values(q)
        return melt_guard

    def objective(q):
        image_loss, auxiliary = image_objective(q)
        if mask_monitor_enabled:
            mask_hat, melt_guard, maximum_xz = thermal_values(q)
        else:
            process = process_from_q(q)
            maximum_xz, melt_guard = thermal_monitor(process)
        auxiliary = {
            **auxiliary,
            "melt_guard": melt_guard,
            "maximum_temperature_xz": maximum_xz,
        }
        if monitor_mask_only:
            total_loss, detached_mask_hat = compose_monitor_only_loss(
                image_loss,
                melt_guard,
                mask_hat,
                melt_guard_in_objective=melt_guard_in_objective,
            )
            auxiliary.update(
                {
                    "mask_hat": detached_mask_hat,
                    "lambda_mask": jnp.asarray(0.0, dtype=image_loss.dtype),
                    "weighted_mask_loss": jnp.asarray(
                        0.0, dtype=image_loss.dtype
                    ),
                    "L_opt": total_loss,
                }
            )
            return total_loss, auxiliary
        return image_loss + melt_guard, auxiliary

    checkpoint_configuration = adam_checkpoint_configuration(
        n_steps=n_steps,
        learning_rate=learning_rate,
        boundary_beta=boundary_beta,
        normalizers=normalizers,
        morphology_weights=morphology_weights,
        remat_mode=remat_mode,
        remat_chunk_steps=remat_chunk_steps,
        mask_policy=(
            {
                "kind": "fixed",
                "weight": float(fixed_mask_weight),
                "tau_K": MELT_MASK_TAU_K,
                "M0": float(mask_scale),
            }
            if mask_policy_kind == "fixed"
            else None
        ),
    )
    checkpoint_configuration.update(
        {
            "fixed_observation_bbox": (
                list(bounding_box)
                if fixed_observation_bbox is not None
                else None
            ),
            "melt_guard_in_objective": melt_guard_in_objective,
            "vgg_vertical_flip": vgg_vertical_flip,
        }
    )
    optimizer = optax.adam(
        learning_rate, b1=BETA1, b2=BETA2, eps=ADAM_EPSILON
    )
    if resume_from is None:
        q_device = jnp.zeros((2,), dtype=jnp.float32)
        optimizer_state = optimizer.init(q_device)
        start_update = 0
        segment_start = 0
        history = []
        best_image = None
        best_boundary = None
        image_refreshes = []
        boundary_refreshes = []
        previous_q = None
        accumulated_seconds = 0.0
        resume_count = 0
        resume_reference = None
    else:
        restored = load_adam_checkpoint(resume_from, checkpoint_configuration)
        q_device = jnp.asarray(restored["q"], dtype=jnp.float32)
        optimizer_state = restored["optimizer_state"]
        start_update = int(restored["next_update"])
        segment_start = int(restored["segment_start"])
        history = list(restored["history"])
        best_image = restored["best_image"]
        best_boundary = restored["best_boundary"]
        image_refreshes = list(restored["refreshes"]["image"])
        boundary_refreshes = list(restored["refreshes"]["boundary"])
        previous_q = np.asarray(restored["previous_q"], dtype=np.float64)
        accumulated_seconds = float(restored["accumulated_seconds"])
        resume_count = int(restored["resume_count"]) + 1
        resume_reference = restored["resume_reference"]
        if start_update != segment_start + len(history):
            raise RuntimeError("checkpoint segment history is not continuous")
        if start_update >= n_updates:
            raise RuntimeError("checkpoint is already at or beyond requested horizon")
        if prefix_rows is not None:
            prefix_scales = np.asarray(
                [
                    float(prefix_rows[-1]["S0"]),
                    float(prefix_rows[-1]["C0"]),
                    float(prefix_rows[-1]["B0"]),
                ],
                dtype=np.float64,
            )
            if not np.allclose(
                prefix_scales, normalizers, rtol=1.0e-5, atol=1.0e-6
            ):
                raise RuntimeError("prefix beta10 normalizers changed")
            if start_update == 50:
                expected_q50 = np.asarray(
                    (
                        float(prefix_rows[-1]["qP"]),
                        float(prefix_rows[-1]["qv"]),
                    ),
                    dtype=np.float32,
                )
                if not np.array_equal(np.asarray(restored["q"]), expected_q50):
                    raise RuntimeError("checkpoint q does not match prefix update 50")
                if history:
                    raise RuntimeError(
                        "bootstrap update-50 checkpoint history must be empty"
                    )
                best_image = seed_best_from_prefix(prefix_rows[:50], key="image_loss")
                best_boundary = seed_best_from_prefix(
                    prefix_rows[:50], key="normalized_boundary"
                )
    start_q_host = np.asarray(jax.device_get(q_device), dtype=np.float32)
    compile_started = time.perf_counter()
    if mask_enabled:
        image_gradient_compiled = jax.jit(
            jax.value_and_grad(image_objective, has_aux=True)
        ).lower(q_device).compile()
        mask_gradient_compiled = jax.jit(
            jax.value_and_grad(mask_objective, has_aux=True)
        ).lower(q_device).compile()
        guard_gradient_compiled = jax.jit(jax.value_and_grad(guard_objective)).lower(
            q_device
        ).compile()
        mask_forward_compiled = jax.jit(
            lambda q: mask_objective(q)[0]
        ).lower(q_device).compile()
    elif monitor_mask_only:
        image_gradient_compiled = jax.jit(
            jax.value_and_grad(image_objective, has_aux=True)
        ).lower(q_device).compile()
        if melt_guard_in_objective:
            guard_gradient_compiled = jax.jit(
                jax.value_and_grad(guard_objective)
            ).lower(q_device).compile()
        mask_forward_compiled = jax.jit(mask_objective).lower(q_device).compile()
    else:
        gradient_compiled = jax.jit(
            jax.value_and_grad(objective, has_aux=True)
        ).lower(q_device).compile()
    gradient_compile_seconds = time.perf_counter() - compile_started

    def run_scheduled_gradients(q, update):
        image_result, image_elapsed = _run_compiled(image_gradient_compiled, q)
        mask_result, mask_elapsed = _run_compiled(mask_gradient_compiled, q)
        guard_result, guard_elapsed = _run_compiled(guard_gradient_compiled, q)
        (image_value, image_gradient) = image_result
        image_loss, image_auxiliary = image_value
        (mask_value, mask_gradient) = mask_result
        mask_hat, mask_auxiliary = mask_value
        guard_value, guard_gradient = guard_result
        if not np.isclose(
            float(mask_auxiliary["melt_guard"]),
            float(guard_value),
            rtol=1.0e-6,
            atol=1.0e-8,
        ):
            raise RuntimeError("thermal mask and guard primals disagree")
        lambda_mask = mask_weight_at_update(
            update,
            mask_schedule=mask_schedule,
            fixed_mask_weight=fixed_mask_weight,
        )
        optimizer_gradient = compose_scheduled_gradient(
            image_gradient, mask_gradient, guard_gradient, lambda_mask
        )
        L_opt = image_loss + lambda_mask * mask_hat + guard_value
        auxiliary = {
            **image_auxiliary,
            **mask_auxiliary,
            "image_loss": image_loss,
            "mask_hat": mask_hat,
            "lambda_mask": jnp.asarray(
                lambda_mask, dtype=jnp.asarray(image_loss).dtype
            ),
            "weighted_mask_loss": lambda_mask * mask_hat,
            "L_opt": L_opt,
            "image_gradient": image_gradient,
            "mask_gradient": mask_gradient,
            "guard_gradient": guard_gradient,
            "image_gradient_runtime_seconds": image_elapsed,
            "mask_gradient_runtime_seconds": mask_elapsed,
            "guard_gradient_runtime_seconds": guard_elapsed,
        }
        return (
            (L_opt, auxiliary),
            optimizer_gradient,
        ), image_elapsed + mask_elapsed + guard_elapsed

    def run_monitor_only_gradients(q):
        image_result, image_elapsed = _run_compiled(image_gradient_compiled, q)
        mask_result, mask_elapsed = _run_compiled(mask_forward_compiled, q)
        (image_value, image_gradient) = image_result
        image_loss, image_auxiliary = image_value
        mask_hat, mask_auxiliary = mask_result
        guard_value = mask_auxiliary["melt_guard"]
        guard_gradient = None
        guard_elapsed = 0.0
        if melt_guard_in_objective:
            guard_result, guard_elapsed = _run_compiled(
                guard_gradient_compiled, q
            )
            guard_value, guard_gradient = guard_result
            if not np.isclose(
                float(mask_auxiliary["melt_guard"]),
                float(guard_value),
                rtol=1.0e-6,
                atol=1.0e-8,
            ):
                raise RuntimeError("monitor mask and guard primals disagree")
        optimizer_gradient = (
            image_gradient + guard_gradient
            if melt_guard_in_objective
            else image_gradient
        )
        L_opt = (
            image_loss + guard_value
            if melt_guard_in_objective
            else image_loss
        )
        auxiliary = {
            **image_auxiliary,
            **mask_auxiliary,
            "image_loss": image_loss,
            "melt_guard": guard_value,
            "mask_hat": mask_hat,
            "lambda_mask": jnp.asarray(0.0, dtype=jnp.asarray(image_loss).dtype),
            "weighted_mask_loss": jnp.asarray(
                0.0, dtype=jnp.asarray(image_loss).dtype
            ),
            "L_opt": L_opt,
            "image_gradient_diagnostic": image_gradient,
            "image_gradient_runtime_seconds": image_elapsed,
            "mask_forward_runtime_seconds": mask_elapsed,
        }
        if melt_guard_in_objective:
            auxiliary.update(
                {
                    "guard_gradient_diagnostic": guard_gradient,
                    "guard_gradient_runtime_seconds": guard_elapsed,
                }
            )
        return (
            (L_opt, auxiliary),
            optimizer_gradient,
        ), image_elapsed + guard_elapsed + mask_elapsed

    if mask_enabled:
        pending_value, pending_elapsed = run_scheduled_gradients(
            q_device, start_update
        )
    elif monitor_mask_only:
        pending_value, pending_elapsed = run_monitor_only_gradients(q_device)
    else:
        pending_value, pending_elapsed = _run_compiled(gradient_compiled, q_device)
    (_, start_auxiliary), start_gradient = pending_value
    start_gradient_host = np.asarray(start_gradient, dtype=np.float64)
    start_image = float(start_auxiliary["image_loss"])
    start_hard_device, start_forward_seconds = _run_compiled(
        hard_compiled, process_from_q(q_device)
    )
    start_hard_result = jax.device_get(start_hard_device)
    if not _hard_result_valid(start_hard_result):
        raise RuntimeError("segment-start hard forward failed software gates")
    start_hard_record = _hard_record(
        start_q_host,
        start_hard_result,
        fixed_roi=fixed_roi,
        bounding_box=bounding_box,
        target_boundary=target_boundary,
        normalizers=normalizers,
        shape=shape,
        spacing_um=spacing_um,
        boundary_mask=boundary_mask,
        boundary_beta=boundary_beta,
        morphology_weights=morphology_weights,
        melt_guard_in_objective=melt_guard_in_objective,
    )
    normalizers_match_expected = True
    if expected_normalizers is not None:
        expected = np.asarray(expected_normalizers, dtype=np.float64)
        normalizers_match_expected = bool(
            expected.shape == (3,)
            and np.all(np.isfinite(expected))
            and np.allclose(normalizers, expected, rtol=1.0e-5, atol=1.0e-6)
        )
    start_gradient_matches_expected = True
    if expected_q0_gradient is not None and start_update == 0:
        expected = np.asarray(expected_q0_gradient, dtype=np.float64)
        start_gradient_matches_expected = bool(
            expected.shape == (2,)
            and np.all(np.isfinite(expected))
            and np.allclose(
                start_gradient_host, expected, rtol=1.0e-5, atol=1.0e-6
            )
        )
    if start_update == 0:
        reference_image = initial_image["image_loss"]
        reference_fired = _hard_counts(initial)["fired_count"]
        reference_blocked = _hard_counts(initial)["blocked_count"]
    else:
        reference = start_hard_record if resume_reference is None else resume_reference
        reference_image = float(reference["image_loss"])
        reference_fired = int(reference["fired_count"])
        reference_blocked = int(reference["blocked_count"])
    gate_checks = {
        **endpoint_image_gate(
            initial_image["image_loss"],
            target_image["image_loss"],
            normalizers,
            initial_guard,
            expected_initial=sum(morphology_weights),
            melt_guard_in_objective=melt_guard_in_objective,
        ),
        "start_primal_parity": bool(
            np.isclose(start_image, reference_image, rtol=1.0e-5, atol=1.0e-6)
            and np.count_nonzero(start_auxiliary["fired"]) == reference_fired
            and np.count_nonzero(start_auxiliary["blocked"]) == reference_blocked
        ),
        "start_gradient": bool(
            start_gradient_host.shape == (2,)
            and np.all(np.isfinite(start_gradient_host))
            and (
                start_update > 0
                or np.linalg.norm(start_gradient_host) > 0.0
            )
            and _backward_result_valid(start_auxiliary)
        ),
        "pf_custom_vjp": True,
        "expected_normalizers": normalizers_match_expected,
        "expected_q0_gradient": start_gradient_matches_expected,
        "initial_boundary_one": bool(
            np.isclose(
                initial_image["normalized_boundary"],
                1.0,
                rtol=1.0e-6,
                atol=1.0e-7,
            )
        ),
        "target_boundary_zero": bool(
            abs(float(target_image["normalized_boundary"])) <= 1.0e-8
        ),
    }
    if mask_enabled:
        expected_composed = np.asarray(
            compose_scheduled_gradient(
                start_auxiliary["image_gradient"],
                start_auxiliary["mask_gradient"],
                start_auxiliary["guard_gradient"],
                start_auxiliary["lambda_mask"],
            ),
            dtype=np.float64,
        )
        gate_checks.update(
            {
                "mask_initial_one": bool(
                    np.isclose(initial_mask_hat, 1.0, rtol=1.0e-6, atol=1.0e-7)
                ),
                "mask_target_zero": bool(abs(target_mask_hat) <= 1.0e-8),
                "mask_scale_expected": bool(
                    expected_mask_scale is None
                    or np.isclose(
                        mask_scale,
                        float(expected_mask_scale),
                        rtol=1.0e-5,
                        atol=1.0e-7,
                    )
                ),
                "mask_gradient_closure": bool(
                    np.allclose(
                        start_gradient_host,
                        expected_composed,
                        rtol=1.0e-6,
                        atol=1.0e-9,
                    )
                ),
                "mask_objective_closure": bool(
                    np.isclose(
                        float(start_auxiliary["L_opt"]),
                        float(start_auxiliary["image_loss"])
                        + float(start_auxiliary["lambda_mask"])
                        * float(start_auxiliary["mask_hat"])
                        + float(start_auxiliary["melt_guard"]),
                        rtol=1.0e-6,
                        atol=1.0e-8,
                    )
                ),
                "boundary_objective_coefficient": bool(
                    morphology_weights[2]
                    == (0.0 if morphology_label == "VGG" else 1.0)
                ),
            }
        )
        if start_update == 50 and prefix_rows is not None:
            gate_checks.update(
                {
                    "lambda50_zero": bool(
                        float(start_auxiliary["lambda_mask"]) == 0.0
                    ),
                    "u50_image_loss": bool(
                        np.isclose(
                            start_image,
                            float(prefix_rows[-1]["image_loss"]),
                            rtol=1.0e-5,
                            atol=1.0e-6,
                        )
                    ),
                    "u50_optimizer_equals_image_gradient": bool(
                        np.allclose(
                            start_gradient_host,
                            np.asarray(
                                start_auxiliary["image_gradient"], dtype=np.float64
                            ),
                            rtol=1.0e-6,
                            atol=1.0e-9,
                        )
                    ),
                }
            )
    if monitor_mask_only:
        gate_checks.update(
            {
                "mask_initial_one": bool(
                    np.isclose(initial_mask_hat, 1.0, rtol=1.0e-6, atol=1.0e-7)
                ),
                "mask_target_zero": bool(abs(target_mask_hat) <= 1.0e-8),
                "monitor_only_objective_closure": bool(
                    np.isclose(
                        float(start_auxiliary["L_opt"]),
                        float(start_auxiliary["image_loss"])
                        + (
                            float(start_auxiliary["melt_guard"])
                            if melt_guard_in_objective
                            else 0.0
                        ),
                        rtol=1.0e-6,
                        atol=1.0e-8,
                    )
                ),
                "monitor_only_weight_zero": bool(
                    float(start_auxiliary["lambda_mask"]) == 0.0
                    and float(start_auxiliary["weighted_mask_loss"]) == 0.0
                ),
                "fresh_adam_count_zero": bool(
                    resume_from is None
                    and int(np.asarray(optimizer_state[0].count)) == 0
                ),
                "fresh_q_zero": bool(
                    resume_from is None
                    and np.array_equal(start_q_host, np.zeros(2, dtype=np.float32))
                ),
                "image_gradient_finite_nonzero": bool(
                    np.all(
                        np.isfinite(
                            np.asarray(
                                start_auxiliary["image_gradient_diagnostic"]
                            )
                        )
                    )
                    and np.linalg.norm(
                        np.asarray(start_auxiliary["image_gradient_diagnostic"])
                    )
                    > 0.0
                ),
            }
        )
        if melt_guard_in_objective:
            gate_checks["guard_gradient_finite"] = bool(
                np.all(
                    np.isfinite(
                        np.asarray(
                            start_auxiliary["guard_gradient_diagnostic"]
                        )
                    )
                )
            )
        else:
            gate_checks.update(
                {
                    "optimizer_gradient_is_pure_vgg": bool(
                        np.array_equal(
                            start_gradient_host,
                            np.asarray(
                                start_auxiliary["image_gradient_diagnostic"],
                                dtype=np.float64,
                            ),
                        )
                    ),
                    "melt_guard_monitor_finite": bool(
                        np.isfinite(float(start_auxiliary["melt_guard"]))
                    ),
                }
            )
    if start_update == 0 and mask_monitor_enabled:
        gate_checks.update(
            {
                    "lambda0_expected": bool(
                        np.isclose(
                            float(start_auxiliary["lambda_mask"]),
                            mask_weight_at_update(
                                0,
                                mask_schedule=mask_schedule,
                                fixed_mask_weight=fixed_mask_weight,
                            ),
                            rtol=0.0,
                            atol=np.finfo(np.float32).eps,
                        )
                    ),
                    "fresh_adam_count_zero": bool(
                        resume_from is None
                        and int(np.asarray(optimizer_state[0].count)) == 0
                    ),
                    "fresh_q_zero": bool(
                        resume_from is None
                        and np.array_equal(
                            start_q_host, np.zeros(2, dtype=np.float32)
                        )
                    ),
                    "vgg_only_boundary_monitor": bool(
                        morphology_label != "VGG"
                        or morphology_weights[2] == 0.0
                    ),
                    "direct_boundary_gradient_zero": bool(
                        morphology_label != "VGG"
                        or float(
                            jax.grad(
                                lambda boundary: compose_morphology_loss(
                                    jnp.asarray(2.0, dtype=jnp.float32),
                                    boundary,
                                    jnp.asarray(1.0, dtype=jnp.float32),
                                    morphology_weights[2],
                                )
                            )(jnp.asarray(1.0, dtype=jnp.float32))
                        )
                        == 0.0
                    ),
            }
        )
    if start_update == 0:
        gate_checks["q0_primal_parity"] = gate_checks["start_primal_parity"]
        gate_checks["q0_gradient"] = gate_checks["start_gradient"]
    gate_report = {
        "passed": bool(all(gate_checks.values())),
        "checks": gate_checks,
        "normalizers": {"S0": normalizers[0], "C0": normalizers[1], "B0": normalizers[2]},
        "initial_image_loss": initial_image["image_loss"],
        "target_image_loss": target_image["image_loss"],
        "initial_melt_guard": initial_guard,
        "target_melt_guard_diagnostic_only": target_guard,
        "target_through_thickness_diagnostic_only": target_melt["touches_bottom"],
        "start_update": start_update,
        "start_gradient": start_gradient_host,
        "start_gradient_physical": (
            start_gradient_host
            / np.asarray(process_from_q(start_q_host), dtype=np.float64)
        ),
        "start_gradient_norm": float(np.linalg.norm(start_gradient_host)),
        "start_gradient_runtime_seconds": pending_elapsed,
        "roi_cell_count": int(np.count_nonzero(fixed_roi)),
        "roi_fraction_of_xz": float(np.mean(fixed_roi)),
        "roi_bounding_box_z0_z1_x0_x1": bounding_box,
        "roi_definition": observation_definition,
        "roi_physical_range_um": physical_range_um,
        "native_boundary_crop_shape": target_boundary.shape,
        "melt_guard_in_objective": melt_guard_in_objective,
        "vgg": vgg_bridge.metadata(),
    }
    if mask_enabled:
        gate_report["mask"] = {
            "tau_K": MELT_MASK_TAU_K,
            "M0": mask_scale,
            "initial_mask_hat": initial_mask_hat,
            "target_mask_hat": target_mask_hat,
            "start_mask_hat": float(start_auxiliary["mask_hat"]),
            "start_lambda_mask": float(start_auxiliary["lambda_mask"]),
            "start_image_gradient_norm": float(
                np.linalg.norm(np.asarray(start_auxiliary["image_gradient"]))
            ),
            "start_mask_gradient_norm": float(
                np.linalg.norm(np.asarray(start_auxiliary["mask_gradient"]))
            ),
            "start_weighted_mask_gradient_norm": float(
                float(start_auxiliary["lambda_mask"])
                * np.linalg.norm(np.asarray(start_auxiliary["mask_gradient"]))
            ),
        }
    elif monitor_mask_only:
        gate_report["mask_monitor"] = {
            "tau_K": MELT_MASK_TAU_K,
            "M0": mask_scale,
            "initial_mask_hat": initial_mask_hat,
            "target_mask_hat": target_mask_hat,
            "start_mask_hat": float(start_auxiliary["mask_hat"]),
            "enters_objective": False,
            "start_image_gradient": np.asarray(
                start_auxiliary["image_gradient_diagnostic"]
            ),
            "start_image_gradient_runtime_seconds": float(
                start_auxiliary["image_gradient_runtime_seconds"]
            ),
            "start_mask_forward_runtime_seconds": float(
                start_auxiliary["mask_forward_runtime_seconds"]
            ),
        }
        if melt_guard_in_objective:
            gate_report["mask_monitor"].update(
                {
                    "start_guard_gradient": np.asarray(
                        start_auxiliary["guard_gradient_diagnostic"]
                    ),
                    "start_guard_gradient_runtime_seconds": float(
                        start_auxiliary["guard_gradient_runtime_seconds"]
                    ),
                }
            )
    if start_update == 0:
        gate_report.update(
            {
                "q0_gradient": start_gradient_host,
                "q0_gradient_norm": float(np.linalg.norm(start_gradient_host)),
                "q0_gradient_runtime_seconds": pending_elapsed,
            }
        )
    print(json.dumps({"event": "pipeline_gate", **_jsonable(gate_report)}), flush=True)
    if not gate_report["passed"]:
        _write_json(summary_path, {"complete": False, "pipeline_gate": gate_report})
        raise RuntimeError("spatial VGG pipeline gate failed")
    if sanity_only:
        summary = {
            "task": task_name,
            "complete": True,
            "sanity_only": True,
            "pipeline_gate": gate_report,
            "start_update": start_update,
            "q": start_q_host,
            "normalizers": {
                "S0": normalizers[0],
                "C0": normalizers[1],
                "B0": normalizers[2],
            },
            "adam_count": int(np.asarray(optimizer_state[0].count)),
            "fresh_adam_state": bool(
                resume_from is None
                and start_update == 0
                and int(np.asarray(optimizer_state[0].count)) == 0
            ),
            "checkpoint_loaded_without_mutation": resume_from is not None,
            "morphology": {
                "label": morphology_label,
                "formula": morphology_formula(morphology_weights),
                "weights": morphology_weights,
                "boundary_monitor_only": morphology_weights[2] == 0.0,
            },
            "experiment": experiment_metadata,
            "outputs": {"summary": summary_path},
        }
        if mask_enabled:
            summary["mask"] = gate_report["mask"]
        elif monitor_mask_only:
            summary["mask_monitor"] = gate_report["mask_monitor"]
        _write_json(summary_path, summary)
        print(json.dumps({"event": "sanity_complete", **_jsonable(summary)}), flush=True)
        return summary

    best_opt = None
    best_mask = None
    if mask_enabled:
        for row in history:
            restored_record = {
                "q": np.asarray((row["qP"], row["qv"]), dtype=np.float64),
                "process": np.asarray(
                    (row["power_W"], row["velocity_mm_per_s"]),
                    dtype=np.float64,
                ),
                "software_valid": True,
                "melt_guard": float(row["melt_guard"]),
                "L_opt": float(row["L_opt"]),
                "image_loss": float(row["image_loss"]),
                "mask_hat": float(row["mask_hat"]),
                "lambda_mask": float(row["lambda_mask"]),
                "normalized_boundary": float(row["normalized_boundary"]),
            }
            best_opt, _ = update_scalar_best(
                best_opt, restored_record, int(row["update"]), key="L_opt"
            )
            best_mask, _ = update_scalar_best(
                best_mask, restored_record, int(row["update"]), key="mask_hat"
            )
    segment_wall_started = time.perf_counter()
    for update in range(start_update, n_updates):
        if update == start_update:
            value, elapsed = pending_value, pending_elapsed
        elif mask_enabled:
            value, elapsed = run_scheduled_gradients(q_device, update)
        elif monitor_mask_only:
            value, elapsed = run_monitor_only_gradients(q_device)
        else:
            value, elapsed = _run_compiled(gradient_compiled, q_device)
        record = _record_from_gradient(
            np.asarray(jax.device_get(q_device), dtype=np.float64),
            value,
            elapsed,
            normalizers,
            spacing_um,
            morphology_weights,
        )
        best_image, image_refreshed = update_best(
            best_image,
            record,
            update,
            key="image_loss",
            require_guard_zero=melt_guard_in_objective,
        )
        best_boundary, boundary_refreshed = update_best(
            best_boundary,
            record,
            update,
            key="normalized_boundary",
            require_guard_zero=melt_guard_in_objective,
        )
        if mask_enabled:
            best_opt, _ = update_scalar_best(
                best_opt, record, update, key="L_opt"
            )
            best_mask, _ = update_scalar_best(
                best_mask, record, update, key="mask_hat"
            )
        if best_image is None or best_boundary is None:
            raise RuntimeError("segment start did not establish valid best records")
        if image_refreshed:
            image_refreshes.append(
                {"update": update, "image_loss": record["image_loss"]}
            )
        if boundary_refreshed:
            boundary_refreshes.append(
                {"update": update, "normalized_boundary": record["normalized_boundary"]}
            )
        current_q = np.asarray(record["q"], dtype=np.float64)
        delta_q = (
            np.zeros(2, dtype=np.float64)
            if previous_q is None
            else current_q - previous_q
        )
        row_builder = (
            scheduled_history_row
            if mask_enabled
            else content_only_history_row
            if monitor_mask_only and morphology_label == "Content"
            else cross_init_history_row
            if monitor_mask_only
            else history_row
        )
        row_options = (
            {"morphology_weights": morphology_weights}
            if mask_enabled
            else {}
        )
        history.append(
            row_builder(
                update,
                record,
                best_image,
                best_boundary,
                delta_q=delta_q,
                segment_start=segment_start,
                boundary_beta=boundary_beta,
                normalizers=normalizers,
                **row_options,
            )
        )
        previous_q = current_q
        _write_history(
            history_path,
            history,
            fieldnames=(
                SCHEDULE_CSV_FIELDS
                if mask_enabled
                else CONTENT_ONLY_CSV_FIELDS
                if monitor_mask_only and morphology_label == "Content"
                else CROSS_INIT_CSV_FIELDS
                if monitor_mask_only
                else CSV_FIELDS
            ),
        )
        _write_json(
            summary_path,
            _partial_summary(
                history,
                best_image,
                best_boundary,
                {"image": image_refreshes, "boundary": boundary_refreshes},
                task_name=task_name,
            ),
        )
        print(json.dumps({"event": "state", **_jsonable(history[-1])}), flush=True)
        if not record["software_valid"]:
            raise RuntimeError("spatial VGG induction encountered an invalid state")
        updates, optimizer_state = optimizer.update(
            jnp.asarray(record["gradient"], dtype=q_device.dtype),
            optimizer_state,
            q_device,
        )
        q_device = optax.apply_updates(q_device, updates)
        save_adam_checkpoint(
            checkpoint_path,
            q=jax.device_get(q_device),
            previous_q=current_q,
            optimizer_state=optimizer_state,
            next_update=update + 1,
            segment_start=segment_start,
            history=history,
            best_image=best_image,
            best_boundary=best_boundary,
            refreshes={"image": image_refreshes, "boundary": boundary_refreshes},
            configuration=checkpoint_configuration,
            accumulated_seconds=(
                accumulated_seconds + time.perf_counter() - segment_wall_started
            ),
            resume_count=resume_count,
            resume_reference=None,
        )
        if retain_update_checkpoints:
            retained_checkpoint = retain_update_checkpoint(
                checkpoint_path, update + 1
            )
            print(
                json.dumps(
                    {
                        "event": "checkpoint_retained",
                        "update": update + 1,
                        "path": str(retained_checkpoint),
                    }
                ),
                flush=True,
            )

    final_device, final_forward_seconds = _run_compiled(
        hard_compiled, process_from_q(q_device)
    )
    final_result = jax.device_get(final_device)
    if not _hard_result_valid(final_result):
        raise RuntimeError("final hard forward failed software gates")
    final_record = _hard_record(
        jax.device_get(q_device),
        final_result,
        fixed_roi=fixed_roi,
        bounding_box=bounding_box,
        target_boundary=target_boundary,
        normalizers=normalizers,
        shape=shape,
        spacing_um=spacing_um,
        boundary_mask=boundary_mask,
        boundary_beta=boundary_beta,
        morphology_weights=morphology_weights,
        melt_guard_in_objective=melt_guard_in_objective,
    )
    if mask_monitor_enabled:
        final_mask_device, _ = _run_compiled(mask_forward_compiled, q_device)
        final_mask_hat = float(
            final_mask_device[0] if monitor_mask_only else final_mask_device
        )
        final_lambda = (
            mask_weight_at_update(
                n_updates,
                mask_schedule=mask_schedule,
                fixed_mask_weight=fixed_mask_weight,
            )
            if mask_enabled
            else 0.0
        )
        final_record.update(
            {
                "lambda_mask": final_lambda,
                "mask_hat": final_mask_hat,
                "weighted_mask_loss": final_lambda * final_mask_hat,
                "L_opt": float(
                    final_record["image_loss"]
                    + final_lambda * final_mask_hat
                    + (
                        final_record["melt_guard"]
                        if melt_guard_in_objective
                        else 0.0
                    )
                ),
                "total_loss": float(
                    final_record["image_loss"]
                    + final_lambda * final_mask_hat
                    + (
                        final_record["melt_guard"]
                        if melt_guard_in_objective
                        else 0.0
                    )
                ),
                "image_gradient": None,
                "mask_gradient": None,
                "guard_gradient": None,
            }
        )
    best_image, image_refreshed = update_best(
        best_image,
        final_record,
        n_updates,
        key="image_loss",
        require_guard_zero=melt_guard_in_objective,
    )
    best_boundary, boundary_refreshed = update_best(
        best_boundary,
        final_record,
        n_updates,
        key="normalized_boundary",
        require_guard_zero=melt_guard_in_objective,
    )
    if mask_enabled:
        best_opt, _ = update_scalar_best(best_opt, final_record, n_updates, key="L_opt")
        best_mask, _ = update_scalar_best(
            best_mask, final_record, n_updates, key="mask_hat"
        )
    if image_refreshed:
        image_refreshes.append(
            {"update": n_updates, "image_loss": final_record["image_loss"]}
        )
    if boundary_refreshed:
        boundary_refreshes.append(
            {
                "update": n_updates,
                "normalized_boundary": final_record["normalized_boundary"],
            }
        )
    final_q = np.asarray(final_record["q"], dtype=np.float64)
    row_builder = (
        scheduled_history_row
        if mask_enabled
        else content_only_history_row
        if monitor_mask_only and morphology_label == "Content"
        else cross_init_history_row
        if monitor_mask_only
        else history_row
    )
    row_options = (
        {"morphology_weights": morphology_weights} if mask_enabled else {}
    )
    history.append(
        row_builder(
            n_updates,
            final_record,
            best_image,
            best_boundary,
            delta_q=final_q - previous_q,
            segment_start=segment_start,
            boundary_beta=boundary_beta,
            normalizers=normalizers,
            **row_options,
        )
    )
    validate_complete_history(
        history, n_updates=n_updates, segment_start=segment_start
    )
    _write_history(
        history_path,
        history,
        fieldnames=(
            SCHEDULE_CSV_FIELDS
            if mask_enabled
            else CONTENT_ONLY_CSV_FIELDS
            if monitor_mask_only and morphology_label == "Content"
            else CROSS_INIT_CSV_FIELDS
            if monitor_mask_only
            else CSV_FIELDS
        ),
    )

    best_q = jnp.asarray(best_image["q"], dtype=jnp.float32)
    if best_image["update"] == 0:
        best_result = initial
        best_forward_seconds = 0.0
    elif best_image["update"] == segment_start:
        best_result = start_hard_result
        best_forward_seconds = 0.0
    elif best_image["update"] == n_updates:
        best_result = final_result
        best_forward_seconds = 0.0
    else:
        best_device, best_forward_seconds = _run_compiled(
            hard_compiled, process_from_q(best_q)
        )
        best_result = jax.device_get(best_device)
        if not _hard_result_valid(best_result):
            raise RuntimeError("best hard forward failed software gates")
    best_record = _hard_record(
        best_q,
        best_result,
        fixed_roi=fixed_roi,
        bounding_box=bounding_box,
        target_boundary=target_boundary,
        normalizers=normalizers,
        shape=shape,
        spacing_um=spacing_um,
        boundary_mask=boundary_mask,
        boundary_beta=boundary_beta,
        morphology_weights=morphology_weights,
        melt_guard_in_objective=melt_guard_in_objective,
    )
    if not np.isclose(
        best_record["image_loss"], best_image["image_loss"], rtol=1.0e-5, atol=1.0e-6
    ):
        raise RuntimeError("best hard morphology does not reproduce best image loss")

    stitched_history = None
    analysis_history = history
    prefix_mask_forward_seconds = 0.0
    if schedule_enabled and prefix_rows is not None:
        prefix_mask_hats = []
        for prefix_row in prefix_rows[:50]:
            prefix_q = jnp.asarray(
                (float(prefix_row["qP"]), float(prefix_row["qv"])),
                dtype=jnp.float32,
            )
            prefix_mask_device, elapsed = _run_compiled(
                mask_forward_compiled, prefix_q
            )
            prefix_mask_hats.append(float(prefix_mask_device))
            prefix_mask_forward_seconds += elapsed
        stitched_history = stitch_schedule_history(
            prefix_rows, prefix_mask_hats, history
        )
        _write_history(
            stitched_history_path,
            stitched_history,
            fieldnames=SCHEDULE_CSV_FIELDS,
        )
        analysis_history = stitched_history
    if pure_vgg_outputs:
        if fixed_observation_bbox is not None:
            _save_fixed_rectangle_trajectory_figure(
                loss_figure_path, analysis_history
            )
        elif morphology_label == "Content":
            _save_content_only_loss_figure(loss_figure_path, analysis_history)
        else:
            _save_pure_vgg_loss_figure(loss_figure_path, analysis_history)
            _save_pure_vgg_monitor_figure(
                boundary_monitor_figure_path, analysis_history
            )
    elif cross_init_outputs:
        _save_cross_init_loss_figure(loss_figure_path, analysis_history)
        _save_cross_init_monitor_figure(
            boundary_monitor_figure_path, analysis_history
        )
    elif mask_enabled:
        best_opt = None
        best_mask = None
        for row in analysis_history:
            diagnostic_record = {
                "q": np.asarray((row["qP"], row["qv"]), dtype=np.float64),
                "process": np.asarray(
                    (row["power_W"], row["velocity_mm_per_s"]),
                    dtype=np.float64,
                ),
                "software_valid": True,
                "melt_guard": float(row["melt_guard"]),
                "L_opt": float(row["L_opt"]),
                "image_loss": float(row["image_loss"]),
                "mask_hat": float(row["mask_hat"]),
                "lambda_mask": float(row["lambda_mask"]),
                "normalized_boundary": float(row["normalized_boundary"]),
            }
            best_opt, _ = update_scalar_best(
                best_opt,
                diagnostic_record,
                int(row["update"]),
                key="L_opt",
            )
            best_mask, _ = update_scalar_best(
                best_mask,
                diagnostic_record,
                int(row["update"]),
                key="mask_hat",
            )
        _save_schedule_loss_figure(
            loss_figure_path,
            analysis_history,
            morphology_label=morphology_label,
            show_mask_weight=mask_policy_kind != "fixed",
        )
        if boundary_monitor_figure:
            _save_boundary_monitor_figure(
                boundary_monitor_figure_path, analysis_history
            )
        else:
            _save_schedule_gradient_figure(
                gradient_figure_path,
                analysis_history,
                morphology_label=morphology_label,
            )
    else:
        _save_loss_figure(
            loss_figure_path,
            history,
            n_updates=n_updates,
            segment_start=segment_start,
        )
    colors = build_orientation_bank(
        int(problem["config"].num_orientations), seed=1
    ).ipf_z_colors
    if cross_init_outputs:
        anchor_update = None
        anchor_result = None
        anchor_forward_seconds = 0.0
        morphology_panels = (
            ("Initial A", INITIAL_PROCESS, initial),
            (
                f"Best u{int(best_image['update'])}",
                tuple(best_image["process"]),
                best_result,
            ),
            ("Target B", TARGET_PROCESS, target),
        )
    elif mask_enabled:
        anchor_update = (
            segment_start
            if segment_start > 0
            else 50
            if morphology_anchor_update is None
            else morphology_anchor_update
        )
        if anchor_update == segment_start:
            anchor_result = start_hard_result
            anchor_forward_seconds = 0.0
            anchor_process = tuple(
                np.asarray(process_from_q(start_q_host), dtype=np.float64)
            )
        else:
            anchor_row = next(
                row
                for row in analysis_history
                if int(row["update"]) == anchor_update
            )
            anchor_q = jnp.asarray(
                (float(anchor_row["qP"]), float(anchor_row["qv"])),
                dtype=jnp.float32,
            )
            anchor_device, anchor_forward_seconds = _run_compiled(
                hard_compiled, process_from_q(anchor_q)
            )
            anchor_result = jax.device_get(anchor_device)
            if not _hard_result_valid(anchor_result):
                raise RuntimeError("schedule anchor hard forward failed software gates")
            anchor_process = (
                float(anchor_row["power_W"]),
                float(anchor_row["velocity_mm_per_s"]),
            )
        morphology_panels = (
            ("Initial", INITIAL_PROCESS, initial),
            (
                f"Update {anchor_update}",
                anchor_process,
                anchor_result,
            ),
            ("Best", tuple(best_image["process"]), best_result),
            (f"Update {n_updates}", tuple(final_record["process"]), final_result),
            ("Target", TARGET_PROCESS, target),
        )
    else:
        anchor_update = None
        anchor_result = None
        anchor_forward_seconds = 0.0
    if not mask_enabled and not cross_init_outputs and segment_start == 0:
        if pure_vgg_outputs and (
            morphology_label == "Content" or fixed_observation_bbox is not None
        ):
            morphology_panels = (
                ("Initial u0", INITIAL_PROCESS, initial),
                (
                    f"Scientific Best u{int(best_image['update'])}",
                    tuple(best_image["process"]),
                    best_result,
                ),
                (
                    f"Final u{n_updates}",
                    tuple(final_record["process"]),
                    final_result,
                ),
                ("Target", TARGET_PROCESS, target),
            )
        else:
            morphology_panels = (
                ("Initial", INITIAL_PROCESS, initial),
                ("Best", tuple(best_image["process"]), best_result),
                ("Target", TARGET_PROCESS, target),
            )
    elif not mask_enabled and not cross_init_outputs:
        morphology_panels = (
            (
                f"Update {segment_start}",
                tuple(np.asarray(process_from_q(start_q_host), dtype=np.float64)),
                start_hard_result,
            ),
            ("Best", tuple(best_image["process"]), best_result),
            (f"Update {n_updates}", tuple(final_record["process"]), final_result),
            ("Target", TARGET_PROCESS, target),
        )
    forward_states_path = None
    if pure_vgg_outputs and (
        morphology_label == "Content" or fixed_observation_bbox is not None
    ):
        forward_states_path = (
            output / "numpy" / f"{artifact_prefix}_forward_states.npz"
        )
        _save_cross_init_forward_states(
            forward_states_path,
            problem,
            morphology_panels,
            colors,
            state_roles=("initial", "best", "final", "target"),
        )
        from src.pf.tasks.stochastic_gradient.render_cross_init_morphology_forward_states import (
            render as render_retained_morphology,
        )

        render_retained_morphology(
            forward_states_path,
            morphology_figure_path,
            panels=("initial", "best", "final", "target"),
        )
    elif cross_init_outputs:
        _save_cross_init_morphology_figure(
            morphology_figure_path,
            problem,
            morphology_panels,
            colors,
        )
        forward_states_path = (
            output
            / "numpy"
            / f"{artifact_prefix or 'cross_init_pure_vgg'}_forward_states.npz"
        )
        _save_cross_init_forward_states(
            forward_states_path,
            problem,
            morphology_panels,
            colors,
        )
    else:
        _save_morphology_figure(
            morphology_figure_path,
            problem,
            morphology_panels,
            colors,
            dpi=600 if pure_vgg_outputs else 400,
        )
    cached_results = {
        segment_start: start_hard_result,
        n_updates: final_result,
        int(best_image["update"]): best_result,
    }
    if mask_enabled:
        cached_results[anchor_update] = anchor_result
    if segment_start == 0:
        cached_results[0] = initial
    snapshot_forward_seconds = {}
    snapshot_states = {}
    snapshot_panels = []
    missing_updates = set(
        missing_snapshot_updates(snapshot_updates, cached_results)
    )
    history_by_update = {int(row["update"]): row for row in history}
    for update in snapshot_updates:
        if update not in history_by_update:
            continue
        row = history_by_update[update]
        if update in missing_updates:
            snapshot_device, elapsed = _run_compiled(
                hard_compiled,
                process_from_q(
                    jnp.asarray((row["qP"], row["qv"]), dtype=jnp.float32)
                ),
            )
            snapshot_result = jax.device_get(snapshot_device)
            if not _hard_result_valid(snapshot_result):
                raise RuntimeError(f"snapshot update {update} failed software gates")
            cached_results[update] = snapshot_result
            snapshot_forward_seconds[str(update)] = elapsed
        else:
            snapshot_forward_seconds[str(update)] = 0.0
        snapshot_states[str(update)] = {
            key: row[key]
            for key in (
                "update",
                "qP",
                "qv",
                "delta_qP",
                "delta_qv",
                "qP_plus_qv",
                "power_W",
                "velocity_mm_per_s",
                "image_loss",
                "normalized_boundary",
                "melt_guard",
                "fired_count",
                "blocked_count",
            )
        }
        label = "Initial" if update == 0 else f"Update {update}"
        snapshot_panels.append(
            (
                label,
                (float(row["power_W"]), float(row["velocity_mm_per_s"])),
                cached_results[update],
            )
        )
    if snapshot_panels:
        snapshot_panels.append(("Target", TARGET_PROCESS, target))
        _save_morphology_figure(
            snapshot_figure_path,
            problem,
            tuple(snapshot_panels),
            colors,
            dpi=400,
        )
    scientific_best_stage = None
    if mask_enabled:
        best_history_row = next(
            row
            for row in analysis_history
            if int(row["update"]) == int(best_image["update"])
        )
        best_update = int(best_image["update"])
        if mask_policy_kind == "fixed":
            scientific_best_stage = f"fixed_{float(fixed_mask_weight):g}"
        else:
            schedule_start, schedule_full, schedule_maximum = mask_schedule
            scientific_best_stage = (
                "morphology_only"
                if best_update <= schedule_start
                else "linear_ramp"
                if best_update < schedule_full
                else f"fixed_{float(schedule_maximum):g}"
            )
        best_image = {
            **best_image,
            "lambda_mask": float(best_history_row["lambda_mask"]),
            "mask_hat": float(best_history_row["mask_hat"]),
            "L_opt": float(best_history_row["L_opt"]),
            "mask_stage": scientific_best_stage,
            "schedule_stage": scientific_best_stage,
        }
    initial_loss = float(analysis_history[0]["image_loss"])
    best_loss = float(best_image["image_loss"])
    summary = {
        "task": task_name,
        "complete": True,
        "software_valid": True,
        "scientific_status": "pending-morphology-review",
        "configuration": {
            "initial_process": INITIAL_PROCESS,
            "target_process": TARGET_PROCESS,
            "target_role": "real hard morphology reference; through-thickness is diagnostic",
            "n_steps": int(n_steps),
            "updates": n_updates,
            "segment_start": segment_start,
            "capacity": CAPACITY,
            "mean_undercooling_K": MEAN_UNDERCOOLING_K,
            "std_undercooling_K": STD_UNDERCOOLING_K,
            "q_occ_max": Q_OCC_MAX,
            "boundary_beta": boundary_beta,
            "image_loss": morphology_formula(morphology_weights),
            "morphology_label": morphology_label,
            "morphology_weights": morphology_weights,
            "boundary_monitor_only": morphology_weights[2] == 0.0,
            "melt_guard_in_objective": melt_guard_in_objective,
            "resolution": resolution,
            "shape_zyx": shape,
            "spacing_um": spacing_um,
            "pf_integrator": "custom_vjp",
            "backward_kind": "time_only",
            "rematerialization": {
                "mode": remat_mode,
                "chunk_steps": int(remat_chunk_steps),
                "inner_steps": int(remat_inner_steps),
                "chunks_per_block": int(remat_chunks_per_block),
            },
            "snapshot_updates": snapshot_updates,
            "adam": {
                "learning_rate": learning_rate,
                "beta1": BETA1,
                "beta2": BETA2,
                "epsilon": ADAM_EPSILON,
            },
            "experiment": experiment_metadata,
        },
        "pipeline_gate": gate_report,
        "normalizers": {"S0": normalizers[0], "C0": normalizers[1], "B0": normalizers[2]},
        "roi": {
            "definition": observation_definition,
            "cell_count": int(np.count_nonzero(fixed_roi)),
            "fraction_of_xz": float(np.mean(fixed_roi)),
            "bounding_box_z0_z1_x0_x1": bounding_box,
            "physical_range_um": physical_range_um,
            "native_boundary_crop_shape": target_boundary.shape,
        },
        "initial": analysis_history[0],
        "physical_initial_diagnostic": {
            "process": INITIAL_PROCESS,
            **initial_image,
            "melt_guard": initial_guard,
            **_hard_counts(initial),
            **initial_melt,
        },
        "segment_initial": history[0],
        "target": {
            "process": TARGET_PROCESS,
            **target_image,
            "melt_guard_diagnostic_only": target_guard,
            "through_thickness_diagnostic_only": target_melt["touches_bottom"],
            **_hard_counts(target),
            **target_melt,
        },
        "best_image": best_image,
        "best_boundary": best_boundary,
        "final": history[-1],
        "best_refresh_sequence": {
            "image": image_refreshes,
            "boundary": boundary_refreshes,
        },
        "component_change_initial_to_best": {
            "normalized_style": (
                best_image["normalized_style"]
                - analysis_history[0]["normalized_style"]
            ),
            "normalized_content": (
                best_image["normalized_content"]
                - analysis_history[0]["normalized_content"]
            ),
            "normalized_boundary": (
                best_image["normalized_boundary"]
                - analysis_history[0]["normalized_boundary"]
            ),
        },
        "initial_to_best_image_improvement_fraction": (initial_loss - best_loss) / initial_loss,
        "melt_guard_enters_best_selection": melt_guard_in_objective,
        "all_scientific_best_guards_zero": (
            best_image["melt_guard"] <= MELT_GUARD_ZERO_TOLERANCE
            if melt_guard_in_objective
            else None
        ),
        "maximum_observed_opportunities": max(row["maximum_opportunities"] for row in history),
        "history_row_count": len(history),
        "gradient_call_count": n_updates - segment_start,
        "adam_count": int(np.asarray(optimizer_state[0].count)),
        "gradient_behavior": gradient_behavior(history),
        "snapshot_states": snapshot_states,
        "timing": {
            "hard_compile_seconds": hard_compile_seconds,
            "gradient_compile_seconds": gradient_compile_seconds,
            "initial_forward_seconds": initial_forward_seconds,
            "target_forward_seconds": target_forward_seconds,
            "segment_start_forward_seconds": start_forward_seconds,
            "final_forward_seconds": final_forward_seconds,
            "best_forward_seconds": best_forward_seconds,
            "schedule_anchor_forward_seconds": anchor_forward_seconds,
            "snapshot_forward_seconds": snapshot_forward_seconds,
            "gradient": _gradient_timing(
                history, n_updates=n_updates, segment_start=segment_start
            ),
            "segment_wall_seconds": time.perf_counter() - segment_wall_started,
            "accumulated_wall_seconds": (
                accumulated_seconds + time.perf_counter() - segment_wall_started
            ),
            "wall_seconds": time.perf_counter() - started,
        },
        "resume": {
            "resumed": resume_from is not None,
            "source_checkpoint": resume_from,
            "resume_count": resume_count,
            "next_update": n_updates,
            "checkpoint_horizon_independent": True,
        },
        "outputs": {
            "history": history_path,
            "summary": summary_path,
            "loss_figure": loss_figure_path,
            "morphology_figure": morphology_figure_path,
            "snapshot_figure": snapshot_figure_path if snapshot_panels else None,
            "checkpoint": checkpoint_path,
        },
    }
    if cross_init_outputs:
        analysis_by_update = {
            int(row["update"]): row for row in analysis_history
        }
        target_state = {
            "update": "Target_B",
            "P_W": float(TARGET_PROCESS[0]),
            "v_mm_per_s": float(TARGET_PROCESS[1]),
            "power_W": float(TARGET_PROCESS[0]),
            "velocity_mm_per_s": float(TARGET_PROCESS[1]),
            "style_loss_raw": float(target_components["style"]),
            "content_loss_raw": float(target_components["content"]),
            "style_hat": float(target_image["normalized_style"]),
            "content_hat": float(target_image["normalized_content"]),
            "L_VGG": float(target_image["image_loss"]),
            "boundary_hat": float(target_image["normalized_boundary"]),
            "mask_hat": float(target_mask_hat),
            "L_guard": float(target_guard),
            "L_opt": float(
                target_image["image_loss"]
                + (target_guard if melt_guard_in_objective else 0.0)
            ),
            "fired": int(_hard_counts(target)["fired_count"]),
            "blocked": int(_hard_counts(target)["blocked_count"]),
            "software_valid": True,
        }
        best_state = dict(
            analysis_by_update[int(best_image["update"])]
        )
        summary["configuration"]["mask_monitor"] = {
            "loss": "MSE(current,target)/MSE(initial,target)",
            "tau_K": MELT_MASK_TAU_K,
            "M0": mask_scale,
            "enters_objective": False,
        }
        summary["milestones"] = {
            "Initial_A": analysis_by_update[0],
            "u10": analysis_by_update[10],
            "u25": analysis_by_update[25],
            "Best": best_state,
            "u50": analysis_by_update[n_updates],
            "Target_B": target_state,
        }
        summary["best"] = {
            "update": int(best_image["update"]),
            "P_W": float(best_state["P_W"]),
            "v_mm_per_s": float(best_state["v_mm_per_s"]),
            "L_VGG": float(best_state["L_VGG"]),
            "style_hat": float(best_state["style_hat"]),
            "content_hat": float(best_state["content_hat"]),
            "boundary_hat": float(best_state["boundary_hat"]),
            "mask_hat": float(best_state["mask_hat"]),
            "L_guard": float(best_state["L_guard"]),
        }
        summary["endpoint_gates"] = {
            "expected_state_count": len(history) == n_updates + 1,
            "expected_gradient_count": sum(
                row["gradient_norm"] != "" for row in history
            )
            == n_updates,
            "adam_count_matches_updates": int(
                np.asarray(optimizer_state[0].count)
            )
            == n_updates,
            "final_is_pure_hard": all(
                history[-1][field] == ""
                for field in (
                    "gradient_qP",
                    "gradient_qv",
                    "gradient_norm",
                    "gradient_runtime_seconds",
                )
            ),
            "scientific_best_guard_zero": bool(
                float(best_state["L_guard"]) <= MELT_GUARD_ZERO_TOLERANCE
            ),
            "scientific_best_software_valid": bool(
                best_state["software_valid"]
            ),
            "earliest_minimum": int(best_image["update"])
            == min(
                int(row["update"])
                for row in analysis_history
                if bool(row["software_valid"])
                and float(row["melt_guard"])
                <= MELT_GUARD_ZERO_TOLERANCE
                and np.isclose(
                    float(row["image_loss"]),
                    float(best_image["image_loss"]),
                    rtol=0.0,
                    atol=0.0,
                )
            ),
        }
        summary["endpoint_gates"]["passed"] = bool(
            all(summary["endpoint_gates"].values())
        )
        summary["outputs"].update(
            {
                "monitor_figure": boundary_monitor_figure_path,
                "snapshot_figure": None,
                "gradient_figure": None,
                "forward_states": forward_states_path,
            }
        )
    if pure_vgg_outputs:
        analysis_by_update = {
            int(row["update"]): row for row in analysis_history
        }
        content_only = morphology_label == "Content"
        loss_field = "L_content" if content_only else "L_VGG"
        milestone_update = pure_vgg_milestone_update(n_updates)
        target_state = {
            "update": "Target",
            "P_W": float(TARGET_PROCESS[0]),
            "v_mm_per_s": float(TARGET_PROCESS[1]),
            "power_W": float(TARGET_PROCESS[0]),
            "velocity_mm_per_s": float(TARGET_PROCESS[1]),
            "style_loss_raw": float(target_components["style"]),
            "content_loss_raw": float(target_components["content"]),
            "style_hat": float(target_image["normalized_style"]),
            "content_hat": float(target_image["normalized_content"]),
            loss_field: float(target_image["image_loss"]),
            "boundary_hat": float(target_image["normalized_boundary"]),
            "mask_hat": float(target_mask_hat),
            "L_guard": float(target_guard),
            "L_opt": float(
                target_image["image_loss"]
                + (target_guard if melt_guard_in_objective else 0.0)
            ),
            "fired": int(_hard_counts(target)["fired_count"]),
            "blocked": int(_hard_counts(target)["blocked_count"]),
            "melt_x_extent_um": float(target_melt["melt_x_extent_um"]),
            "melt_depth_um": float(target_melt["melt_depth_um"]),
            "software_valid": True,
        }
        best_state = dict(analysis_by_update[int(best_image["update"])])
        summary["configuration"].update(
            {
                "objective_identity": (
                    f"{resolution}_pure_content"
                    if content_only
                    else f"{resolution}_pure_vgg_content_heavy_1_to_3"
                ),
                "same_initial_grains": target_problem is problem,
                "mask_monitor": {
                    "loss": "MSE(current,target)/MSE(initial,target)",
                    "tau_K": MELT_MASK_TAU_K,
                    "M0": mask_scale,
                    "enters_objective": False,
                },
            }
        )
        summary["milestones"] = (
            {
                "Initial": analysis_by_update[0],
                "u4": analysis_by_update[4],
                "u10": analysis_by_update[10],
                "Best": best_state,
                f"u{n_updates}": analysis_by_update[n_updates],
                "Target": target_state,
            }
            if content_only
            else {
                "Initial": analysis_by_update[0],
                "u4": analysis_by_update[4],
                "u10": analysis_by_update[10],
                "Best": best_state,
                f"u{n_updates}": analysis_by_update[n_updates],
                "Target": target_state,
            }
            if fixed_observation_bbox is not None
            else {
                "Initial": analysis_by_update[0],
                f"u{milestone_update}": analysis_by_update[milestone_update],
                "Best": best_state,
                f"u{n_updates}": analysis_by_update[n_updates],
                "Target": target_state,
            }
        )
        summary["best"] = {
            "update": int(best_image["update"]),
            "P_W": float(best_state["P_W"]),
            "v_mm_per_s": float(best_state["v_mm_per_s"]),
            loss_field: float(best_state[loss_field]),
            "style_hat": float(best_state["style_hat"]),
            "content_hat": float(best_state["content_hat"]),
            "boundary_hat": float(best_state["boundary_hat"]),
            "mask_hat": float(best_state["mask_hat"]),
            "L_guard": float(best_state["L_guard"]),
        }
        eligible_minimum_rows = [
            row
            for row in analysis_history
            if bool(row["software_valid"])
            and (
                not melt_guard_in_objective
                or float(row["melt_guard"]) <= MELT_GUARD_ZERO_TOLERANCE
            )
        ]
        summary["endpoint_gates"] = {
            "expected_state_count": len(history) == n_updates + 1,
            "expected_gradient_count": sum(
                row["gradient_norm"] != "" for row in history
            )
            == n_updates,
            "adam_count_matches_updates": int(
                np.asarray(optimizer_state[0].count)
            )
            == n_updates,
            "final_is_pure_hard": all(
                history[-1][field] == ""
                for field in (
                    "gradient_qP",
                    "gradient_qv",
                    "gradient_norm",
                    "gradient_runtime_seconds",
                )
            ),
            "scientific_best_software_valid": bool(best_state["software_valid"]),
            "earliest_minimum": int(best_image["update"])
            == min(
                int(row["update"])
                for row in eligible_minimum_rows
                if float(row["image_loss"]) == float(best_image["image_loss"])
            ),
            "monitor_terms_excluded": bool(
                morphology_weights[2] == 0.0
                and not mask_enabled
            ),
        }
        if melt_guard_in_objective:
            summary["endpoint_gates"]["scientific_best_guard_zero"] = bool(
                float(best_state["L_guard"]) <= MELT_GUARD_ZERO_TOLERANCE
            )
        else:
            summary["endpoint_gates"][
                "melt_guard_excluded_from_best_selection"
            ] = True
        if content_only:
            summary["endpoint_gates"]["style_backward_excluded"] = bool(
                morphology_weights[0] == 0.0
            )
        summary["endpoint_gates"]["passed"] = bool(
            all(summary["endpoint_gates"].values())
        )
        summary["outputs"].update(
            {
                "monitor_figure": (
                    None
                    if content_only or fixed_observation_bbox is not None
                    else boundary_monitor_figure_path
                ),
                "snapshot_figure": (
                    snapshot_figure_path if snapshot_panels else None
                ),
                "gradient_figure": None,
                **(
                    {"forward_states": forward_states_path}
                    if content_only or fixed_observation_bbox is not None
                    else {}
                ),
            }
        )
    if mask_enabled:
        mask_configuration = {
            "loss": "MSE(current,target)/MSE(initial,target)",
            "tau_K": MELT_MASK_TAU_K,
            "M0": mask_scale,
            "guard_separate": True,
        }
        if mask_policy_kind == "fixed":
            mask_configuration["fixed_weight"] = float(fixed_mask_weight)
        else:
            mask_configuration["schedule"] = {
                "start_update": int(mask_schedule[0]),
                "full_update": int(mask_schedule[1]),
                "maximum": float(mask_schedule[2]),
            }
        summary["configuration"]["mask"] = mask_configuration
        summary["initial"] = analysis_history[0]
        summary["segment_initial"] = history[0]
        summary["segment_initial_to_best_image_improvement_fraction"] = (
            float(history[0]["image_loss"]) - float(best_image["image_loss"])
        ) / float(history[0]["image_loss"])
        summary["initial_to_best_image_improvement_fraction"] = (
            float(analysis_history[0]["image_loss"])
            - float(best_image["image_loss"])
        ) / float(analysis_history[0]["image_loss"])
        summary["best_image"] = best_image
        summary["best_L_opt"] = best_opt
        summary["best_mask_hat"] = best_mask
        summary["scientific_best_mask_stage"] = scientific_best_stage
        if schedule_enabled:
            summary["scientific_best_schedule_stage"] = scientific_best_stage
        if morphology_weights == DEFAULT_MORPHOLOGY_WEIGHTS:
            summary["quantitative_image_gate"] = {
                "morphology_only_best": 1.102672,
                "finite_radius_candidate": 0.994969,
                "beta100_reference": 0.735580,
                "breaks_morphology_only_platform": bool(
                    float(best_image["image_loss"]) < 1.102672
                ),
                "beats_finite_radius_candidate": bool(
                    float(best_image["image_loss"]) < 0.994969
                ),
            }
        else:
            initial_vgg = float(analysis_history[0]["image_loss"])
            initial_boundary_hat = float(
                analysis_history[0]["normalized_boundary"]
            )
            loss_improved = bool(
                float(best_image["image_loss"]) < initial_vgg
                and not np.isclose(
                    float(best_image["image_loss"]),
                    initial_vgg,
                    rtol=1.0e-6,
                    atol=1.0e-6,
                )
            )
            boundary_improved = bool(
                float(best_image["normalized_boundary"])
                < initial_boundary_hat
                and not np.isclose(
                    float(best_image["normalized_boundary"]),
                    initial_boundary_hat,
                    rtol=1.0e-6,
                    atol=1.0e-6,
                )
            )
            final_vgg = float(analysis_history[-1]["image_loss"])
            final_boundary_hat = float(
                analysis_history[-1]["normalized_boundary"]
            )
            final_mask_hat = float(analysis_history[-1]["mask_hat"])
            final_vgg_improved = bool(
                final_vgg < initial_vgg
                and not np.isclose(
                    final_vgg, initial_vgg, rtol=1.0e-6, atol=1.0e-6
                )
            )
            final_boundary_improved = bool(
                final_boundary_hat < initial_boundary_hat
                and not np.isclose(
                    final_boundary_hat,
                    initial_boundary_hat,
                    rtol=1.0e-6,
                    atol=1.0e-6,
                )
            )
            final_mask_improved = bool(
                final_mask_hat < float(analysis_history[0]["mask_hat"])
                and not np.isclose(
                    final_mask_hat,
                    float(analysis_history[0]["mask_hat"]),
                    rtol=1.0e-6,
                    atol=1.0e-6,
                )
            )
            summary["best_vgg"] = best_image
            summary["quantitative_scientific_gate"] = {
                "initial_vgg_loss": initial_vgg,
                "initial_boundary_hat": initial_boundary_hat,
                "best_vgg_loss_below_initial": loss_improved,
                "boundary_hat_at_best_below_initial": boundary_improved,
                "final_vgg_loss_below_initial": final_vgg_improved,
                "final_boundary_hat_below_initial": final_boundary_improved,
                "final_mask_hat_below_initial": final_mask_improved,
                "quantitative_prerequisites_passed": bool(
                    loss_improved
                    and boundary_improved
                    and final_vgg_improved
                    and final_boundary_improved
                    and final_mask_improved
                ),
                "hard_morphology_review_required": True,
            }
        analysis_by_update = {
            int(row["update"]): row for row in analysis_history
        }
        milestone_updates = [0, 20]
        if mask_schedule is not None:
            milestone_updates.extend(
                (int(mask_schedule[0]), int(mask_schedule[1]))
            )
        milestone_updates.append(int(n_updates))
        summary["milestones"] = {
            str(update): analysis_by_update[update]
            for update in dict.fromkeys(milestone_updates)
            if update in analysis_by_update
        }
        summary["milestones"]["scientific_best"] = best_image
        summary["history_row_count"] = len(analysis_history)
        summary["segment_history_row_count"] = len(history)
        summary["timing"]["prefix_mask_forward_seconds"] = (
            prefix_mask_forward_seconds
        )
        if boundary_monitor_figure:
            summary["outputs"]["boundary_monitor_figure"] = (
                boundary_monitor_figure_path
            )
            summary["outputs"]["gradient_figure"] = None
        else:
            summary["outputs"]["gradient_figure"] = gradient_figure_path
        summary["outputs"]["snapshot_figure"] = None
        summary["endpoint_gates"] = {
            "expected_state_count": len(history) == n_updates - segment_start + 1,
            "expected_gradient_count": sum(
                row["gradient_norm"] != "" for row in history
            )
            == n_updates - segment_start,
            "adam_count_matches_updates": int(
                np.asarray(optimizer_state[0].count)
            )
            == n_updates,
            "final_is_pure_hard": all(
                history[-1][field] == ""
                for field in (
                    "gradient_qP",
                    "gradient_qv",
                    "gradient_norm",
                    "image_gradient_norm",
                    "vgg_gradient_norm",
                    "mask_gradient_norm",
                    "weighted_mask_gradient_norm",
                    "guard_gradient_norm",
                )
            ),
            "fixed_mask_weight_every_state": bool(
                mask_policy_kind != "fixed"
                or all(
                    np.isclose(
                        float(row["lambda_mask"]),
                        float(fixed_mask_weight),
                        rtol=0.0,
                        atol=np.finfo(np.float32).eps,
                    )
                    for row in history
                )
            ),
        }
        summary["endpoint_gates"]["passed"] = bool(
            all(summary["endpoint_gates"].values())
        )
        if stitched_history is not None:
            summary["outputs"].update(
                {
                    "segment_history": history_path,
                    "stitched_history": stitched_history_path,
                }
            )
    _write_json(summary_path, summary)
    print(json.dumps({"event": "complete", **_jsonable(summary)}), flush=True)
    return summary


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Run the 50-step hard-V2 spatial VGG induction POC."
    )
    parser.add_argument("--tesr", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--n-steps", type=int, default=POC_N_STEPS)
    return parser.parse_args()


def main():
    arguments = _parse_args()
    run(arguments.output_dir, arguments.tesr, n_steps=arguments.n_steps)


if __name__ == "__main__":
    main()
