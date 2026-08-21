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
    roi_bounding_box,
    roi_soft_boundary,
)
from src.pf.tasks.stochastic_gradient.hard_v2_real_target_vgg_induction_long import (
    _hard_maximum_xz,
    _track_xz,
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
    _save_morphology_figure,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_pv_cet_map_5um import (
    _configure_style,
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


def process_from_q(q):
    values = jnp.asarray(q)
    if values.shape != (2,):
        raise ValueError("q must have shape (2,)")
    return jnp.asarray(INITIAL_PROCESS, dtype=values.dtype) * jnp.exp(values)


def normalized_image_components(style, content, boundary, normalizers):
    values = np.asarray((style, content, boundary), dtype=np.float64)
    scales = np.asarray(normalizers, dtype=np.float64)
    if values.shape != (3,) or not np.all(np.isfinite(values)):
        raise ValueError("image components must be three finite scalars")
    if scales.shape != (3,) or not np.all(np.isfinite(scales)) or np.any(scales <= 0):
        raise ValueError("normalizers must be three positive finite scalars")
    normalized = values / scales
    return {
        "normalized_style": float(normalized[0]),
        "normalized_content": float(normalized[1]),
        "normalized_boundary": float(normalized[2]),
        "image_loss": float(
            0.5 * normalized[0] + 0.5 * normalized[1] + normalized[2]
        ),
    }


def endpoint_image_gate(initial_image_loss, target_image_loss, normalizers, initial_guard):
    """Validate image normalization and q0 guard without gating Target melt."""
    scales = np.asarray(normalizers, dtype=np.float64)
    return {
        "target_image_zero": bool(
            abs(float(target_image_loss)) <= TARGET_IMAGE_TOLERANCE
        ),
        "initial_image_two": bool(
            np.isclose(
                float(initial_image_loss),
                2.0,
                rtol=INITIAL_IMAGE_RTOL,
                atol=INITIAL_IMAGE_ATOL,
            )
        ),
        "positive_finite_normalizers": bool(
            scales.shape == (3,)
            and np.all(np.isfinite(scales))
            and np.all(scales > 0.0)
        ),
        "initial_guard_zero": bool(
            float(initial_guard) <= MELT_GUARD_ZERO_TOLERANCE
        ),
    }


def _eligible(record):
    return bool(
        record["software_valid"]
        and np.isfinite(float(record["image_loss"]))
        and np.isfinite(float(record["melt_guard"]))
        and float(record["melt_guard"]) <= MELT_GUARD_ZERO_TOLERANCE
    )


def update_best(best, record, update, *, key):
    if key not in ("image_loss", "normalized_boundary"):
        raise ValueError("best key must be image_loss or normalized_boundary")
    if not _eligible(record):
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
    *, n_steps, learning_rate, boundary_beta, normalizers
):
    return {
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
        "image_loss": "0.5*style/S0 + 0.5*content/C0 + boundary/B0",
        "pf_integrator": "custom_vjp",
        "backward_kind": "time_only",
        "remat_mode": "two_level",
        "remat_chunk_steps": REMAT_CHUNK_STEPS,
        "adam": {
            "learning_rate": float(learning_rate),
            "beta1": BETA1,
            "beta2": BETA2,
            "epsilon": ADAM_EPSILON,
            "dtype": "float32",
        },
    }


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


def _write_history(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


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


def _record_from_gradient(q, value, elapsed, normalizers, spacing_um):
    (total_loss, auxiliary), gradient = value
    gradient_host = np.asarray(gradient, dtype=np.float64)
    components = normalized_image_components(
        auxiliary["style_loss"],
        auxiliary["content_loss"],
        auxiliary["boundary_mse"],
        normalizers,
    )
    return {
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
        components["style"], components["content"], boundary_mse, normalizers
    )
    maximum_xz = _hard_maximum_xz(result, shape)
    guard = float(melt_guard_from_xz_maximum(maximum_xz, boundary_mask))
    return {
        "q": np.asarray(q, dtype=np.float64),
        "process": np.asarray(process_from_q(q), dtype=np.float64),
        "total_loss": float(normalized["image_loss"] + guard),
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
    if artifact_prefix is not None and (
        not isinstance(artifact_prefix, str) or not artifact_prefix
    ):
        raise ValueError("artifact_prefix must be a nonempty string or None")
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
    else:
        history_path = reports / f"{artifact_prefix}_{n_updates}step.csv"
        summary_path = reports / f"{artifact_prefix}_summary.json"
        loss_figure_path = figures / f"{artifact_prefix}_loss.png"
        morphology_figure_path = figures / f"{artifact_prefix}_morphology.png"
        snapshot_figure_path = figures / f"{artifact_prefix}_progression.png"
    if history_filename is not None:
        history_path = reports / history_filename
    if checkpoint_filename is None:
        checkpoint_filename = (
            "vgg_spatial_induction_latest.npz"
            if artifact_prefix is None
            else f"{artifact_prefix}_latest.npz"
        )
    checkpoint_path = checkpoints / checkpoint_filename

    problem = build_poc_problem(tesr_path)
    shape = tuple(int(value) for value in problem["shape_zyx"])
    spacing_um = tuple(1000.0 * float(value) for value in problem["config"].spacing)
    if not np.allclose(spacing_um, (5.0, 5.0, 5.0)):
        raise RuntimeError(f"spatial induction requires 5 um spacing, got {spacing_um}")
    if problem["bank_sha256"] != EXPECTED_BANK_SHA256:
        raise RuntimeError("candidate bank changed")
    parameters = problem["parameters"]._replace(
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

    compile_started = time.perf_counter()
    hard_compiled = jax.jit(fixed_hard_forward).lower(
        jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)
    ).compile()
    hard_compile_seconds = time.perf_counter() - compile_started
    initial_device, initial_forward_seconds = _run_compiled(
        hard_compiled, jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)
    )
    target_device, target_forward_seconds = _run_compiled(
        hard_compiled, jnp.asarray(TARGET_PROCESS, dtype=jnp.float32)
    )
    initial, target = jax.device_get((initial_device, target_device))
    if not _hard_result_valid(initial) or not _hard_result_valid(target):
        raise RuntimeError("Initial or Target hard forward failed software gates")

    initial_melted, initial_solid = _track_xz(initial, shape, liquidus)
    target_melted, target_solid = _track_xz(target, shape, liquidus)
    fixed_roi = common_fixed_roi(
        initial_melted, initial_solid, target_melted, target_solid
    )
    bounding_box = roi_bounding_box(fixed_roi, padding=1)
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
    configure_vgg_target(target_boundary, device="cpu")
    initial_components = vgg_bridge.components_np(initial_boundary[None, ...])
    target_components = vgg_bridge.components_np(target_boundary[None, ...])
    boundary0 = _boundary_mse(initial_boundary, target_boundary)
    normalizers = np.asarray(
        (initial_components["style"], initial_components["content"], boundary0),
        dtype=np.float64,
    )
    if not np.all(np.isfinite(normalizers)) or np.any(normalizers <= 0.0):
        raise RuntimeError("S0, C0, and B0 must be positive finite values")
    initial_image = normalized_image_components(
        initial_components["style"],
        initial_components["content"],
        boundary0,
        normalizers,
    )
    target_image = normalized_image_components(
        target_components["style"],
        target_components["content"],
        _boundary_mse(target_boundary, target_boundary),
        normalizers,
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

    fixed_roi_device = jax.lax.stop_gradient(
        jnp.asarray(fixed_roi, dtype=jnp.float32)
    )
    target_boundary_device = jax.lax.stop_gradient(
        jnp.asarray(target_boundary, dtype=jnp.float32)
    )
    weights_device = jax.lax.stop_gradient(
        jnp.asarray((0.5 / normalizers[0], 0.5 / normalizers[1]), jnp.float32)
    )
    boundary_scale_device = jax.lax.stop_gradient(
        jnp.asarray(normalizers[2], dtype=jnp.float32)
    )
    time_forward = make_hard_v2_backward_forward(
        problem,
        n_steps=n_steps,
        capacity=CAPACITY,
        backward_kind="time_only",
        q_occ_max=Q_OCC_MAX,
        remat_chunk_steps=REMAT_CHUNK_STEPS,
        remat_mode="two_level",
        pf_integrator="custom_vjp",
        fixed_pf_parameters=parameters,
    )
    thermal_monitor = make_center_xz_thermal_monitor(problem, n_steps)

    def objective(q):
        process = process_from_q(q)
        result = time_forward(process, parameters)
        maximum_xz, melt_guard = thermal_monitor(process)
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
        image_loss = weighted_vgg + boundary_mse / boundary_scale_device
        auxiliary = {
            "process": process,
            "style_loss": style_loss,
            "content_loss": content_loss,
            "boundary_mse": boundary_mse,
            "image_loss": image_loss,
            "melt_guard": melt_guard,
            "maximum_temperature_xz": maximum_xz,
            "fired": result["state"].fired,
            "blocked": result["blocked"],
            "maximum_opportunities": result["maximum_opportunities"],
            "finite": result["finite"],
            "overflow_count": result["overflow_count"],
            "invalid_time_count": result["invalid_time_count"],
            "ordering_error_count": result["ordering_error_count"],
        }
        return image_loss + melt_guard, auxiliary

    checkpoint_configuration = adam_checkpoint_configuration(
        n_steps=n_steps,
        learning_rate=learning_rate,
        boundary_beta=boundary_beta,
        normalizers=normalizers,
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
    start_q_host = np.asarray(jax.device_get(q_device), dtype=np.float32)
    compile_started = time.perf_counter()
    gradient_compiled = jax.jit(
        jax.value_and_grad(objective, has_aux=True)
    ).lower(q_device).compile()
    gradient_compile_seconds = time.perf_counter() - compile_started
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
    }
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
        "start_gradient_norm": float(np.linalg.norm(start_gradient_host)),
        "start_gradient_runtime_seconds": pending_elapsed,
        "roi_cell_count": int(np.count_nonzero(fixed_roi)),
        "roi_fraction_of_xz": float(np.mean(fixed_roi)),
        "roi_bounding_box_z0_z1_x0_x1": bounding_box,
        "vgg": vgg_bridge.metadata(),
    }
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
            "checkpoint_loaded_without_mutation": True,
            "outputs": {"summary": summary_path},
        }
        _write_json(summary_path, summary)
        print(json.dumps({"event": "sanity_complete", **_jsonable(summary)}), flush=True)
        return summary

    segment_wall_started = time.perf_counter()
    for update in range(start_update, n_updates):
        if update == start_update:
            value, elapsed = pending_value, pending_elapsed
        else:
            value, elapsed = _run_compiled(gradient_compiled, q_device)
        record = _record_from_gradient(
            np.asarray(jax.device_get(q_device), dtype=np.float64),
            value,
            elapsed,
            normalizers,
            spacing_um,
        )
        best_image, image_refreshed = update_best(
            best_image, record, update, key="image_loss"
        )
        best_boundary, boundary_refreshed = update_best(
            best_boundary, record, update, key="normalized_boundary"
        )
        if best_image is None or best_boundary is None:
            raise RuntimeError("segment start did not establish guard-zero best records")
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
        history.append(
            history_row(
                update,
                record,
                best_image,
                best_boundary,
                delta_q=delta_q,
                segment_start=segment_start,
                boundary_beta=boundary_beta,
                normalizers=normalizers,
            )
        )
        previous_q = current_q
        _write_history(history_path, history)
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
            jnp.asarray(value[1], dtype=q_device.dtype), optimizer_state, q_device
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
    )
    best_image, image_refreshed = update_best(
        best_image, final_record, n_updates, key="image_loss"
    )
    best_boundary, boundary_refreshed = update_best(
        best_boundary, final_record, n_updates, key="normalized_boundary"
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
    history.append(
        history_row(
            n_updates,
            final_record,
            best_image,
            best_boundary,
            delta_q=final_q - previous_q,
            segment_start=segment_start,
            boundary_beta=boundary_beta,
            normalizers=normalizers,
        )
    )
    validate_complete_history(
        history, n_updates=n_updates, segment_start=segment_start
    )
    _write_history(history_path, history)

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
    )
    if not np.isclose(
        best_record["image_loss"], best_image["image_loss"], rtol=1.0e-5, atol=1.0e-6
    ):
        raise RuntimeError("best hard morphology does not reproduce best image loss")

    _save_loss_figure(
        loss_figure_path,
        history,
        n_updates=n_updates,
        segment_start=segment_start,
    )
    colors = build_orientation_bank(
        int(problem["config"].num_orientations), seed=1
    ).ipf_z_colors
    if segment_start == 0:
        morphology_panels = (
            ("Initial", INITIAL_PROCESS, initial),
            ("Best", tuple(best_image["process"]), best_result),
            ("Target", TARGET_PROCESS, target),
        )
    else:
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
    _save_morphology_figure(
        morphology_figure_path, problem, morphology_panels, colors, dpi=400
    )
    cached_results = {
        segment_start: start_hard_result,
        n_updates: final_result,
        int(best_image["update"]): best_result,
    }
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
    initial_loss = float(history[0]["image_loss"])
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
            "image_loss": "0.5*style/S0 + 0.5*content/C0 + boundary/B0",
            "pf_integrator": "custom_vjp",
            "backward_kind": "time_only",
            "snapshot_updates": snapshot_updates,
            "adam": {
                "learning_rate": learning_rate,
                "beta1": BETA1,
                "beta2": BETA2,
                "epsilon": ADAM_EPSILON,
            },
        },
        "pipeline_gate": gate_report,
        "normalizers": {"S0": normalizers[0], "C0": normalizers[1], "B0": normalizers[2]},
        "roi": {
            "cell_count": int(np.count_nonzero(fixed_roi)),
            "fraction_of_xz": float(np.mean(fixed_roi)),
            "bounding_box_z0_z1_x0_x1": bounding_box,
        },
        "initial": history[0],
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
                - history[0]["normalized_style"]
            ),
            "normalized_content": (
                best_image["normalized_content"]
                - history[0]["normalized_content"]
            ),
            "normalized_boundary": (
                best_image["normalized_boundary"]
                - history[0]["normalized_boundary"]
            ),
        },
        "initial_to_best_image_improvement_fraction": (initial_loss - best_loss) / initial_loss,
        "all_scientific_best_guards_zero": best_image["melt_guard"] <= MELT_GUARD_ZERO_TOLERANCE,
        "maximum_observed_opportunities": max(row["maximum_opportunities"] for row in history),
        "history_row_count": len(history),
        "gradient_call_count": n_updates - segment_start,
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
