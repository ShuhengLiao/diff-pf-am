"""Combine q13 Event-Time and finite-radius gradients in log(P), log(v)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.ss316l_design.roi_vgg_design import configure_vgg_target
from src.pf.tasks.audit_ss316l_recover_q13_to_4r_events_5um import (
    EXPECTED_POINTS,
)
from src.pf.tasks.demo_ss316l_event_time_sensitivity_q13_4r_5um import (
    _fixed_path_sensitivity,
)
from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import (
    build_poc_problem,
    prepare_target,
)
from src.pf.tasks.scan_ss316l_recover_iter13_hard_landscape_5um import (
    EXPECTED_DELTA_Q,
)
from src.pf.tasks.validate_ss316l_event_time_e2e_backward_q13_5um import (
    _make_event_time_forward,
    _make_production_forward,
)


RADIUS_R = float(np.linalg.norm(EXPECTED_DELTA_Q))
RADIUS_4R = 4.0 * RADIUS_R
CSV_FIELDS = (
    "direction",
    "delta_logP",
    "delta_logv",
    "resulting_P",
    "resulting_v",
    "hard_loss",
    "delta_loss",
)


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _normalize(values, name):
    values = np.asarray(values, dtype=np.float64)
    norm = float(np.linalg.norm(values))
    if not np.isfinite(norm) or norm == 0.0:
        raise RuntimeError(f"{name} cannot be normalized")
    return values / norm


def _evaluate_hard(compiled, direction, delta_q, q13_loss):
    loss_device, process_device = compiled(
        jnp.asarray(delta_q, dtype=jnp.float32)
    )
    loss_device.block_until_ready()
    loss, process = jax.device_get((loss_device, process_device))
    loss = float(np.asarray(loss))
    process = np.asarray(process, dtype=np.float64)
    if not np.all(np.isfinite((loss, *process))):
        raise FloatingPointError(f"non-finite production hard forward: {direction}")
    row = {
        "direction": direction,
        "delta_logP": float(delta_q[0]),
        "delta_logv": float(delta_q[1]),
        "resulting_P": float(process[0]),
        "resulting_v": float(process[1]),
        "hard_loss": loss,
        "delta_loss": loss - q13_loss,
    }
    print(json.dumps({"event": "hard_forward", **row}), flush=True)
    return row


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)

    normalization = _load_json(arguments.normalization)
    problem = build_poc_problem(arguments.tesr)
    target = prepare_target(arguments.target)
    scales = {
        "vgg": float(normalization["vgg"]),
        "mask": float(normalization["mask"]),
    }
    configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")

    event_forward, _, _ = _make_event_time_forward(problem, target, scales)
    accepted = int(problem["bank"].accepted_count)
    zero_q = jnp.zeros((2,), dtype=jnp.float32)
    zero_timing = jnp.zeros((accepted,), dtype=jnp.float32)

    def local_objective(log_shift, timing_offsets):
        result = event_forward(log_shift, timing_offsets)
        auxiliary = (
            result["first_fire_step"],
            result["guard_before_fire"],
            result["guard_at_fire"],
        )
        return result["L_ref"], auxiliary

    local_value_and_grad = jax.jit(
        jax.value_and_grad(
            local_objective,
            argnums=(0, 1),
            has_aux=True,
        )
    )
    (
        (q13_loss_device, local_auxiliary_device),
        (direct_gradient_device, timing_gradient_device),
    ) = local_value_and_grad(zero_q, zero_timing)
    (
        q13_loss_device,
        local_auxiliary_device,
        direct_gradient_device,
        timing_gradient_device,
    ) = jax.device_get(
        (
            q13_loss_device,
            local_auxiliary_device,
            direct_gradient_device,
            timing_gradient_device,
        )
    )
    q13_loss = float(np.asarray(q13_loss_device))
    first_fire_step, guard_before_fire, guard_at_fire = (
        np.asarray(value) for value in local_auxiliary_device
    )
    direct_gradient = np.asarray(direct_gradient_device, dtype=np.float64)
    timing_gradient = np.asarray(timing_gradient_device, dtype=np.float64)

    fired_ids = np.flatnonzero(first_fire_step >= 0).astype(np.int32)
    dtstar_dq, _ = _fixed_path_sensitivity(
        problem,
        fired_ids,
        first_fire_step[fired_ids],
        np.stack(
            (
                guard_before_fire[fired_ids],
                guard_at_fire[fired_ids],
            ),
            axis=1,
        ),
    )
    event_time_contribution = timing_gradient[fired_ids] @ dtstar_dq
    g_local = direct_gradient + event_time_contribution
    if not np.all(np.isfinite((q13_loss, *g_local))):
        raise FloatingPointError("q13 loss or local gradient is non-finite")
    print(
        json.dumps(
            {
                "event": "local_gradient",
                "q13_loss": q13_loss,
                "g_direct": direct_gradient.tolist(),
                "g_event_time": event_time_contribution.tolist(),
                "g_local": g_local.tolist(),
            }
        ),
        flush=True,
    )

    production_forward = _make_production_forward(problem, target, scales)

    def hard_objective(log_shift):
        result = production_forward(log_shift)
        return result["L_ref"], result["process"]

    hard_compiled = jax.jit(hard_objective).lower(zero_q).compile()
    stencil_specs = (
        ("finite_logP_plus", np.asarray((RADIUS_4R, 0.0))),
        ("finite_logP_minus", np.asarray((-RADIUS_4R, 0.0))),
        ("finite_logv_plus", np.asarray((0.0, RADIUS_4R))),
        ("finite_logv_minus", np.asarray((0.0, -RADIUS_4R))),
    )
    rows = [
        _evaluate_hard(hard_compiled, name, delta_q, q13_loss)
        for name, delta_q in stencil_specs
    ]
    stencil_losses = {row["direction"]: row["hard_loss"] for row in rows}
    g_finite = np.asarray(
        (
            (
                stencil_losses["finite_logP_plus"]
                - stencil_losses["finite_logP_minus"]
            )
            / (2.0 * RADIUS_4R),
            (
                stencil_losses["finite_logv_plus"]
                - stencil_losses["finite_logv_minus"]
            )
            / (2.0 * RADIUS_4R),
        ),
        dtype=np.float64,
    )

    d_local = _normalize(-g_local, "d_local")
    d_finite = _normalize(-g_finite, "d_finite")
    d_combined = _normalize(d_local + d_finite, "d_combined")
    candidate_specs = (
        ("local", RADIUS_4R * d_local),
        ("finite", RADIUS_4R * d_finite),
        ("combined", RADIUS_4R * d_combined),
    )
    candidate_rows = [
        _evaluate_hard(hard_compiled, name, delta_q, q13_loss)
        for name, delta_q in candidate_specs
    ]
    rows.extend(candidate_rows)
    candidate_losses = {
        row["direction"]: row["hard_loss"] for row in candidate_rows
    }

    summary = {
        "g_local": g_local.tolist(),
        "g_direct": direct_gradient.tolist(),
        "g_event_time": event_time_contribution.tolist(),
        "g_finite": g_finite.tolist(),
        "d_local": d_local.tolist(),
        "d_finite": d_finite.tolist(),
        "d_combined": d_combined.tolist(),
        "q13_loss": q13_loss,
        "stencil_losses": stencil_losses,
        "candidate_losses": candidate_losses,
        "radius_r": RADIUS_R,
        "radius_4r": RADIUS_4R,
    }
    _write_csv(reports / "q13_multi_gradient_poc.csv", rows)
    _write_json(reports / "summary.json", summary)
    print(json.dumps({"event": "complete", **summary}), flush=True)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tesr", type=Path, default=Path("data/neper/ex2_full_5um/raster.tesr")
    )
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
