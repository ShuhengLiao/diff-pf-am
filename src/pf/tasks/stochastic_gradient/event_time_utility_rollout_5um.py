"""Run a 16-step pure Event-Time utility rollout from Recover q13."""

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
    LOSS_ATOL,
    LOSS_RTOL,
)
from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import (
    build_poc_problem,
    prepare_target,
)
from src.pf.tasks.stochastic_gradient.probe_event_time_gradient_5um import (
    _make_pure_event_time_gradient_evaluator,
    _normalize,
)
from src.pf.tasks.stochastic_gradient.q13_multi_gradient_poc_5um import (
    RADIUS_4R,
)
from src.pf.tasks.validate_ss316l_event_time_e2e_backward_q13_5um import (
    _make_production_forward,
)


N_UPDATES = 16
FIXED_STEP = float(RADIUS_4R)
Q13_PROCESS = np.asarray(
    (
        EXPECTED_POINTS["q13"]["P_W"],
        EXPECTED_POINTS["q13"]["v_mm_per_s"],
    ),
    dtype=np.float64,
)
Q13_LOSS = float(EXPECTED_POINTS["q13"]["L_ref"])
CSV_FIELDS = (
    "update",
    "P",
    "v",
    "hard_loss",
    "best_so_far",
    "g_ET_logP",
    "g_ET_logv",
    "direction_logP",
    "direction_logv",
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


def _evaluate_hard(compiled, log_shift, update):
    loss_device, process_device = compiled(
        jnp.asarray(log_shift, dtype=jnp.float32)
    )
    loss_device.block_until_ready()
    loss, process = jax.device_get((loss_device, process_device))
    loss = float(np.asarray(loss))
    process = np.asarray(process, dtype=np.float64)
    if not np.all(np.isfinite((loss, *process))):
        raise FloatingPointError(
            f"production hard forward is non-finite at update {update}"
        )
    print(
        json.dumps(
            {
                "event": "hard_forward",
                "update": update,
                "P": float(process[0]),
                "v": float(process[1]),
                "hard_loss": loss,
            }
        ),
        flush=True,
    )
    return loss, process


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    normalization = _load_json(arguments.normalization)
    problem = build_poc_problem(arguments.tesr)
    target = prepare_target(arguments.target)
    scales = {
        "vgg": float(normalization["vgg"]),
        "mask": float(normalization["mask"]),
    }
    configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")

    production_forward = _make_production_forward(problem, target, scales)

    def hard_objective(log_shift):
        result = production_forward(log_shift)
        return result["L_ref"], result["process"]

    zero_q = jnp.zeros((2,), dtype=jnp.float32)
    hard_compiled = jax.jit(hard_objective).lower(zero_q).compile()
    evaluate_event_time = _make_pure_event_time_gradient_evaluator(
        problem, target, scales
    )

    current = np.zeros((2,), dtype=np.float64)
    current_loss, current_process = _evaluate_hard(
        hard_compiled, current, 0
    )
    if not np.isclose(
        current_loss, Q13_LOSS, rtol=LOSS_RTOL, atol=LOSS_ATOL
    ):
        raise RuntimeError(
            f"q13 hard loss changed: {current_loss} vs {Q13_LOSS}"
        )
    if not np.allclose(
        current_process, Q13_PROCESS, rtol=0.0, atol=1.0e-5
    ):
        raise RuntimeError("q13 process changed")

    best_loss = current_loss
    best_update = 0
    best_process = current_process.copy()
    rows = [
        {
            "update": 0,
            "P": float(current_process[0]),
            "v": float(current_process[1]),
            "hard_loss": current_loss,
            "best_so_far": current_loss,
            "g_ET_logP": "",
            "g_ET_logv": "",
            "direction_logP": "",
            "direction_logv": "",
        }
    ]

    for applied_update in range(1, N_UPDATES + 1):
        gradient_update = applied_update - 1
        event_loss, gradient = evaluate_event_time(current)
        if not np.isclose(
            event_loss, current_loss, rtol=LOSS_RTOL, atol=LOSS_ATOL
        ):
            raise RuntimeError(
                "Event-Time exact-hard primal differs from production loss "
                f"at update {gradient_update}: {event_loss} vs {current_loss}"
            )
        direction, _ = _normalize(
            -gradient,
            f"pure Event-Time gradient at update {gradient_update}",
        )
        print(
            json.dumps(
                {
                    "event": "event_time_gradient",
                    "gradient_evaluated_at_update": gradient_update,
                    "applied_to_update": applied_update,
                    "g_ET": gradient.tolist(),
                    "direction": direction.tolist(),
                }
            ),
            flush=True,
        )

        current = current + FIXED_STEP * direction
        current_loss, current_process = _evaluate_hard(
            hard_compiled, current, applied_update
        )
        if current_loss < best_loss:
            best_loss = current_loss
            best_update = applied_update
            best_process = current_process.copy()
        row = {
            "update": applied_update,
            "P": float(current_process[0]),
            "v": float(current_process[1]),
            "hard_loss": current_loss,
            "best_so_far": best_loss,
            "g_ET_logP": float(gradient[0]),
            "g_ET_logv": float(gradient[1]),
            "direction_logP": float(direction[0]),
            "direction_logv": float(direction[1]),
        }
        rows.append(row)
        print(json.dumps({"event": "update_complete", **row}), flush=True)

    summary = {
        "loss_trajectory": [row["hard_loss"] for row in rows],
        "best_so_far_trajectory": [row["best_so_far"] for row in rows],
        "best_update": best_update,
        "best_P": float(best_process[0]),
        "best_v": float(best_process[1]),
        "best_loss": best_loss,
        "final_P": rows[-1]["P"],
        "final_v": rows[-1]["v"],
        "final_loss": rows[-1]["hard_loss"],
        "fixed_step": FIXED_STEP,
    }
    _write_csv(
        reports / "event_time_utility_rollout_16step.csv",
        rows,
    )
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
