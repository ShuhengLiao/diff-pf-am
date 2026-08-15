"""Decompose the remaining q5-to-q6 improvement along a fixed replay path."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.ss316l_design.roi_vgg_design import configure_vgg_target
from src.pf.tasks.audit_ss316l_recover_q13_to_4r_events_5um import (
    LOSS_ATOL,
    LOSS_RTOL,
)
from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import (
    POC_N_STEPS,
    build_poc_problem,
    prepare_target,
)
from src.pf.tasks.stochastic_gradient.probe_event_time_terminal_loss_5um import (
    _event_result,
    _make_replay_forward,
    _run_replay,
)
from src.pf.tasks.stochastic_gradient.probe_q5_q6_timing_contribution_5um import (
    EXPECTED_COMMON,
    EXPECTED_Q5_FIRED,
    EXPECTED_Q5_LOSS,
    EXPECTED_Q5_ONLY,
    EXPECTED_Q5_PROCESS,
    EXPECTED_Q6_FIRED,
    EXPECTED_Q6_LOSS,
    EXPECTED_Q6_ONLY,
    EXPECTED_Q6_PROCESS,
    _assert_loss,
    _assert_process,
    _load_partial_rollout,
    _validate_event_result,
)
from src.pf.tasks.validate_ss316l_event_time_e2e_backward_q13_5um import (
    _make_event_time_forward,
)


EXPECTED_C_LOSS = 1.4901180267333984
EXPECTED_D_LOSS = 1.4539743661880493


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _load_timing_contribution(path):
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    if report.get("attribution_valid") is not True:
        raise RuntimeError("prior timing contribution is not valid")
    expected_counts = {
        "q5_fired": EXPECTED_Q5_FIRED,
        "q6_fired": EXPECTED_Q6_FIRED,
        "common": EXPECTED_COMMON,
        "q6_only": EXPECTED_Q6_ONLY,
        "q5_only": EXPECTED_Q5_ONLY,
    }
    if report.get("event_counts") != expected_counts:
        raise RuntimeError("prior timing-contribution event counts changed")
    for name, expected_process, expected_loss in (
        ("q5", EXPECTED_Q5_PROCESS, EXPECTED_Q5_LOSS),
        ("q6", EXPECTED_Q6_PROCESS, EXPECTED_Q6_LOSS),
    ):
        point = report["points"][name]
        _assert_process(
            np.asarray((point["P_W"], point["v_mm_per_s"]), dtype=np.float64),
            expected_process,
            f"prior {name} process",
        )
        _assert_loss(
            float(point["hard_loss"]), expected_loss, f"prior {name} hard loss"
        )
    c_replay = report["common_q5time_replay"]
    d_replay = report["common_q6time_replay"]
    for name, replay, expected_loss in (
        ("C", c_replay, EXPECTED_C_LOSS),
        ("D", d_replay, EXPECTED_D_LOSS),
    ):
        _assert_loss(float(replay["loss"]), expected_loss, f"prior {name} loss")
        if int(replay["implanted_count"]) != EXPECTED_COMMON or int(
            replay["skipped_count"]
        ) != 0:
            raise RuntimeError(f"prior {name} replay did not implant 206/206")
    _assert_loss(
        float(d_replay["loss"]),
        float(report["points"]["q6"]["hard_loss"]),
        "prior D versus q6 hard loss",
    )
    return report


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    rollout_rows, shifts = _load_partial_rollout(arguments.partial_rollout)
    prior = _load_timing_contribution(arguments.timing_contribution)
    q5_expected_loss = float(rollout_rows[5]["hard_loss"])
    q6_expected_loss = float(rollout_rows[6]["hard_loss"])
    _assert_loss(q5_expected_loss, EXPECTED_Q5_LOSS, "partial rollout q5 loss")
    _assert_loss(q6_expected_loss, EXPECTED_Q6_LOSS, "partial rollout q6 loss")

    normalization = json.loads(
        Path(arguments.normalization).read_text(encoding="utf-8")
    )
    problem = build_poc_problem(arguments.tesr)
    target = prepare_target(arguments.target)
    scales = {
        "vgg": float(normalization["vgg"]),
        "mask": float(normalization["mask"]),
    }
    configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")

    accepted = int(problem["bank"].accepted_count)
    zero_q = jnp.zeros((2,), dtype=jnp.float32)
    zero_timing = jnp.zeros((accepted,), dtype=jnp.float32)
    event_forward, _, _ = _make_event_time_forward(problem, target, scales)
    event_compiled = jax.jit(event_forward).lower(zero_q, zero_timing).compile()
    q5 = _event_result(
        event_compiled(jnp.asarray(shifts[5], dtype=jnp.float32), zero_timing),
        accepted,
    )
    q6 = _event_result(
        event_compiled(jnp.asarray(shifts[6], dtype=jnp.float32), zero_timing),
        accepted,
    )
    _validate_event_result(
        "q5", q5, EXPECTED_Q5_PROCESS, q5_expected_loss
    )
    _validate_event_result(
        "q6", q6, EXPECTED_Q6_PROCESS, q6_expected_loss
    )

    q5_ids = np.flatnonzero(q5["fired"]).astype(np.int32)
    q6_ids = np.flatnonzero(q6["fired"]).astype(np.int32)
    common_ids = np.intersect1d(q5_ids, q6_ids, assume_unique=True).astype(
        np.int32
    )
    q5_only_ids = np.setdiff1d(q5_ids, q6_ids, assume_unique=True)
    q6_only_ids = np.setdiff1d(q6_ids, q5_ids, assume_unique=True)
    counts = (
        q5_ids.size,
        q6_ids.size,
        common_ids.size,
        q5_only_ids.size,
        q6_only_ids.size,
    )
    expected_counts = (
        EXPECTED_Q5_FIRED,
        EXPECTED_Q6_FIRED,
        EXPECTED_COMMON,
        EXPECTED_Q5_ONLY,
        EXPECTED_Q6_ONLY,
    )
    if counts != expected_counts:
        raise RuntimeError(f"q5/q6 fired-set counts changed: {counts}")
    if common_ids.size + q5_only_ids.size != q5_ids.size:
        raise RuntimeError("q5 fired-set accounting does not close")
    if common_ids.size + q6_only_ids.size != q6_ids.size:
        raise RuntimeError("q6 fired-set accounting does not close")
    print(
        json.dumps(
            {
                "event": "production_complete",
                "A_q5_hard": q5["loss"],
                "q6_hard": q6["loss"],
                "common_event_count": int(common_ids.size),
                "q5_only_count": int(q5_only_ids.size),
                "q6_only_count": int(q6_only_ids.size),
            }
        ),
        flush=True,
    )

    replay_forward, padded_count = _make_replay_forward(
        problem, target, scales, shifts[5]
    )
    selected = np.zeros((padded_count,), dtype=bool)
    selected[common_ids] = True
    q5_schedule = np.full((padded_count,), -1, dtype=np.int32)
    q5_schedule[common_ids] = q5["first_fire_step"][common_ids]
    selected_steps = q5_schedule[common_ids]
    if np.any((selected_steps < 1) | (selected_steps > POC_N_STEPS)):
        raise RuntimeError("q5 common-event schedule is outside the simulation")
    compiled_replay = jax.jit(replay_forward).lower(
        jnp.asarray(q5_schedule), jnp.asarray(selected)
    ).compile()
    b_replay = _run_replay(
        compiled_replay,
        jnp.asarray(q5_schedule),
        jnp.asarray(selected),
        int(common_ids.size),
        "B_q5thermal_common_q5time",
    )

    a_loss = q5["loss"]
    b_loss = b_replay["loss"]
    c_replay = prior["common_q5time_replay"]
    d_replay = prior["common_q6time_replay"]
    c_loss = float(c_replay["loss"])
    d_loss = float(d_replay["loss"])
    decomposition_valid = bool(
        b_replay["implanted_count"] == EXPECTED_COMMON
        and b_replay["skipped_count"] == 0
    )

    report = {
        "ordered_losses": {
            "A_q5_hard": a_loss,
            "B_q5thermal_common_q5time": b_loss,
            "C_q6thermal_common_q5time": c_loss,
            "D_q6thermal_common_q6time": d_loss,
        },
        "event_counts": {
            "q5_fired": int(q5_ids.size),
            "q6_fired": int(q6_ids.size),
            "common": int(common_ids.size),
            "q5_only": int(q5_only_ids.size),
            "q6_only": int(q6_only_ids.size),
        },
        "B_replay": b_replay,
        "prior_C_replay": c_replay,
        "prior_D_replay": d_replay,
        "decomposition_valid": decomposition_valid,
        "path_order": ["A", "B", "C", "D"],
        "interpretation_scope": (
            "This is a controlled path-dependent A-to-B-to-C-to-D attribution; "
            "it is not a unique or order-independent decomposition."
        ),
    }

    if decomposition_valid:
        effects = {
            "q5_only_effect": a_loss - b_loss,
            "thermal_effect": b_loss - c_loss,
            "timing_effect": c_loss - d_loss,
        }
        total = a_loss - d_loss
        values = np.asarray((*effects.values(), total), dtype=np.float64)
        if not np.all(np.isfinite(values)) or total <= 0.0:
            raise FloatingPointError("decomposition effect or total is invalid")
        effect_sum = float(sum(effects.values()))
        closure_error = effect_sum - total
        closure_ok = bool(
            np.isclose(effect_sum, total, rtol=LOSS_RTOL, atol=LOSS_ATOL)
        )
        if not closure_ok:
            raise RuntimeError("A-to-B-to-C-to-D decomposition does not close")
        proportions = {
            name: value / total for name, value in effects.items()
        }
        if not np.all(np.isfinite(tuple(proportions.values()))):
            raise FloatingPointError("decomposition proportion is non-finite")
        maximum = max(effects.values())
        largest = [name for name, value in effects.items() if value == maximum]
        if len(largest) == 1:
            largest_component = largest[0]
            numerical_tie = False
        else:
            largest_component = "numerical_tie"
            numerical_tie = True
        if largest_component == "q5_only_effect":
            next_priority = "study_fired_not_fired_zero_one_st"
        elif largest_component == "thermal_effect":
            next_priority = "probe_direct_thermal_pf_plus_event_time_gradient"
        else:
            next_priority = "report_only"
        report.update(
            {
                "effects": {name: float(value) for name, value in effects.items()},
                "total": float(total),
                "proportions": {
                    name: float(value) for name, value in proportions.items()
                },
                "closure_error": float(closure_error),
                "closure_ok": closure_ok,
                "largest_component": largest_component,
                "largest_component_ties": largest if numerical_tie else [],
                "next_priority": next_priority,
                "verdict": "valid_fixed_order_decomposition",
            }
        )
    else:
        report.update(
            {
                "effects": None,
                "total": None,
                "proportions": None,
                "closure_error": None,
                "closure_ok": None,
                "largest_component": None,
                "largest_component_ties": [],
                "next_priority": None,
                "verdict": "inconclusive_skipped_common_events",
            }
        )

    _write_json(reports / "q5_q6_remaining_contribution.json", report)
    print(
        json.dumps(
            {
                "event": "complete",
                "decomposition_valid": decomposition_valid,
                "largest_component": report["largest_component"],
                "next_priority": report["next_priority"],
            }
        ),
        flush=True,
    )


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tesr",
        type=Path,
        default=Path("data/neper/ex2_full_5um/raster.tesr"),
    )
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, required=True)
    parser.add_argument("--partial-rollout", type=Path, required=True)
    parser.add_argument("--timing-contribution", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
