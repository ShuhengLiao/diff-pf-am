"""Diagnose hard/soft seed, conflict, and orientation disagreement."""
import argparse
import json
import os
import time

import jax
import jax.numpy as np
import numpy as onp
from scipy.ndimage import distance_transform_cdt

from src.pf_sim.diff_nucleation import (
    DEFAULT_DIFF_NUCLEATION_CONFIG,
    expand_soft_nuclei,
    initial_diff_nucleation_carry,
    make_diff_nucleation_advance,
)
from src.pf_sim.ex2_forward import DT, N_STEPS, P_ground_truth, build_ex2_forward


def different_power_schedule(t_grid):
    fraction = t_grid / t_grid[-1]
    ramp = 125.0 + (fraction - 0.20) * (160.0 / 0.35)
    late = 155.0 + 25.0 * np.sin(8.0 * np.pi * (fraction - 0.55) / 0.45)
    return np.where(fraction < 0.20, 125.0, np.where(fraction < 0.55, ramp, late))


def _mass_by_mask(values, masks):
    total = float(values.sum())
    return {
        name: {
            "mass": float(values[mask].sum()),
            "fraction": float(values[mask].sum() / total) if total > 0.0 else 0.0,
            "cells_with_mass_gt_1e8": int((values[mask] > 1e-8).sum()),
        }
        for name, mask in masks.items()
    }


def _support_summary(values):
    positive = values[values > 0.0]
    order = onp.sort(positive)[::-1]
    cumulative = onp.cumsum(order)
    total = float(cumulative[-1]) if cumulative.size else 0.0
    result = {
        "total_mass": total,
        "positive_cells": int(positive.size),
        "threshold_counts": {
            str(threshold): int((values > threshold).sum())
            for threshold in (1e-8, 1e-6, 1e-4, 1e-2, 1e-1)
        },
    }
    for fraction in (0.01, 0.10):
        count = max(1, int(onp.ceil(fraction * order.size))) if order.size else 0
        result[f"mass_fraction_in_top_{int(100 * fraction)}pct_positive_cells"] = (
            float(cumulative[count - 1] / total) if total > 0.0 else 0.0
        )
    return result


def run(seed):
    config = DEFAULT_DIFF_NUCLEATION_CONFIG
    forward = build_ex2_forward(
        scale="full",
        n_steps=N_STEPS,
        chunk=50,
        diff_nucleation_seed=seed,
        diff_nucleation_config=config,
    )
    t_grid = np.arange(N_STEPS + 1, dtype=np.float32) * DT
    power = different_power_schedule(t_grid)
    carry0 = initial_diff_nucleation_carry(
        forward.y0,
        forward.get_T_step(0, power),
        forward.diff_nucleation_noise,
        forward.nc_args,
        config,
    )
    advance = make_diff_nucleation_advance(
        forward.get_T_step,
        forward.rhs_with_T,
        power,
        forward.dt,
        forward.nc_args,
        forward.num_oris,
        forward.grid_shape,
        forward.diff_nucleation_noise,
        config,
    )
    cells = forward.y0.shape[0]
    physical_candidate_any0 = np.zeros((cells,), dtype=bool)
    candidate_any0 = np.zeros((cells,), dtype=bool)
    event_accumulated0 = np.zeros((cells,), dtype=forward.y0.dtype)
    seed_accumulated0 = np.zeros((cells,), dtype=forward.y0.dtype)
    hard_seed_step0 = np.full((cells,), -1, dtype=np.int32)
    hard_nucleus_orientation0 = np.full((cells,), -1, dtype=np.int32)
    soft_orientation_mass0 = np.zeros_like(forward.y0)

    def step(state, step_id):
        (carry, physical_candidate_any, candidate_any, event_accumulated, seed_accumulated,
         hard_seed_step, hard_nucleus_orientation, soft_orientation_mass) = state
        carry_next, diagnostics = advance(carry, step_id)
        soft_event = np.maximum(
            carry_next.activation_soft_prev - carry.activation_soft_prev,
            0.0,
        )
        _, soft_orientation = expand_soft_nuclei(
            diagnostics.seed_soft,
            forward.diff_nucleation_noise.orientation_onehot,
            carry_next.melted_soft,
            carry.nucleus_occupancy_soft,
            forward.grid_shape,
            config,
        )
        hard_orientation = np.argmax(diagnostics.eta_hard, axis=1).astype(np.int32)
        undercooling = forward.nc_args["Tl"] - carry_next.T_prev
        physical_candidate = (
            (carry_next.T_prev < carry.T_prev)
            & (undercooling > 0.0)
            & (undercooling <= forward.nc_args["max_undercooling"])
            & carry_next.melted_hard
        )
        physical_candidate_any = physical_candidate_any | physical_candidate
        candidate_any = candidate_any | diagnostics.candidate_hard
        event_accumulated = event_accumulated + soft_event
        seed_accumulated = seed_accumulated + diagnostics.seed_soft
        hard_seed_step = np.where(
            diagnostics.seed_hard,
            step_id + 1,
            hard_seed_step,
        )
        hard_nucleus_orientation = np.where(
            diagnostics.nucleus_hard,
            hard_orientation,
            hard_nucleus_orientation,
        )
        soft_orientation_mass = (
            soft_orientation_mass
            + diagnostics.nucleus_soft[:, None] * soft_orientation
        )
        support_violation = np.sum(
            (diagnostics.seed_soft > 0.0) & (soft_event <= 0.0)
        )
        metrics = np.stack((
            soft_event.sum(),
            diagnostics.seed_soft.sum(),
            (soft_event * diagnostics.seed_hard).sum(),
            (diagnostics.seed_soft * diagnostics.seed_hard).sum(),
            diagnostics.seed_hard.sum(),
            diagnostics.nucleus_hard.sum(),
            support_violation,
        ))
        next_state = (
            carry_next,
            physical_candidate_any,
            candidate_any,
            event_accumulated,
            seed_accumulated,
            hard_seed_step,
            hard_nucleus_orientation,
            soft_orientation_mass,
        )
        return next_state, metrics

    state0 = (
        carry0,
        physical_candidate_any0,
        candidate_any0,
        event_accumulated0,
        seed_accumulated0,
        hard_seed_step0,
        hard_nucleus_orientation0,
        soft_orientation_mass0,
    )
    start = time.time()
    final_state, history = jax.jit(
        lambda state: jax.lax.scan(
            step,
            state,
            np.arange(N_STEPS, dtype=np.int32),
        )
    )(state0)
    final_state[0].eta.block_until_ready()
    elapsed = time.time() - start
    return forward, power, final_state, onp.asarray(history), elapsed


def analyze(forward, power, final_state, history, elapsed, seed):
    (carry, physical_candidate_any, candidate_any, event_accumulated, seed_accumulated,
     hard_seed_step, hard_nucleus_orientation, soft_orientation_mass) = jax.device_get(final_state)
    physical_candidate_any = onp.asarray(physical_candidate_any)
    candidate_any = onp.asarray(candidate_any)
    event_accumulated = onp.asarray(event_accumulated)
    seed_accumulated = onp.asarray(seed_accumulated)
    hard_seed_step = onp.asarray(hard_seed_step)
    hard_nucleus_orientation = onp.asarray(hard_nucleus_orientation)
    soft_orientation_mass = onp.asarray(soft_orientation_mass)
    hard_seed = onp.asarray(carry.seed_any_hard)
    hard_nucleus = onp.asarray(carry.nucleus_any_hard)
    hard_activated = onp.asarray(carry.activation_hard_prev)

    seed_categories = {
        "hard_seed": hard_seed,
        "hard_conflict_loser": hard_activated & (~hard_seed),
        "hard_candidate_but_threshold_not_crossed": candidate_any & (~hard_activated),
        "physically_eligible_but_blocked_by_hard_nucleus": (
            physical_candidate_any & (~candidate_any)
        ),
        "never_physically_eligible_for_hard_event": ~physical_candidate_any,
    }
    grid_shape = tuple(forward.grid_shape)
    taxicab_distance = distance_transform_cdt(
        ~hard_seed.reshape(grid_shape),
        metric="taxicab",
    ).reshape(-1)
    distance_categories = {
        "distance_0_hard_seed": taxicab_distance == 0,
        "distance_1": taxicab_distance == 1,
        "distance_2_conflict_radius": taxicab_distance == 2,
        "distance_3_to_4": (taxicab_distance >= 3) & (taxicab_distance <= 4),
        "distance_gt_4": taxicab_distance > 4,
    }

    total_orientation_mass = soft_orientation_mass.sum(axis=1)
    covered = total_orientation_mass > 1e-6
    relative_orientation_mass = soft_orientation_mass / (
        total_orientation_mass[:, None] + 1e-12
    )
    soft_winner = soft_orientation_mass.argmax(axis=1).astype(onp.int16)
    active_orientation_count = (relative_orientation_mass >= 0.01).sum(axis=1)
    cell_index = onp.arange(hard_nucleus.size)
    hard_orientation_fraction = onp.zeros_like(total_orientation_mass)
    valid_hard_orientation = hard_nucleus_orientation >= 0
    hard_orientation_fraction[valid_hard_orientation] = relative_orientation_mass[
        cell_index[valid_hard_orientation],
        hard_nucleus_orientation[valid_hard_orientation],
    ]
    winner_matches = soft_winner == hard_nucleus_orientation
    hard_orientation_present = hard_orientation_fraction >= 0.01
    single = active_orientation_count == 1
    multiple = active_orientation_count > 1
    orientation_categories = {
        "no_soft_orientation_coverage": hard_nucleus & (~covered),
        "single_source_winner_matches": hard_nucleus & covered & single & winner_matches,
        "single_source_winner_mismatches": hard_nucleus & covered & single & (~winner_matches),
        "multiple_sources_winner_matches": hard_nucleus & covered & multiple & winner_matches,
        "multiple_sources_hard_present_but_loses": (
            hard_nucleus & covered & multiple & (~winner_matches) & hard_orientation_present
        ),
        "multiple_sources_hard_orientation_absent": (
            hard_nucleus & covered & multiple & (~winner_matches) & (~hard_orientation_present)
        ),
    }
    hard_nucleus_count = int(hard_nucleus.sum())
    orientation_summary = {
        name: {
            "cells": int(mask.sum()),
            "fraction_of_hard_nucleus": float(mask.sum() / hard_nucleus_count),
        }
        for name, mask in orientation_categories.items()
    }
    orientation_summary["overall_winner_mismatch"] = {
        "cells": int((hard_nucleus & covered & (~winner_matches)).sum()),
        "fraction_of_covered_hard_nucleus": float(
            (hard_nucleus & covered & (~winner_matches)).sum()
            / max((hard_nucleus & covered).sum(), 1)
        ),
    }

    totals = history.sum(axis=0)
    report = {
        "seed": seed,
        "grid_shape": list(forward.grid_shape),
        "n_steps": N_STEPS,
        "elapsed_seconds": elapsed,
        "config": {
            name: value if isinstance(value, str) else float(value)
            for name, value in zip(
                DEFAULT_DIFF_NUCLEATION_CONFIG._fields,
                DEFAULT_DIFF_NUCLEATION_CONFIG,
            )
        },
        "schedule": {
            "minimum_w": float(power.min()),
            "maximum_w": float(power.max()),
            "mean_w": float(power.mean()),
            "description": "125 W hold, ramp to 285 W, then 155+/-25 W oscillation",
        },
        "hard": {
            "seed_count": int(hard_seed.sum()),
            "nucleus_count": hard_nucleus_count,
            "activated_count": int(hard_activated.sum()),
            "candidate_ever_count": int(candidate_any.sum()),
            "physically_eligible_ever_count": int(physical_candidate_any.sum()),
            "conflict_loser_count": int(seed_categories["hard_conflict_loser"].sum()),
        },
        "soft_pipeline": {
            "event_mass": float(totals[0]),
            "seed_mass_after_suppression": float(totals[1]),
            "global_suppression_retention": float(totals[1] / totals[0]),
            "event_mass_at_same_step_hard_seed": float(totals[2]),
            "seed_mass_at_same_step_hard_seed": float(totals[3]),
            "hard_seed_count_from_steps": float(totals[4]),
            "hard_nucleus_count_from_steps": float(totals[5]),
            "support_creation_violations": int(totals[6]),
            "event_support": _support_summary(event_accumulated),
            "seed_support": _support_summary(seed_accumulated),
            "event_mass_by_final_hard_state": _mass_by_mask(
                event_accumulated,
                seed_categories,
            ),
            "seed_mass_by_final_hard_state": _mass_by_mask(
                seed_accumulated,
                seed_categories,
            ),
            "seed_mass_by_taxicab_distance_to_hard_seed": _mass_by_mask(
                seed_accumulated,
                distance_categories,
            ),
        },
        "orientation_winner": orientation_summary,
    }
    arrays = {
        "hard_seed": hard_seed.astype(onp.uint8),
        "hard_nucleus": hard_nucleus.astype(onp.uint8),
        "hard_seed_step": hard_seed_step,
        "soft_event_accumulated": event_accumulated,
        "soft_seed_accumulated": seed_accumulated,
        "hard_nucleus_orientation": hard_nucleus_orientation.astype(onp.int16),
        "soft_orientation_winner": soft_winner,
        "soft_orientation_active_count_1pct": active_orientation_count.astype(onp.uint8),
        "soft_orientation_total_mass": total_orientation_mass,
        "soft_hard_orientation_fraction": hard_orientation_fraction,
        "taxicab_distance_to_hard_seed": taxicab_distance.astype(onp.int16),
    }
    return report, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    os.makedirs(os.path.join(args.out_dir, "reports"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "numpy"), exist_ok=True)
    forward, power, final_state, history, elapsed = run(args.seed)
    report, arrays = analyze(forward, power, final_state, history, elapsed, args.seed)
    report_path = os.path.join(args.out_dir, "reports", "causal_diagnostic.json")
    arrays_path = os.path.join(args.out_dir, "numpy", "causal_diagnostic_maps.npz")
    with open(report_path, "w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    onp.savez_compressed(arrays_path, **arrays)
    print(json.dumps(report, indent=2), flush=True)
    print(f"saved {report_path}", flush=True)
    print(f"saved {arrays_path}", flush=True)


if __name__ == "__main__":
    main()
