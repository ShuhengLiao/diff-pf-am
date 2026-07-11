"""Diagnose why the Yang2021 paper-hard forward produces many single-cell seeds.

The program runs one full hard-forward trajectory and measures four mechanisms
without changing its physics:

1. classical probability and the uncalibrated effective site prefactor;
2. candidate/event mass above and below the former 37 K cutoff;
3. same-step seeds that a radius-one conflict rule would remove;
4. an approximate post-processed legacy 7-cell occupancy lock.

The last two are explicitly counterfactual diagnostics evaluated on the Yang2021
trajectory.  They are not claimed to be independent forward simulations because
changing accepted nuclei would also change the subsequent phase field.
"""
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as np
import numpy as onp

from src.pf_sim import ex2_forward as ex2
from src.pf_sim.ex2_yang2021_diff_nucleation_repro import (
    DEFAULT_CONFIG,
    _adjacent_event_pairs,
    _build_ex2,
    initial_yang2021_carry,
    make_yang2021_advance,
    yang2021_nucleation_probability,
)
from src.pf_sim.nucleation import expand_seed_kernels, suppress_overlapping_seeds


DEFAULT_OUT_DIR = Path(
    "data/local_results/yang2021_diff_nucleation_repro/hard_nucleation_diagnostic"
)
DEFAULT_REFERENCE_REPORT = Path(
    "data/local_results/pf_sim_ex2_nucleus_kernel_r1_nsite1p25e12_full_7500_vtu500/"
    "reports/pf_sim_ex2_diff_nucleation_ipf_report.json"
)
UNDERCOOLING_EDGES = onp.arange(0.0, 1201.0, 5.0, dtype=onp.float32)
Q_EDGES = onp.linspace(0.0, 1.0, 101, dtype=onp.float32)
RATE_SCALES = onp.asarray([0.05, 0.1, 0.2, 0.5, 1.0], dtype=onp.float32)


def _histogram(values, weights, edges):
    indices = np.searchsorted(edges, values, side="right") - 1
    valid = (indices >= 0) & (indices < edges.size - 1)
    return np.bincount(
        np.where(valid, indices, 0),
        weights=np.where(valid, weights, 0.0),
        length=edges.size - 1,
    )


def run_full_diagnostic(seed, config):
    poly, _, y0, get_T_step, rhs_with_T, nc_args, grid_shape = _build_ex2(
        "full", ex2.N_STEPS
    )
    power = ex2.P_ground_truth(np.arange(ex2.N_STEPS + 1) * ex2.DT)
    carry0 = initial_yang2021_carry(
        y0,
        get_T_step(0, power),
        seed=seed + 1,
        num_oris=y0.shape[1],
    )
    advance = make_yang2021_advance(
        get_T_step,
        rhs_with_T,
        power,
        ex2.DT,
        nc_args,
        y0.shape[1],
        grid_shape,
        mode="paper_hard",
        config=config,
    )

    cells = y0.shape[0]
    dT_edges = np.asarray(UNDERCOOLING_EDGES)
    q_edges = np.asarray(Q_EDGES)
    rate_scales = np.asarray(RATE_SCALES)
    state0 = (
        carry0,
        jax.random.PRNGKey(seed + 101),
        np.zeros((cells,), dtype=bool),
        np.zeros((cells,), dtype=bool),
        np.zeros((cells,), dtype=np.int32),
        np.zeros((cells,), dtype=y0.dtype),
        np.full((cells,), np.nan, dtype=y0.dtype),
        np.zeros((cells,), dtype=bool),
        np.zeros((dT_edges.size - 1,), dtype=y0.dtype),
        np.zeros((dT_edges.size - 1,), dtype=y0.dtype),
        np.zeros((dT_edges.size - 1,), dtype=y0.dtype),
        np.zeros((q_edges.size - 1,), dtype=y0.dtype),
        np.zeros((q_edges.size - 1,), dtype=y0.dtype),
        np.zeros((rate_scales.size,), dtype=y0.dtype),
    )

    def step(state, step_id):
        (
            carry,
            priority_key,
            liquid_any,
            candidate_any,
            candidate_steps,
            expected_events_per_cell,
            first_event_q,
            legacy_nucleus_any,
            candidate_dT_hist,
            expected_dT_hist,
            event_dT_hist,
            candidate_q_hist,
            event_q_hist,
            expected_by_rate_scale,
        ) = state
        carry_next, diagnostics = advance(carry, step_id)
        liquid_any_next = liquid_any | diagnostics.liquid
        candidate = diagnostics.candidate_hard
        event = diagnostics.event_hard
        probability = -np.expm1(-diagnostics.intensity_hard)
        undercooling = nc_args["Tl"] - carry_next.T_prev
        q = diagnostics.q

        priority_draw_key, priority_key = jax.random.split(priority_key)
        priority = jax.random.uniform(priority_draw_key, event.shape, dtype=y0.dtype)
        same_step_retained = suppress_overlapping_seeds(event, priority, grid_shape)
        legacy_seed = same_step_retained & (~legacy_nucleus_any)
        _, legacy_nucleus_step, _ = expand_seed_kernels(
            carry_next.eta,
            legacy_seed,
            diagnostics.seed_orientation,
            liquid_any_next,
            legacy_nucleus_any,
            grid_shape,
        )
        legacy_nucleus_any_next = legacy_nucleus_any | legacy_nucleus_step

        first = event & (carry.event_count == 0)
        first_event_q = np.where(first, q, first_event_q)
        candidate_weight = candidate.astype(y0.dtype)
        event_weight = event.astype(y0.dtype)
        expected_weight = candidate_weight * probability
        candidate_dT_hist = candidate_dT_hist + _histogram(
            undercooling, candidate_weight, dT_edges
        )
        expected_dT_hist = expected_dT_hist + _histogram(
            undercooling, expected_weight, dT_edges
        )
        event_dT_hist = event_dT_hist + _histogram(
            undercooling, event_weight, dT_edges
        )
        candidate_q_hist = candidate_q_hist + _histogram(q, candidate_weight, q_edges)
        event_q_hist = event_q_hist + _histogram(q, event_weight, q_edges)
        scaled_probability = -np.expm1(
            -rate_scales[:, None] * diagnostics.intensity_hard[None, :]
        )
        expected_by_rate_scale = expected_by_rate_scale + np.sum(
            scaled_probability * candidate_weight[None, :], axis=1
        )

        within_37 = candidate & (undercooling <= 37.0)
        event_within_37 = event & (undercooling <= 37.0)
        metrics = np.asarray([
            np.sum(candidate),
            np.sum(expected_weight),
            np.sum(event),
            np.sum(within_37),
            np.sum(within_37.astype(y0.dtype) * probability),
            np.sum(event_within_37),
            np.sum(same_step_retained),
            np.sum(legacy_seed),
            np.sum(legacy_nucleus_step & (~legacy_nucleus_any)),
            _adjacent_event_pairs(event, grid_shape),
            np.sum(diagnostics.strict_candidate_hard & (~diagnostics.adapted_candidate_hard)),
            np.sum(diagnostics.new_episode),
        ], dtype=np.float32)
        state_next = (
            carry_next,
            priority_key,
            liquid_any_next,
            candidate_any | candidate,
            candidate_steps + candidate.astype(np.int32),
            expected_events_per_cell + expected_weight,
            first_event_q,
            legacy_nucleus_any_next,
            candidate_dT_hist,
            expected_dT_hist,
            event_dT_hist,
            candidate_q_hist,
            event_q_hist,
            expected_by_rate_scale,
        )
        return state_next, metrics

    @jax.jit
    def run():
        return jax.lax.scan(
            step,
            state0,
            np.arange(ex2.N_STEPS, dtype=np.int32),
        )

    start = time.time()
    final_state, step_metrics = run()
    final_state[0].eta.block_until_ready()
    elapsed = time.time() - start
    return poly, y0, nc_args, jax.device_get(final_state), onp.asarray(step_metrics), elapsed


def _distribution_summary(values):
    values = onp.asarray(values)
    values = values[onp.isfinite(values)]
    if values.size == 0:
        return {"count": 0, "min": None, "max": None, "mean": None, "p50": None, "p95": None}
    return {
        "count": int(values.size),
        "min": float(values.min()),
        "max": float(values.max()),
        "mean": float(values.mean()),
        "p50": float(onp.quantile(values, 0.50)),
        "p95": float(onp.quantile(values, 0.95)),
    }


def analyze(nc_args, final_state, step_metrics, elapsed, seed, config):
    (
        carry,
        _,
        liquid_any,
        candidate_any,
        candidate_steps,
        expected_events_per_cell,
        first_event_q,
        legacy_nucleus_any,
        candidate_dT_hist,
        expected_dT_hist,
        event_dT_hist,
        candidate_q_hist,
        event_q_hist,
        expected_by_rate_scale,
    ) = final_state
    totals = step_metrics.sum(axis=0)
    event_cells = onp.asarray(carry.event_count) > 0
    event_temperature = onp.asarray(carry.first_event_temperature)[event_cells]
    event_undercooling = nc_args["Tl"] - event_temperature
    raw_events = int(round(float(totals[2])))
    within_37_events = int(round(float(totals[5])))
    same_step_retained = int(round(float(totals[6])))
    legacy_lock_retained = int(round(float(totals[7])))
    legacy_footprint = int(onp.asarray(legacy_nucleus_any).sum())
    expected_total = float(totals[1])
    expected_within_37 = float(totals[4])
    cycles_started = int(round(float(totals[11])))
    report = {
        "model": "Yang2021 paper_hard seed-count diagnostic",
        "device": str(jax.devices()[0]),
        "seed": int(seed),
        "grid_shape": [ex2.Nz, ex2.Ny, ex2.Nx],
        "n_steps": int(ex2.N_STEPS),
        "elapsed_seconds": float(elapsed),
        "config": config._asdict(),
        "raw_forward": {
            "candidate_cell_steps": int(round(float(totals[0]))),
            "unique_candidate_cells": int(onp.asarray(candidate_any).sum()),
            "expected_seed_events_sum_probability": expected_total,
            "actual_seed_events": raw_events,
            "actual_over_expected": float(raw_events / expected_total) if expected_total else None,
            "adjacent_simultaneous_pairs": int(round(float(totals[9]))),
            "solidification_cycles_started": cycles_started,
            "hard_seed_total": raw_events,
            "cycle_success_fraction": (
                float(raw_events / cycles_started) if cycles_started else None
            ),
            "cells_with_multiple_events": int(
                (onp.asarray(carry.event_count) > 1).sum()
            ),
            "second_events_after_remelt": int(
                onp.asarray(carry.second_event_after_remelt).sum()
            ),
        },
        "former_37K_cutoff_counterfactual_on_same_path": {
            "candidate_cell_steps_within_37K": int(round(float(totals[3]))),
            "expected_events_within_37K": expected_within_37,
            "expected_events_outside_37K": float(expected_total - expected_within_37),
            "expected_outside_fraction": float(
                (expected_total - expected_within_37) / expected_total
            ) if expected_total else None,
            "actual_events_within_37K": within_37_events,
            "actual_events_outside_37K": raw_events - within_37_events,
            "actual_outside_fraction": float(
                (raw_events - within_37_events) / raw_events
            ) if raw_events else None,
        },
        "neighborhood_counterfactual_on_same_path": {
            "raw_single_cell_events": raw_events,
            "same_step_radius1_conflict_retained": same_step_retained,
            "same_step_retention_fraction": float(same_step_retained / raw_events) if raw_events else None,
            "same_step_plus_historical_7cell_lock_seed_retained": legacy_lock_retained,
            "historical_lock_retention_fraction": float(legacy_lock_retained / raw_events) if raw_events else None,
            "approximate_7cell_nucleus_footprint_cells": legacy_footprint,
        },
        "effective_site_prefactor_sensitivity_on_same_candidate_path": [
            {
                "rate_scale": float(scale),
                "effective_N_atom": float(nc_args["N_atom"] * scale),
                "expected_events": float(expected),
            }
            for scale, expected in zip(RATE_SCALES, onp.asarray(expected_by_rate_scale))
        ],
        "event_undercooling_K": _distribution_summary(event_undercooling),
        "event_q": _distribution_summary(onp.asarray(first_event_q)[event_cells]),
        "first_event_step": _distribution_summary(
            onp.asarray(carry.first_event_step)[event_cells]
        ),
        "second_event_step": _distribution_summary(
            onp.asarray(carry.second_event_step)[onp.asarray(carry.event_count) > 1]
        ),
        "last_remelt_step": _distribution_summary(
            onp.asarray(carry.last_remelt_step)[onp.asarray(liquid_any)]
        ),
        "candidate_steps_per_candidate_cell": _distribution_summary(
            onp.asarray(candidate_steps)[onp.asarray(candidate_any)]
        ),
        "strict_false_candidate_cell_steps": int(round(float(totals[10]))),
        "notes": [
            "N_atom=1.25e12 is an inherited effective prefactor, not an IN718-calibrated volume density.",
            "The 37 K values are same-trajectory masks; rerunning with a cutoff would change eta and later candidates.",
            "The conflict/kernel counts are post-processed counterfactuals on the Yang trajectory, not independent forwards.",
        ],
    }
    arrays = {
        "step_metrics": step_metrics,
        "candidate_any": onp.asarray(candidate_any, dtype=onp.uint8),
        "candidate_steps": onp.asarray(candidate_steps, dtype=onp.int16),
        "expected_events_per_cell": onp.asarray(expected_events_per_cell, dtype=onp.float32),
        "event_count": onp.asarray(carry.event_count, dtype=onp.int16),
        "first_event_temperature": onp.asarray(carry.first_event_temperature, dtype=onp.float32),
        "first_event_q": onp.asarray(first_event_q, dtype=onp.float32),
        "first_event_step": onp.asarray(carry.first_event_step, dtype=onp.int32),
        "second_event_step": onp.asarray(carry.second_event_step, dtype=onp.int32),
        "last_remelt_step": onp.asarray(carry.last_remelt_step, dtype=onp.int32),
        "second_event_after_remelt": onp.asarray(
            carry.second_event_after_remelt, dtype=onp.uint8
        ),
        "current_threshold": onp.asarray(carry.current_threshold, dtype=onp.float32),
        "current_orientation": onp.asarray(carry.current_orientation, dtype=onp.int32),
        "liquid_any": onp.asarray(liquid_any, dtype=onp.uint8),
        "legacy_nucleus_any": onp.asarray(legacy_nucleus_any, dtype=onp.uint8),
        "undercooling_edges": UNDERCOOLING_EDGES,
        "candidate_undercooling_hist": onp.asarray(candidate_dT_hist),
        "expected_undercooling_hist": onp.asarray(expected_dT_hist),
        "event_undercooling_hist": onp.asarray(event_dT_hist),
        "q_edges": Q_EDGES,
        "candidate_q_hist": onp.asarray(candidate_q_hist),
        "event_q_hist": onp.asarray(event_q_hist),
        "rate_scales": RATE_SCALES,
        "expected_by_rate_scale": onp.asarray(expected_by_rate_scale),
    }
    return report, arrays


def add_reference_comparison(report, reference_path):
    if not reference_path.exists():
        report["existing_kernel_reference"] = {
            "available": False,
            "path": str(reference_path),
        }
        return
    with reference_path.open("r", encoding="utf-8") as stream:
        reference = json.load(stream)
    final_stage = reference["stages"][-1]
    reference_seeds = int(final_stage["seed_count"])
    reference_nucleus = int(final_stage["nucleus_count"])
    yang_seeds = int(report["raw_forward"]["actual_seed_events"])
    same_path_scale = reference_seeds / report["raw_forward"]["expected_seed_events_sum_probability"]
    report["existing_kernel_reference"] = {
        "available": True,
        "path": str(reference_path),
        "reference_seed_centers": reference_seeds,
        "reference_7cell_nucleus_cells": reference_nucleus,
        "yang_single_cell_seed_and_nucleus_cells": yang_seeds,
        "yang_to_reference_seed_center_ratio": float(yang_seeds / reference_seeds),
        "yang_to_reference_affected_cell_ratio": float(yang_seeds / reference_nucleus),
        "same_path_rate_scale_matching_reference_seed_centers": float(same_path_scale),
        "interpretation": (
            "Every Yang nucleus cell is also plotted as a seed center. The reference has far fewer "
            "black seed-center markers because each accepted center expands to a 7-cell nucleus."
        ),
    }
    report["causal_ranking"] = [
        {
            "cause": "long candidate exposure plus removal of the 37 K window",
            "evidence": (
                f"{report['former_37K_cutoff_counterfactual_on_same_path']['actual_outside_fraction']:.1%} "
                "of events occur above 37 K undercooling"
            ),
        },
        {
            "cause": "single-cell nucleus changes marker semantics and removes historical neighborhood occupancy",
            "evidence": (
                f"Yang has {yang_seeds / reference_seeds:.2f}x the seed centers but only "
                f"{yang_seeds / reference_nucleus:.2f}x the affected cells of the existing 7-cell run"
            ),
        },
        {
            "cause": "uncalibrated effective site prefactor",
            "evidence": (
                f"on the recorded candidate path, rate_scale about {same_path_scale:.3f} "
                "matches the existing seed-center count"
            ),
        },
        {
            "cause": "same-step conflict suppression",
            "evidence": (
                f"would retain {report['neighborhood_counterfactual_on_same_path']['same_step_retention_fraction']:.1%}; "
                "therefore it is a minor contributor"
            ),
        },
    ]


def render(report, arrays, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dT_curve = onp.linspace(0.1, 1200.0, 1600, dtype=onp.float32)
    nc_args = ex2.make_nucleation_args()
    probability, _ = yang2021_nucleation_probability(
        np.asarray(nc_args["Tl"] - dT_curve), nc_args, DEFAULT_CONFIG
    )
    probability = onp.asarray(probability)
    step_metrics = arrays["step_metrics"]
    steps = onp.arange(1, step_metrics.shape[0] + 1)
    dT_centers = 0.5 * (
        arrays["undercooling_edges"][:-1] + arrays["undercooling_edges"][1:]
    )

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5))
    ax = axes[0, 0]
    ax.plot(dT_curve, probability, color="#1f77b4", lw=1.8)
    ax.axvline(37.0, color="#d62728", ls="--", lw=1.2, label="former 37 K cutoff")
    peak = int(onp.argmax(probability))
    ax.plot(dT_curve[peak], probability[peak], "o", color="#1f77b4", ms=4)
    ax.annotate(
        f"peak p={probability[peak]:.4f} at {dT_curve[peak]:.1f} K",
        (dT_curve[peak], probability[peak]), xytext=(80, 0.0025),
        arrowprops={"arrowstyle": "->", "lw": 0.8}, fontsize=9,
    )
    ax.set_xlabel("undercooling (K)")
    ax.set_ylabel("probability per candidate cell-step")
    ax.set_yscale("log")
    ax.set_ylim(1e-12, max(float(probability.max()) * 1.5, 1e-6))
    ax.set_xlim(0, 1200)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    ax = axes[0, 1]
    line_candidate, = ax.plot(steps, step_metrics[:, 0], label="candidate cells", lw=1.1)
    ax.set_xlabel("time step")
    ax.set_ylabel("candidate cells per step")
    ax_seed = ax.twinx()
    line_seed, = ax_seed.plot(
        steps, step_metrics[:, 2], label="actual seeds", lw=1.1, color="#ff7f0e"
    )
    line_conflict, = ax_seed.plot(
        steps, step_metrics[:, 6], label="same-step conflict retained", lw=1.1, color="#2ca02c"
    )
    ax_seed.set_ylabel("seed cells per step")
    ax.grid(alpha=0.25)
    ax.legend(
        [line_candidate, line_seed, line_conflict],
        [line.get_label() for line in (line_candidate, line_seed, line_conflict)],
        frameon=False,
        fontsize=9,
    )

    ax = axes[1, 0]
    width = onp.diff(arrays["undercooling_edges"])
    ax.bar(
        dT_centers,
        arrays["event_undercooling_hist"],
        width=width,
        alpha=0.65,
        label="actual seeds",
    )
    ax.plot(
        dT_centers,
        arrays["expected_undercooling_hist"],
        color="#d62728",
        lw=1.5,
        label="sum of probabilities",
    )
    ax.axvline(37.0, color="black", ls="--", lw=1.0)
    ax.set_xlabel("undercooling (K)")
    ax.set_ylabel("events per 5 K bin")
    ax.set_xlim(0, 1200)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=9)

    ax = axes[1, 1]
    raw = report["raw_forward"]["actual_seed_events"]
    within = report["former_37K_cutoff_counterfactual_on_same_path"]["actual_events_within_37K"]
    conflict = report["neighborhood_counterfactual_on_same_path"]["same_step_radius1_conflict_retained"]
    locked = report["neighborhood_counterfactual_on_same_path"]["same_step_plus_historical_7cell_lock_seed_retained"]
    labels = ["Yang\nraw", "within\n37 K", "conflict\nkept", "7-cell lock\nkept"]
    values = [raw, within, conflict, locked]
    colors = ["#d62728", "#ff9896", "#9ecae1", "#3182bd"]
    reference = report.get("existing_kernel_reference", {})
    if reference.get("available"):
        labels.extend(["existing\nseed centers", "existing\nnucleus cells"])
        values.extend([
            reference["reference_seed_centers"],
            reference["reference_7cell_nucleus_cells"],
        ])
        colors.extend(["#74c476", "#238b45"])
    bars = ax.bar(labels, values, color=colors)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:,}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("cell count")
    ax.grid(axis="y", alpha=0.25)
    ax.tick_params(axis="x", labelsize=8)

    fig.suptitle("Yang2021 paper-hard nucleation count diagnostic", fontsize=14)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96), h_pad=2.2, w_pad=2.0)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reference-report", type=Path, default=DEFAULT_REFERENCE_REPORT)
    parser.add_argument("--overwrite", action="store_true")
    ns = parser.parse_args()
    report_dir = ns.out_dir / "reports"
    numpy_dir = ns.out_dir / "numpy"
    figure_dir = ns.out_dir / "figures"
    report_dir.mkdir(parents=True, exist_ok=True)
    numpy_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "yang2021_hard_nucleation_diagnostic.json"
    numpy_path = numpy_dir / "yang2021_hard_nucleation_diagnostic.npz"
    figure_path = figure_dir / "yang2021_hard_nucleation_diagnostic.png"
    if not ns.overwrite:
        existing = [str(path) for path in (report_path, numpy_path, figure_path) if path.exists()]
        if existing:
            raise FileExistsError("refusing to overwrite: " + ", ".join(existing))

    config = DEFAULT_CONFIG
    _, _, nc_args, final_state, step_metrics, elapsed = run_full_diagnostic(ns.seed, config)
    report, arrays = analyze(nc_args, final_state, step_metrics, elapsed, ns.seed, config)
    add_reference_comparison(report, ns.reference_report)
    with report_path.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    onp.savez_compressed(numpy_path, **arrays)
    render(report, arrays, figure_path)
    print(json.dumps(report, indent=2), flush=True)
    print(f"saved {report_path}", flush=True)
    print(f"saved {numpy_path}", flush=True)
    print(f"saved {figure_path}", flush=True)


if __name__ == "__main__":
    main()
