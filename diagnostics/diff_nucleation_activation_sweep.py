"""Compare sigmoid and compact hazard activations on a full nucleation run."""
import argparse
import json
import os
import time

import jax
import jax.numpy as np
import numpy as onp
import optax

from src.pf_sim.diff_nucleation import (
    DiffNucleationConfig,
    expand_soft_nuclei,
    initial_diff_nucleation_carry,
    make_diff_nucleation_advance,
)
from src.pf_sim.ex2_forward import DT, N_STEPS, P_ground_truth, build_ex2_forward


SEED = 17
CONFIGS = {
    "sigmoid_width_0p01": DiffNucleationConfig(
        hazard_activation="sigmoid",
        hazard_width=0.01,
    ),
    "compact_width_0p02": DiffNucleationConfig(
        hazard_activation="compact",
        hazard_width=0.02,
    ),
    "compact_width_0p03": DiffNucleationConfig(
        hazard_activation="compact",
        hazard_width=0.03,
    ),
    "compact_width_0p04": DiffNucleationConfig(
        hazard_activation="compact",
        hazard_width=0.04,
    ),
}


def different_power_schedule(t_grid):
    fraction = t_grid / t_grid[-1]
    ramp = 125.0 + (fraction - 0.20) * (160.0 / 0.35)
    late = 155.0 + 25.0 * np.sin(8.0 * np.pi * (fraction - 0.55) / 0.45)
    return np.where(fraction < 0.20, 125.0, np.where(fraction < 0.55, ramp, late))


def config_dict(config):
    return {
        name: value if isinstance(value, str) else float(value)
        for name, value in zip(config._fields, config)
    }


def run_forward(forward, power, config):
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
    state0 = (
        carry0,
        np.zeros((cells,), dtype=bool),
        np.zeros((cells,), dtype=bool),
        np.zeros((cells,), dtype=forward.y0.dtype),
        np.zeros((cells,), dtype=forward.y0.dtype),
        np.full((cells,), -1, dtype=np.int32),
        np.zeros_like(forward.y0),
    )

    def step(state, step_id):
        (carry, physical_any, candidate_any, event_accumulated,
         seed_accumulated, hard_orientation, soft_orientation_mass) = state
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
        undercooling = forward.nc_args["Tl"] - carry_next.T_prev
        physical_candidate = (
            (carry_next.T_prev < carry.T_prev)
            & (undercooling > 0.0)
            & (undercooling <= forward.nc_args["max_undercooling"])
            & carry_next.melted_hard
        )
        hard_orientation_step = np.argmax(diagnostics.eta_hard, axis=1).astype(np.int32)
        next_state = (
            carry_next,
            physical_any | physical_candidate,
            candidate_any | diagnostics.candidate_hard,
            event_accumulated + soft_event,
            seed_accumulated + diagnostics.seed_soft,
            np.where(diagnostics.nucleus_hard, hard_orientation_step, hard_orientation),
            soft_orientation_mass
            + diagnostics.nucleus_soft[:, None] * soft_orientation,
        )
        metrics = np.stack((
            soft_event.sum(),
            diagnostics.seed_soft.sum(),
            diagnostics.seed_hard.sum(),
            diagnostics.nucleus_hard.sum(),
        ))
        return next_state, metrics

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
    (carry, physical_any, candidate_any, event_accumulated,
     seed_accumulated, hard_orientation, soft_orientation_mass) = jax.device_get(final_state)
    hard_seed = onp.asarray(carry.seed_any_hard)
    hard_nucleus = onp.asarray(carry.nucleus_any_hard)
    hard_activated = onp.asarray(carry.activation_hard_prev)
    physical_any = onp.asarray(physical_any)
    candidate_any = onp.asarray(candidate_any)
    event_accumulated = onp.asarray(event_accumulated)
    seed_accumulated = onp.asarray(seed_accumulated)
    hard_orientation = onp.asarray(hard_orientation)
    soft_orientation_mass = onp.asarray(soft_orientation_mass)
    occupancy = onp.asarray(carry.nucleus_occupancy_soft)
    total_orientation_mass = soft_orientation_mass.sum(axis=1)
    covered = total_orientation_mass > 1e-6
    soft_winner = soft_orientation_mass.argmax(axis=1)
    orientation_mismatch = hard_nucleus & covered & (soft_winner != hard_orientation)
    masks = {
        "hard_seed": hard_seed,
        "hard_conflict_loser": hard_activated & (~hard_seed),
        "hard_candidate_but_threshold_not_crossed": candidate_any & (~hard_activated),
        "physically_eligible_but_blocked": physical_any & (~candidate_any),
        "never_physically_eligible": ~physical_any,
    }
    totals = onp.asarray(history).sum(axis=0)
    seed_mass_by_state = {
        name: float(seed_accumulated[mask].sum())
        for name, mask in masks.items()
    }
    outside_mass = float(seed_accumulated[~hard_seed].sum())
    return {
        "elapsed_seconds": elapsed,
        "hard_seed_count": int(hard_seed.sum()),
        "hard_nucleus_count": int(hard_nucleus.sum()),
        "soft_event_mass": float(totals[0]),
        "soft_seed_mass": float(totals[1]),
        "suppression_retention": float(totals[1] / totals[0]),
        "soft_seed_mass_at_hard_seed": float(seed_accumulated[hard_seed].sum()),
        "soft_seed_mass_outside_hard_seed": outside_mass,
        "outside_seed_mass_fraction": float(outside_mass / seed_accumulated.sum()),
        "seed_mass_by_final_hard_state": seed_mass_by_state,
        "soft_seed_cells_gt_1e8": int((seed_accumulated > 1e-8).sum()),
        "soft_occupancy_mass": float(occupancy.sum()),
        "occupancy_over_hard_nucleus": float(occupancy.sum() / hard_nucleus.sum()),
        "occupancy_outside_hard_fraction": float(
            occupancy[~hard_nucleus].sum() / occupancy.sum()
        ),
        "occupancy_mae": float(onp.abs(occupancy - hard_nucleus).mean()),
        "occupancy_rmse": float(onp.sqrt(onp.square(occupancy - hard_nucleus).mean())),
        "raw_orientation_winner_mismatch_percent": float(
            100.0 * orientation_mismatch.sum() / max((hard_nucleus & covered).sum(), 1)
        ),
    }


def run_gradient(forward, power, target_onehot):
    def loss_fn(schedule):
        eta = forward.simulate_diff_nucleation(schedule)
        return optax.softmax_cross_entropy(eta * 1e5, target_onehot).mean()

    start = time.time()
    loss, gradient = jax.jit(jax.value_and_grad(loss_fn))(power)
    gradient.block_until_ready()
    elapsed = time.time() - start
    gradient = onp.asarray(gradient)
    absolute = onp.abs(gradient)
    return {
        "elapsed_seconds": elapsed,
        "loss": float(loss),
        "all_finite": bool(onp.isfinite(gradient).all()),
        "nonzero_count": int((absolute > 0.0).sum()),
        "l1": float(absolute.sum()),
        "l2": float(onp.linalg.norm(gradient)),
        "linf": float(absolute.max()),
        "abs_p99": float(onp.quantile(absolute, 0.99)),
        "abs_p999": float(onp.quantile(absolute, 0.999)),
    }, gradient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    os.makedirs(os.path.join(args.out_dir, "reports"), exist_ok=True)
    t_grid = np.arange(N_STEPS + 1, dtype=np.float32) * DT
    power = different_power_schedule(t_grid)
    power_ground_truth = P_ground_truth(t_grid)
    baseline_forward = build_ex2_forward(
        scale="full",
        n_steps=N_STEPS,
        chunk=50,
        diff_nucleation_seed=SEED,
        diff_nucleation_config=CONFIGS["sigmoid_width_0p01"],
    )
    target_eta = baseline_forward.simulate_diff_nucleation(power_ground_truth)
    target_ids = np.argmax(target_eta, axis=1)
    target_ids.block_until_ready()
    target_onehot = jax.nn.one_hot(
        target_ids,
        baseline_forward.num_oris,
        dtype=baseline_forward.y0.dtype,
    )
    report = {
        "seed": SEED,
        "grid_shape": list(baseline_forward.grid_shape),
        "n_steps": N_STEPS,
        "schedule": "125 W hold, ramp to 285 W, then 155+/-25 W oscillation",
        "gradient_target": "hard orientation from the original ground-truth schedule",
        "cases": {},
    }
    baseline_gradient = None
    for name, config in CONFIGS.items():
        print(f"running {name}", flush=True)
        forward = build_ex2_forward(
            scale="full",
            n_steps=N_STEPS,
            chunk=50,
            diff_nucleation_seed=SEED,
            diff_nucleation_config=config,
        )
        forward_result = run_forward(forward, power, config)
        gradient_result, gradient = run_gradient(forward, power, target_onehot)
        if baseline_gradient is None:
            baseline_gradient = gradient
            cosine = 1.0
        else:
            cosine = float(
                onp.dot(baseline_gradient, gradient)
                / (onp.linalg.norm(baseline_gradient) * onp.linalg.norm(gradient))
            )
        gradient_result["cosine_with_sigmoid"] = cosine
        report["cases"][name] = {
            "config": config_dict(config),
            "forward": forward_result,
            "gradient": gradient_result,
        }
        print(json.dumps(report["cases"][name], indent=2), flush=True)
    report_path = os.path.join(args.out_dir, "reports", "activation_sweep.json")
    with open(report_path, "w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(f"saved {report_path}", flush=True)


if __name__ == "__main__":
    main()
