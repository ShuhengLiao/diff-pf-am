"""Run paired reduced dynamic validation for both Gaussian implantation paths."""
import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

import jax
import jax.numpy as np
import numpy as onp

from src.pf.gaussian_nucleation.bank import GaussianNucleationBank
from src.pf.gaussian_nucleation.config import (
    GaussianModelConfig,
    GaussianModelParameters,
)
from src.pf.gaussian_nucleation.solver import (
    make_gaussian_simulator,
    make_gaussian_stepper,
)


GRID_SHAPE = (7, 7, 7)
NUM_ORIENTATIONS = 3
HOLD_STEPS = 400
COOLING_STEPS = 60
HOLD_TEMPERATURE = 1650.0
FINAL_TEMPERATURE = 1590.0
FINITE_DIFFERENCE_K = 1.0


def _linear_index(z, y, x):
    return onp.ravel_multi_index((z, y, x), GRID_SHAPE)


def build_probe_bank(dtype=np.float32):
    sites = onp.asarray([
        _linear_index(3, 3, 2),
        _linear_index(3, 3, 3),
        _linear_index(3, 3, 4),
        _linear_index(1, 1, 1),
        _linear_index(1, 5, 5),
        _linear_index(5, 1, 5),
        _linear_index(5, 5, 1),
    ])
    thresholds = onp.asarray(
        [12.0, 12.0, 12.0, 6.0, 10.0, 16.0, 20.0],
        dtype=onp.float32,
    )
    orientations = onp.asarray([1, 2, 1, 2, 1, 2, 1], dtype=onp.int32)
    priorities = onp.asarray(
        [0.2, 0.9, 0.5, 0.1, 0.3, 0.7, 0.4],
        dtype=onp.float32,
    )
    cells = int(onp.prod(GRID_SHAPE))
    site_mask = onp.zeros((cells,), dtype=bool)
    threshold_noise = onp.zeros((cells,), dtype=onp.float32)
    orientation_draw = onp.zeros((cells,), dtype=onp.int32)
    priority_draw = onp.zeros((cells,), dtype=onp.float32)
    site_mask[sites] = True
    threshold_noise[sites] = (thresholds - 12.0) / 6.0
    orientation_draw[sites] = orientations
    priority_draw[sites] = priorities
    bank = GaussianNucleationBank(
        site_mask=np.asarray(site_mask),
        threshold_noise=np.asarray(threshold_noise, dtype=dtype),
        orientation_draw=np.asarray(orientation_draw),
        priority_draw=np.asarray(priority_draw, dtype=dtype),
    )
    metadata = {
        "linear_site_indices": sites.tolist(),
        "thresholds_K": thresholds.tolist(),
        "orientations": orientations.tolist(),
        "priorities": priorities.tolist(),
    }
    return bank, metadata


def build_schedule():
    hold = np.full(
        (HOLD_STEPS + 1,), HOLD_TEMPERATURE, dtype=np.float32
    )
    cooling = np.linspace(
        HOLD_TEMPERATURE,
        FINAL_TEMPERATURE,
        COOLING_STEPS + 1,
        dtype=np.float32,
    )[1:]
    schedule = np.concatenate((hold, cooling))
    cooling_mask = (
        np.arange(schedule.size) > HOLD_STEPS
    ).astype(np.float32)
    return schedule, cooling_mask


def _config_dict(config):
    return {
        "grid_shape": list(config.grid_shape),
        "spacing_mm": list(config.spacing),
        "dt_seconds": config.dt,
        "num_orientations": config.num_orientations,
        "material": config.material._asdict(),
        "nucleation": config.nucleation._asdict(),
        "anisotropy_epsilon": config.anisotropy_epsilon,
    }


def _run_trajectory(
    implantation,
    config,
    bank,
    initial_eta,
    schedule,
    parameters,
):
    initialize, step = make_gaussian_stepper(
        config, bank, implantation=implantation
    )
    cells = initial_eta.shape[0]

    def run():
        state0 = initialize(
            initial_eta, np.full((cells,), schedule[0])
        )

        def one(state, temperature):
            next_state, diagnostics = step(
                state,
                np.full((cells,), temperature),
                parameters,
            )
            site_count = np.maximum(np.sum(bank.site_mask), 1)
            reductions = np.stack((
                np.mean(diagnostics.q),
                np.min(diagnostics.q),
                np.max(diagnostics.q),
                np.sum(
                    diagnostics.q * bank.site_mask.astype(diagnostics.q.dtype)
                ) / site_count,
                np.sum(diagnostics.armed_hard),
                np.sum(diagnostics.event_hard),
                np.sum(diagnostics.event_soft),
                np.sum(diagnostics.seed_hard),
                np.sum(diagnostics.seed_soft),
                np.sum(diagnostics.nucleus_hard),
                np.sum(diagnostics.nucleus_soft),
                np.sum(diagnostics.captured_now),
                np.sum(diagnostics.truncated_seed_hard),
            ))
            return next_state, (reductions, diagnostics.event_hard)

        return jax.lax.scan(one, state0, schedule[1:])

    state, (reductions, event_masks) = jax.jit(run)()
    state.eta.block_until_ready()
    return state, onp.asarray(reductions), onp.asarray(event_masks)


def _gradient_metrics(
    implantation,
    config,
    bank,
    initial_eta,
    schedule,
    cooling_mask,
    parameters,
    target_index,
):
    cells = initial_eta.shape[0]

    def temperature_at_step(step, offset):
        value = schedule[step] + cooling_mask[step] * offset
        return np.full((cells,), value)

    simulate = make_gaussian_simulator(
        temperature_at_step,
        n_steps=schedule.size - 1,
        config=config,
        bank=bank,
        implantation=implantation,
        chunk=20,
    )
    weights = np.zeros_like(initial_eta).at[target_index, 1].set(1.0)

    def loss(offset):
        state = simulate(initial_eta, offset, parameters)
        return np.sum(state.eta * weights)

    value, gradient = jax.jit(jax.value_and_grad(loss))(
        np.asarray(0.0, dtype=np.float32)
    )
    step = np.asarray(FINITE_DIFFERENCE_K, dtype=np.float32)
    plus = loss(step)
    minus = loss(-step)
    finite_difference = (plus - minus) / (2.0 * step)
    values = (
        float(value),
        float(gradient),
        float(plus),
        float(minus),
        float(finite_difference),
    )
    return {
        "hard_forward_loss_at_zero": values[0],
        "st_gradient_per_K": values[1],
        "hard_loss_plus_step": values[2],
        "hard_loss_minus_step": values[3],
        "hard_crn_finite_difference_per_K": values[4],
        "finite_difference_step_K": FINITE_DIFFERENCE_K,
        "finite": bool(onp.all(onp.isfinite(values))),
        "sign_agreement": bool(
            values[1] != 0.0
            and values[4] != 0.0
            and onp.sign(values[1]) == onp.sign(values[4])
        ),
    }


def _variant_report(
    implantation,
    config,
    bank_metadata,
    schedule,
    reductions,
    state,
    gradient,
):
    window_temperature = onp.asarray(schedule[1:])
    window = (
        (window_temperature >= 1590.0)
        & (window_temperature <= 1609.0)
    )
    raw_events = float(reductions[:, 5].sum())
    hard_seeds = float(reductions[:, 7].sum())
    return {
        "implantation": implantation,
        "device": str(jax.devices()[0]),
        "config": _config_dict(config),
        "probe_bank": bank_metadata,
        "schedule": {
            "hold_temperature_K": HOLD_TEMPERATURE,
            "hold_steps": HOLD_STEPS,
            "cooling_steps": COOLING_STEPS,
            "final_temperature_K": FINAL_TEMPERATURE,
        },
        "raw_hard_events": raw_events,
        "hard_seeds": hard_seeds,
        "hard_conflict_losses": raw_events - hard_seeds,
        "soft_event_mass": float(reductions[:, 6].sum()),
        "soft_seed_mass": float(reductions[:, 8].sum()),
        "hard_nucleus_cells_written": float(reductions[:, 9].sum()),
        "soft_nucleus_mass": float(reductions[:, 10].sum()),
        "captured_sites": int(onp.asarray(state.hard.captured).sum()),
        "activated_sites": int(onp.asarray(state.hard.activated).sum()),
        "truncated_hard_seeds": float(reductions[:, 12].sum()),
        "q_window_1590_1609_K": {
            "sample_count": int(window.sum()),
            "mean_q": float(reductions[window, 0].mean()),
            "min_q": float(reductions[window, 1].min()),
            "max_q": float(reductions[window, 2].max()),
            "mean_site_q": float(reductions[window, 3].mean()),
        },
        "gradient": gradient,
    }


def _prepare_output(out_dir, overwrite):
    if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    for child in ("01_single_cell", "02_cube27"):
        (out_dir / child / "reports").mkdir(parents=True, exist_ok=True)
        (out_dir / child / "numpy").mkdir(parents=True, exist_ok=True)


def _configure_logging(log_path):
    logger = logging.getLogger("gaussian_reduced_validation")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(), logging.FileHandler(log_path)):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def run_validation(out_dir, overwrite=False):
    out_dir = Path(out_dir)
    _prepare_output(out_dir, overwrite)
    logger = _configure_logging(
        out_dir / "logs" / "reduced_validation.log"
    )
    config = GaussianModelConfig(
        grid_shape=GRID_SHAPE,
        spacing=(0.002, 0.002, 0.002),
        dt=2e-7,
        num_orientations=NUM_ORIENTATIONS,
    )
    parameters = GaussianModelParameters()
    bank, bank_metadata = build_probe_bank()
    schedule, cooling_mask = build_schedule()
    cells = int(onp.prod(GRID_SHAPE))
    initial_eta = jax.nn.one_hot(
        np.zeros((cells,), dtype=np.int32),
        NUM_ORIENTATIONS,
        dtype=np.float32,
    )
    target_index = bank_metadata["linear_site_indices"][-1]
    results = {}
    events_by_variant = {}
    for index, implantation in enumerate(("single_cell", "cube27"), start=1):
        logger.info("running %s trajectory", implantation)
        state, reductions, event_masks = _run_trajectory(
            implantation,
            config,
            bank,
            initial_eta,
            schedule,
            parameters,
        )
        logger.info("running %s gradient and hard CRN difference", implantation)
        gradient = _gradient_metrics(
            implantation,
            config,
            bank,
            initial_eta,
            schedule,
            cooling_mask,
            parameters,
            target_index,
        )
        report = _variant_report(
            implantation,
            config,
            bank_metadata,
            schedule,
            reductions,
            state,
            gradient,
        )
        child = (
            out_dir
            / f"{index:02d}_{implantation}"
        )
        with (child / "reports" / "report.json").open(
            "w", encoding="utf-8"
        ) as stream:
            json.dump(report, stream, indent=2)
        onp.savez_compressed(
            child / "numpy" / "trajectory.npz",
            temperature_K=onp.asarray(schedule[1:]),
            reductions=reductions,
            reduction_columns=onp.asarray([
                "q_mean",
                "q_min",
                "q_max",
                "q_site_mean",
                "armed_sites",
                "event_hard",
                "event_soft",
                "seed_hard",
                "seed_soft",
                "nucleus_hard",
                "nucleus_soft",
                "captured_now",
                "truncated_seed_hard",
            ]),
            raw_event_hard=event_masks.astype(onp.uint8),
            final_q=onp.asarray(np.sum(state.eta**2, axis=1)),
            final_orientation=onp.asarray(
                np.argmax(state.eta, axis=1), dtype=onp.int16
            ),
            activated=onp.asarray(state.hard.activated, dtype=onp.uint8),
            captured=onp.asarray(state.hard.captured, dtype=onp.uint8),
        )
        results[implantation] = report
        events_by_variant[implantation] = event_masks
        logger.info(
            "%s events=%g seeds=%g gradient=%g hard_fd=%g",
            implantation,
            report["raw_hard_events"],
            report["hard_seeds"],
            gradient["st_gradient_per_K"],
            gradient["hard_crn_finite_difference_per_K"],
        )

    event_sequences_equal = bool(onp.array_equal(
        events_by_variant["single_cell"],
        events_by_variant["cube27"],
    ))
    comparison = {
        "same_raw_event_count_by_step": event_sequences_equal,
        "single_cell": {
            "raw_hard_events": results["single_cell"]["raw_hard_events"],
            "hard_seeds": results["single_cell"]["hard_seeds"],
            "hard_conflict_losses": results["single_cell"][
                "hard_conflict_losses"
            ],
        },
        "cube27": {
            "raw_hard_events": results["cube27"]["raw_hard_events"],
            "hard_seeds": results["cube27"]["hard_seeds"],
            "hard_conflict_losses": results["cube27"][
                "hard_conflict_losses"
            ],
        },
        "both_gradients_finite": bool(
            results["single_cell"]["gradient"]["finite"]
            and results["cube27"]["gradient"]["finite"]
        ),
        "both_gradient_signs_match_hard_crn": bool(
            results["single_cell"]["gradient"]["sign_agreement"]
            and results["cube27"]["gradient"]["sign_agreement"]
        ),
    }
    with (out_dir / "comparison.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(comparison, stream, indent=2)
    logger.info("saved validation collection to %s", out_dir)
    return out_dir, results, comparison


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    arguments = parser.parse_args()
    out_dir = arguments.out_dir
    if out_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path(
            f"data/local_results/{timestamp}_gaussian_nucleation_reduced"
        )
    run_validation(out_dir, overwrite=arguments.overwrite)
    print(out_dir)


if __name__ == "__main__":
    main()
