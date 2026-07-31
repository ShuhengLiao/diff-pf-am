"""Validate the repaired boundary-image hybrid loss before a long design run."""

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as onp

from src.pf.shsh_design.descriptors_3d import PLANE_NAMES
from src.pf.shsh_design.problem import mlp_power
from src.pf.vgg_design import config, experiment
from src.pf.vgg_design import orthogonal_vgg_bridge as bridge
from src.pf.vgg_design.orthogonal_boundaries import PlaneBoundaries
from src.pf.vgg_design.orthogonal_experiment import (
    make_loss_function,
    prepare_target,
)
from src.pf.vgg_design.orthogonal_preflight import (
    FINITE_DIFFERENCE_STEPS,
    _directional_derivative,
    _gradient_summary,
    _plane_arrays,
    _render_candidate,
    _tree_vector,
)


IMAGE_GRADIENT_MAX_RELATIVE_L2 = 1.0e-6
IMAGE_GRADIENT_MIN_COSINE = 0.999999
RECOVERY_MIN_COSINE = 0.5
UPDATE_COUNT = 4


def _microbatch_candidates(requested):
    requested = int(requested)
    if requested < 1:
        raise ValueError("microbatch must be positive")
    return tuple(value for value in (4, 2, 1) if value <= requested)


def _select_microbatch(target, device, requested):
    probe = PlaneBoundaries(
        **{
            plane: 0.2 + 0.6 * onp.asarray(getattr(target, plane))
            for plane in PLANE_NAMES
        }
    )
    attempts = []
    for microbatch in _microbatch_candidates(requested):
        bridge.configure(
            target,
            device=device,
            microbatch=microbatch,
        )
        try:
            result = bridge.loss_and_grad_np(probe)
        except Exception as error:
            if not bridge.is_cuda_out_of_memory(error):
                raise
            attempts.append(
                {
                    "microbatch": microbatch,
                    "passed": False,
                    "reason": str(error),
                }
            )
            bridge.clear_runtime_cache()
            continue
        gradient = _tree_vector(result["gradients"])
        passed = bool(
            all(
                onp.isfinite(float(result[name]))
                for name in bridge.COMPONENT_NAMES
            )
            and onp.all(onp.isfinite(gradient))
            and onp.any(gradient != 0.0)
        )
        attempts.append(
            {
                "microbatch": microbatch,
                "passed": passed,
                "reason": None if passed else "nonfinite_or_zero_probe",
            }
        )
        if not passed:
            raise FloatingPointError(
                "hybrid image probe loss or gradient is nonfinite or zero"
            )
        return microbatch, attempts, result
    raise RuntimeError("hybrid VGG microbatch 1 also ran out of CUDA memory")


def _safe_cosine(left, right):
    denominator = onp.linalg.norm(left) * onp.linalg.norm(right)
    if denominator == 0.0:
        return 0.0
    return float(onp.vdot(left, right) / denominator)


def _image_gradient_comparison(target, candidate):
    direct = bridge.loss_and_grad_np(candidate)

    def loss_only(xz, yz, xy):
        return bridge.vgg_loss_with_aux(xz, yz, xy)[0]

    jax_loss, jax_gradients = jax.jit(
        jax.value_and_grad(loss_only, argnums=(0, 1, 2))
    )(*candidate)
    jax_loss.block_until_ready()
    direct_vector = _tree_vector(direct["gradients"])
    jax_vector = _tree_vector(jax_gradients)
    difference = jax_vector - direct_vector
    relative_l2 = float(
        onp.linalg.norm(difference)
        / max(onp.linalg.norm(direct_vector), onp.finfo(onp.float64).tiny)
    )
    custom_direct_cosine = _safe_cosine(jax_vector, direct_vector)
    recovery = onp.concatenate(
        [
            (
                onp.asarray(getattr(target, plane), dtype=onp.float64)
                - onp.asarray(getattr(candidate, plane), dtype=onp.float64)
            ).ravel()
            for plane in PLANE_NAMES
        ]
    )
    recovery_cosine = _safe_cosine(-jax_vector, recovery)
    plane_rows = {}
    for plane, direct_gradient, jax_gradient in zip(
        PLANE_NAMES,
        direct["gradients"],
        jax_gradients,
    ):
        direct_plane = onp.asarray(direct_gradient, dtype=onp.float64)
        jax_plane = onp.asarray(jax_gradient, dtype=onp.float64)
        plane_difference = jax_plane - direct_plane
        plane_rows[plane] = {
            "relative_l2_error": float(
                onp.linalg.norm(plane_difference)
                / max(
                    onp.linalg.norm(direct_plane),
                    onp.finfo(onp.float64).tiny,
                )
            ),
            "cosine": _safe_cosine(
                jax_plane.ravel(),
                direct_plane.ravel(),
            ),
            "maximum_absolute_error": float(
                onp.max(onp.abs(plane_difference))
            ),
        }
    passed = bool(
        onp.isfinite(float(jax_loss))
        and onp.all(onp.isfinite(jax_vector))
        and onp.any(jax_vector != 0.0)
        and abs(float(jax_loss) - float(direct["total"])) <= 1.0e-6
        and relative_l2 <= IMAGE_GRADIENT_MAX_RELATIVE_L2
        and custom_direct_cosine >= IMAGE_GRADIENT_MIN_COSINE
        and recovery_cosine >= RECOVERY_MIN_COSINE
    )
    return {
        "custom_vjp_loss": float(jax_loss),
        "direct_torch_loss": float(direct["total"]),
        "relative_l2_error": relative_l2,
        "cosine": custom_direct_cosine,
        "descent_target_recovery_cosine": recovery_cosine,
        "thresholds": {
            "maximum_relative_l2_error": IMAGE_GRADIENT_MAX_RELATIVE_L2,
            "minimum_custom_direct_cosine": IMAGE_GRADIENT_MIN_COSINE,
            "minimum_recovery_cosine": RECOVERY_MIN_COSINE,
        },
        "planes": plane_rows,
        "passed": passed,
    }, {
        "direct": direct_vector,
        "custom_vjp": jax_vector,
        "recovery": recovery,
    }


def _update_smoke(target, initial_parameters):
    optimizer = experiment.make_fixed_optimizer(
        config.HYBRID_ADAM_LEARNING_RATE
    )
    optimizer_state = optimizer.init(initial_parameters)
    parameters = initial_parameters
    loss_function = make_loss_function(
        target.problem,
        target.roi,
        target.slice_indices,
        "orthogonal",
    )
    value_and_gradient = jax.jit(
        jax.value_and_grad(
            loss_function,
            argnums=0,
            has_aux=True,
        )
    )
    evaluate_loss = jax.jit(loss_function)
    beta = jnp.asarray(config.BETA_LEVELS[-1], dtype=jnp.float32)
    rows = []
    for update_index in range(UPDATE_COUNT):
        start = time.time()
        (loss_and_aux, gradients) = value_and_gradient(parameters, beta)
        loss, component_aux = loss_and_aux
        loss.block_until_ready()
        gradient_summary = _gradient_summary(gradients)
        updates, optimizer_state = optimizer.update(
            gradients,
            optimizer_state,
            parameters,
        )
        update_norm = experiment.host_tree_l2_norm(updates)
        parameters = jax.tree_util.tree_map(
            lambda value, update: value + update,
            parameters,
            updates,
        )
        row = {
            "update": update_index + 1,
            "learning_rate": config.HYBRID_ADAM_LEARNING_RATE,
            "loss_before_update": float(loss),
            **{
                name: float(value)
                for name, value in zip(
                    bridge.COMPONENT_NAMES[1:],
                    component_aux[:-1],
                )
            },
            "gradient_l2_norm_float64": gradient_summary[
                "l2_norm_float64"
            ],
            "gradient_finite": gradient_summary["finite"],
            "gradient_nonzero": gradient_summary["nonzero"],
            "update_l2_norm_float64": update_norm,
            "elapsed_seconds": time.time() - start,
        }
        rows.append(row)
        print(
            f"hybrid smoke update={update_index + 1} "
            f"L={row['loss_before_update']:.6e} "
            f"|g|={row['gradient_l2_norm_float64']:.6e} "
            f"|du|={update_norm:.6e}",
            flush=True,
        )

    final_loss, final_aux = evaluate_loss(parameters, beta)
    final_loss.block_until_ready()
    final_components = {
        "total": float(final_loss),
        **{
            name: float(value)
            for name, value in zip(
                bridge.COMPONENT_NAMES[1:],
                final_aux[:-1],
            )
        },
    }
    initial_power = onp.asarray(
        mlp_power(initial_parameters, target.problem.time_grid)
    )
    final_power = onp.asarray(
        mlp_power(parameters, target.problem.time_grid)
    )
    losses = [row["loss_before_update"] for row in rows]
    passed = bool(
        all(
            row["gradient_finite"]
            and row["gradient_nonzero"]
            and onp.isfinite(row["update_l2_norm_float64"])
            and row["update_l2_norm_float64"] > 0.0
            for row in rows
        )
        and onp.isfinite(final_components["total"])
        and final_components["total"] < losses[0]
        and onp.any(final_power != initial_power)
    )
    return {
        "updates_executed": UPDATE_COUNT,
        "optimizer": "adam",
        "learning_rate": config.HYBRID_ADAM_LEARNING_RATE,
        "learning_rate_schedule": "fixed",
        "beta": float(beta),
        "initial_loss": losses[0],
        "minimum_pre_update_loss": min(losses),
        "final_loss": final_components["total"],
        "relative_final_change": (
            final_components["total"] / losses[0] - 1.0
        ),
        "final_components": final_components,
        "power_l2_change": float(
            onp.linalg.norm(
                final_power.astype(onp.float64)
                - initial_power.astype(onp.float64)
            )
        ),
        "loss_decreased": final_components["total"] < losses[0],
        "passed": passed,
    }, rows, initial_power, final_power


def _write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(output_directory, *, vgg_device="cuda", microbatch=4):
    output = Path(output_directory)
    experiment.assert_output_available(output)
    target = prepare_target()
    selected_microbatch, attempts, image_probe = _select_microbatch(
        target.hard_boundaries,
        vgg_device,
        microbatch,
    )

    directional = _directional_derivative(target.hard_boundaries)
    initial_parameters, _, _ = experiment.initialize_fixed_training_state(
        config.HYBRID_ADAM_LEARNING_RATE
    )
    _, initial_boundaries = _render_candidate(target, initial_parameters)
    image_comparison, image_vectors = _image_gradient_comparison(
        _plane_arrays(target.hard_boundaries),
        initial_boundaries,
    )
    update_result, update_rows, initial_power, final_power = _update_smoke(
        target,
        initial_parameters,
    )

    output.mkdir(parents=True)
    report_directory = output / "reports"
    numpy_directory = output / "numpy"
    report_directory.mkdir()
    numpy_directory.mkdir()
    torch = sys.modules["torch"]
    report = {
        "experiment": "orthogonal_boundary_hybrid_loss_smoke",
        "scope": "boundary_vgg_only_loss_with_full_phase_field_chain",
        "formal_optimization_executed": False,
        "optimizer_updates_executed": UPDATE_COUNT,
        "target_seed": 1,
        "candidate_seed": 1,
        "beta": config.BETA_LEVELS[-1],
        "slice_counts": {
            plane: len(getattr(target.slice_indices, plane))
            for plane in PLANE_NAMES
        },
        "microbatch_attempts": attempts,
        "selected_microbatch": selected_microbatch,
        "initial_image_probe": {
            **{
                name: float(image_probe[name])
                for name in bridge.COMPONENT_NAMES
            },
            "gradient_l2_norm_float64": float(
                onp.linalg.norm(_tree_vector(image_probe["gradients"]))
            ),
        },
        "custom_vjp_directional_derivative": directional,
        "image_gradient_comparison": image_comparison,
        "four_update_smoke": update_result,
        "vgg": bridge.metadata(),
        "environment": {
            "python": platform.python_version(),
            "jax": jax.__version__,
            "numpy": onp.__version__,
            "torch": torch.__version__,
            "torchvision": sys.modules["torchvision"].__version__,
            "jax_backend": jax.default_backend(),
            "jax_devices": [str(device) for device in jax.devices()],
            "vgg_device": vgg_device,
        },
    }
    report["passed"] = bool(
        directional["passed"]
        and image_comparison["passed"]
        and update_result["passed"]
    )
    with (report_directory / "hybrid_smoke.json").open(
        "w",
        encoding="utf-8",
    ) as stream:
        json.dump(report, stream, indent=2)
    _write_csv(report_directory / "update_history.csv", update_rows)
    onp.savez_compressed(
        numpy_directory / "image_gradient_comparison.npz",
        **image_vectors,
        finite_difference_steps=onp.asarray(
            FINITE_DIFFERENCE_STEPS,
            dtype=onp.float64,
        ),
        finite_difference_relative_errors=onp.asarray(
            directional["relative_errors"],
            dtype=onp.float64,
        ),
    )
    onp.savez_compressed(
        numpy_directory / "power.npz",
        time=onp.asarray(target.problem.time_grid),
        initial=initial_power,
        final=final_power,
    )
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--vgg-device", default="cuda")
    parser.add_argument(
        "--microbatch",
        type=int,
        default=config.DEFAULT_MICROBATCH,
    )
    options = parser.parse_args()
    report = run(
        options.output_dir,
        vgg_device=options.vgg_device,
        microbatch=options.microbatch,
    )
    if not report["passed"]:
        raise SystemExit("hybrid boundary VGG smoke did not pass")


if __name__ == "__main__":
    main()
