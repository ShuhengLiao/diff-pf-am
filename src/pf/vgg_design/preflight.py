"""Validate the VGG bridge and two complete loss gradients without updates."""

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as onp

from src.pf.shsh_design import config as problem_config
from src.pf.vgg_design import config, vgg_bridge


FINITE_DIFFERENCE_STEPS = (1.0e-2, 1.0e-3, 1.0e-4)
MAX_RELATIVE_ERROR = 0.05
EXPECTED_ROI = (3, 24, 0, 96)


def _select_microbatch(target_boundaries, device):
    probe = 0.2 + 0.6 * onp.asarray(
        target_boundaries,
        dtype=onp.float32,
    )
    attempts = []
    for microbatch in (4, 2, 1):
        vgg_bridge.configure(
            target_boundaries,
            device=device,
            microbatch=microbatch,
        )
        try:
            result = vgg_bridge.loss_and_grad_np(probe)
        except Exception as error:
            if not vgg_bridge.is_cuda_out_of_memory(error):
                raise
            attempts.append(
                {
                    "microbatch": microbatch,
                    "passed": False,
                    "reason": str(error),
                }
            )
            print(
                f"VGG microbatch {microbatch} OOM; retrying smaller batch",
                flush=True,
            )
            vgg_bridge.clear_runtime_cache()
            continue

        gradient = onp.asarray(result["gradient"])
        passed = bool(
            onp.isfinite(float(result["total"]))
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
                "VGG probe loss or gradient is nonfinite or zero"
            )
        return microbatch, attempts, result
    raise RuntimeError("VGG microbatch 1 also ran out of CUDA memory")


def _bridge_directional_derivative(target_boundaries):
    target = onp.asarray(target_boundaries, dtype=onp.float32)
    base = 0.2 + 0.6 * target
    random_state = onp.random.RandomState(0)
    direction = random_state.choice(
        onp.asarray((-1.0, 1.0), dtype=onp.float32),
        size=base.shape,
    ).astype(onp.float32)

    def loss_only(values):
        return vgg_bridge.vgg_loss_with_aux(values)[0]

    loss_value, gradient = jax.jit(jax.value_and_grad(loss_only))(
        jnp.asarray(base)
    )
    gradient.block_until_ready()
    gradient_host = onp.asarray(
        jax.device_get(gradient),
        dtype=onp.float64,
    )
    direction_host = direction.astype(onp.float64)
    ad_directional = float(
        onp.vdot(gradient_host, direction_host)
    )

    finite_difference = []
    relative_error = []
    plus_losses = []
    minus_losses = []
    for epsilon in FINITE_DIFFERENCE_STEPS:
        plus = vgg_bridge.components_np(
            base + epsilon * direction
        )
        minus = vgg_bridge.components_np(
            base - epsilon * direction
        )
        plus_loss = float(plus["total"])
        minus_loss = float(minus["total"])
        difference = (plus_loss - minus_loss) / (2.0 * epsilon)
        denominator = max(
            abs(difference),
            abs(ad_directional),
            1.0e-12,
        )
        plus_losses.append(plus_loss)
        minus_losses.append(minus_loss)
        finite_difference.append(difference)
        relative_error.append(
            abs(difference - ad_directional) / denominator
        )

    passed = bool(
        onp.isfinite(float(loss_value))
        and onp.all(onp.isfinite(gradient_host))
        and onp.any(gradient_host != 0.0)
        and onp.all(onp.isfinite(finite_difference))
        and min(relative_error) <= MAX_RELATIVE_ERROR
    )
    return {
        "loss": float(loss_value),
        "ad_directional_derivative": ad_directional,
        "finite_difference_steps": list(FINITE_DIFFERENCE_STEPS),
        "finite_difference_derivatives": finite_difference,
        "plus_losses": plus_losses,
        "minus_losses": minus_losses,
        "relative_errors": relative_error,
        "minimum_relative_error": min(relative_error),
        "maximum_allowed_relative_error": MAX_RELATIVE_ERROR,
        "gradient_norm_host_float64": float(
            onp.linalg.norm(gradient_host)
        ),
        "passed": passed,
    }


def _gradient_leaf_summaries(gradients):
    summaries = []
    for index, value in enumerate(jax.tree_util.tree_leaves(gradients)):
        array = onp.asarray(
            jax.device_get(value),
            dtype=onp.float64,
        )
        summaries.append(
            {
                "index": index,
                "shape": list(array.shape),
                "finite": bool(onp.all(onp.isfinite(array))),
                "nonzero": bool(onp.any(array != 0.0)),
                "l2_norm_float64": float(onp.linalg.norm(array)),
                "maximum_absolute_value": float(
                    onp.max(onp.abs(array))
                ),
            }
        )
    return summaries


def _full_chain_loss_and_gradient(name, candidate_problem, roi):
    from src.pf.shsh_design.problem import initialize_mlp, mlp_power
    from src.pf.vgg_design.experiment import (
        host_tree_l2_norm,
        make_loss_function,
        tree_is_finite,
    )

    parameters = initialize_mlp(jax.random.PRNGKey(0))
    loss_function = make_loss_function(candidate_problem, roi)
    value_and_gradient = jax.jit(
        jax.value_and_grad(
            loss_function,
            argnums=0,
            has_aux=True,
        )
    )
    start = time.time()
    (loss_and_aux, gradients) = value_and_gradient(
        parameters,
        jnp.asarray(config.BETA_LEVELS[0], dtype=jnp.float32),
    )
    loss, (style, content) = loss_and_aux
    loss.block_until_ready()
    elapsed = time.time() - start
    leaves = _gradient_leaf_summaries(gradients)
    norm = host_tree_l2_norm(gradients)
    power = onp.asarray(
        jax.device_get(
            mlp_power(parameters, candidate_problem.time_grid)
        )
    )
    passed = bool(
        onp.isfinite(float(loss))
        and float(loss) != 0.0
        and onp.isfinite(norm)
        and norm != 0.0
        and tree_is_finite(gradients)
        and all(
            leaf["finite"] and leaf["nonzero"]
            for leaf in leaves
        )
    )
    result = {
        "name": name,
        "candidate_seed": candidate_problem.seed,
        "beta": config.BETA_LEVELS[0],
        "loss": float(loss),
        "style": float(style),
        "content": float(content),
        "gradient_norm_host_float64": norm,
        "gradient_leaves": leaves,
        "initial_power_minimum_watts": float(power.min()),
        "initial_power_maximum_watts": float(power.max()),
        "elapsed_seconds": elapsed,
        "optimizer_update_executed": False,
        "passed": passed,
    }
    print(
        f"{name} full-chain loss={result['loss']:.6e} "
        f"|g|={norm:.6e} elapsed={elapsed:.1f}s "
        f"passed={passed}",
        flush=True,
    )
    return result


def run(output_directory, *, vgg_device="cuda"):
    from src.pf.shsh_design.problem import build_forward_problem
    from src.pf.vgg_design.experiment import (
        assert_output_available,
        prepare_target,
    )

    output = Path(output_directory)
    assert_output_available(output)
    target = prepare_target()
    target_boundaries = onp.asarray(target.hard_boundaries)

    selected_microbatch, attempts, probe = _select_microbatch(
        target_boundaries,
        vgg_device,
    )
    print(
        f"selected VGG microbatch={selected_microbatch}",
        flush=True,
    )

    output.mkdir(parents=True, exist_ok=True)
    report_directory = output / "reports"
    numpy_directory = output / "numpy"
    report_directory.mkdir()
    numpy_directory.mkdir()

    bridge = _bridge_directional_derivative(target_boundaries)
    print(
        "bridge relative errors="
        f"{bridge['relative_errors']} passed={bridge['passed']}",
        flush=True,
    )

    same = _full_chain_loss_and_gradient(
        "same_init",
        target.problem,
        target.roi,
    )
    jax.clear_caches()
    different_problem = build_forward_problem(2)
    different = _full_chain_loss_and_gradient(
        "different_init",
        different_problem,
        target.roi,
    )

    torch = sys.modules["torch"]
    report = {
        "experiment": "vgg_design_preflight",
        "optimizer_updates_executed": 0,
        "target_seed": 1,
        "candidate_seeds": [1, 2],
        "grid_nx_ny_nz": [
            problem_config.NX,
            problem_config.NY,
            problem_config.NZ,
        ],
        "num_steps": problem_config.NUM_STEPS,
        "roi_zx": list(target.roi),
        "expected_roi_zx": list(EXPECTED_ROI),
        "roi_matches_expected": tuple(target.roi) == EXPECTED_ROI,
        "native_boundary_shape": list(target_boundaries.shape),
        "expected_native_boundary_shape": [32, 43, 193],
        "boundary_shape_matches_expected": (
            target_boundaries.shape == (32, 43, 193)
        ),
        "vgg_microbatch_attempts": attempts,
        "selected_vgg_microbatch": selected_microbatch,
        "vgg_probe": {
            "loss": float(probe["total"]),
            "style": float(probe["style"]),
            "content": float(probe["content"]),
            "gradient_norm_host_float64": float(
                onp.linalg.norm(
                    onp.asarray(
                        probe["gradient"],
                        dtype=onp.float64,
                    )
                )
            ),
        },
        "bridge_directional_derivative": bridge,
        "full_chain": {
            "same_init": same,
            "different_init": different,
        },
        "vgg": vgg_bridge.metadata(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "jax": jax.__version__,
            "numpy": onp.__version__,
            "torch": torch.__version__,
            "torchvision": sys.modules["torchvision"].__version__,
            "jax_backend": jax.default_backend(),
            "jax_devices": [str(device) for device in jax.devices()],
            "cuda_visible_devices": os.environ.get(
                "CUDA_VISIBLE_DEVICES"
            ),
            "xla_python_client_preallocate": os.environ.get(
                "XLA_PYTHON_CLIENT_PREALLOCATE"
            ),
            "xla_python_client_mem_fraction": os.environ.get(
                "XLA_PYTHON_CLIENT_MEM_FRACTION"
            ),
            "tf_gpu_allocator": os.environ.get("TF_GPU_ALLOCATOR"),
        },
    }
    report["passed"] = bool(
        report["roi_matches_expected"]
        and report["boundary_shape_matches_expected"]
        and bridge["passed"]
        and same["passed"]
        and different["passed"]
    )

    with (report_directory / "preflight.json").open(
        "w",
        encoding="utf-8",
    ) as stream:
        json.dump(report, stream, indent=2)
    onp.savez_compressed(
        numpy_directory / "preflight.npz",
        finite_difference_steps=onp.asarray(
            bridge["finite_difference_steps"]
        ),
        finite_difference_derivatives=onp.asarray(
            bridge["finite_difference_derivatives"]
        ),
        relative_errors=onp.asarray(bridge["relative_errors"]),
        ad_directional_derivative=onp.asarray(
            bridge["ad_directional_derivative"]
        ),
        bridge_gradient_norm=onp.asarray(
            bridge["gradient_norm_host_float64"]
        ),
        same_loss=onp.asarray(same["loss"]),
        same_gradient_norm=onp.asarray(
            same["gradient_norm_host_float64"]
        ),
        same_leaf_gradient_norms=onp.asarray(
            [
                leaf["l2_norm_float64"]
                for leaf in same["gradient_leaves"]
            ]
        ),
        different_loss=onp.asarray(different["loss"]),
        different_gradient_norm=onp.asarray(
            different["gradient_norm_host_float64"]
        ),
        different_leaf_gradient_norms=onp.asarray(
            [
                leaf["l2_norm_float64"]
                for leaf in different["gradient_leaves"]
            ]
        ),
        roi_zx=onp.asarray(target.roi, dtype=onp.int64),
        native_boundary_shape=onp.asarray(
            target_boundaries.shape,
            dtype=onp.int64,
        ),
        selected_vgg_microbatch=onp.asarray(
            selected_microbatch,
            dtype=onp.int64,
        ),
    )
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--vgg-device", default="cuda")
    options = parser.parse_args()
    report = run(
        options.output_dir,
        vgg_device=options.vgg_device,
    )
    if not report["passed"]:
        raise SystemExit("VGG design preflight did not pass")


if __name__ == "__main__":
    main()
