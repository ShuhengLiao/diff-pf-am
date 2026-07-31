"""Validate the three-plane VGG bridge and selected-slice design gradient."""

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
from src.pf.shsh_design.descriptors_3d import PLANE_NAMES
from src.pf.shsh_design.optimize import load_checkpoint
from src.pf.shsh_design.problem import initialize_mlp, mlp_power
from src.pf.vgg_design import config, experiment
from src.pf.vgg_design import orthogonal_vgg_bridge as bridge
from src.pf.vgg_design.orthogonal_boundaries import (
    PlaneBoundaries,
    expected_boundary_shapes,
    hard_orthogonal_boundaries,
    selected_slice_indices,
    soft_orthogonal_boundaries,
)
from src.pf.vgg_design.orthogonal_experiment import (
    PreparedOrthogonalTarget,
    make_loss_function,
    prepare_target,
)


FINITE_DIFFERENCE_STEPS = (1.0e-2, 1.0e-3, 1.0e-4)
MAX_RELATIVE_ERROR = 0.05
EXPECTED_ROI = (3, 24, 0, 96)


def _plane_arrays(values):
    return PlaneBoundaries(
        **{
            plane: onp.asarray(getattr(values, plane), dtype=onp.float32)
            for plane in PLANE_NAMES
        }
    )


def _tree_vector(tree):
    return onp.concatenate(
        [
            onp.asarray(jax.device_get(value), dtype=onp.float64).ravel()
            for value in jax.tree_util.tree_leaves(tree)
        ]
    )


def _gradient_summary(gradients):
    leaves = []
    for index, value in enumerate(jax.tree_util.tree_leaves(gradients)):
        array = onp.asarray(jax.device_get(value), dtype=onp.float64)
        leaves.append(
            {
                "index": index,
                "shape": list(array.shape),
                "finite": bool(onp.all(onp.isfinite(array))),
                "nonzero": bool(onp.any(array != 0.0)),
                "l2_norm_float64": float(onp.linalg.norm(array)),
                "maximum_absolute_value": float(onp.max(onp.abs(array))),
            }
        )
    vector = _tree_vector(gradients)
    return {
        "leaves": leaves,
        "finite": bool(onp.all(onp.isfinite(vector))),
        "nonzero": bool(onp.any(vector != 0.0)),
        "l2_norm_float64": float(onp.linalg.norm(vector)),
    }


def _select_microbatch(target):
    probe = PlaneBoundaries(
        **{
            plane: 0.2 + 0.6 * onp.asarray(getattr(target, plane))
            for plane in PLANE_NAMES
        }
    )
    attempts = []
    for microbatch in (4, 2, 1):
        bridge.configure(
            target,
            device="cuda",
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
        gradients = _tree_vector(result["gradients"])
        passed = bool(
            onp.isfinite(float(result["total"]))
            and onp.all(onp.isfinite(gradients))
            and onp.any(gradients != 0.0)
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
                "orthogonal VGG probe loss or gradient is nonfinite or zero"
            )
        return microbatch, attempts, result
    raise RuntimeError("orthogonal VGG microbatch 1 also ran out of CUDA memory")


def _directional_derivative(target):
    target_host = _plane_arrays(target)
    base = PlaneBoundaries(
        **{
            plane: 0.2 + 0.6 * getattr(target_host, plane)
            for plane in PLANE_NAMES
        }
    )

    def loss_only(xz, yz, xy):
        return bridge.vgg_loss_with_aux(xz, yz, xy)[0]

    loss_value, gradients = jax.jit(
        jax.value_and_grad(loss_only, argnums=(0, 1, 2))
    )(*base)
    loss_value.block_until_ready()
    gradient_vector = _tree_vector(gradients)
    gradient_norm = onp.linalg.norm(gradient_vector)
    direction = PlaneBoundaries(
        **{
            plane: (
                onp.asarray(gradient, dtype=onp.float64) / gradient_norm
            ).astype(onp.float32)
            for plane, gradient in zip(PLANE_NAMES, gradients)
        }
    )
    direction_vector = _tree_vector(direction)
    ad_directional = float(onp.vdot(gradient_vector, direction_vector))

    finite_difference = []
    relative_errors = []
    plus_losses = []
    minus_losses = []
    for epsilon in FINITE_DIFFERENCE_STEPS:
        plus = PlaneBoundaries(
            **{
                plane: (
                    getattr(base, plane)
                    + epsilon * getattr(direction, plane)
                )
                for plane in PLANE_NAMES
            }
        )
        minus = PlaneBoundaries(
            **{
                plane: (
                    getattr(base, plane)
                    - epsilon * getattr(direction, plane)
                )
                for plane in PLANE_NAMES
            }
        )
        plus_loss = float(bridge.components_np(plus)["total"])
        minus_loss = float(bridge.components_np(minus)["total"])
        finite_difference_value = (
            plus_loss - minus_loss
        ) / (2.0 * epsilon)
        denominator = max(
            abs(finite_difference_value),
            abs(ad_directional),
            1.0e-12,
        )
        plus_losses.append(plus_loss)
        minus_losses.append(minus_loss)
        finite_difference.append(finite_difference_value)
        relative_errors.append(
            abs(finite_difference_value - ad_directional) / denominator
        )
    passed = bool(
        onp.isfinite(float(loss_value))
        and onp.all(onp.isfinite(gradient_vector))
        and onp.any(gradient_vector != 0.0)
        and onp.all(onp.isfinite(finite_difference))
        and min(relative_errors) <= MAX_RELATIVE_ERROR
    )
    return {
        "loss": float(loss_value),
        "ad_directional_derivative": ad_directional,
        "finite_difference_steps": list(FINITE_DIFFERENCE_STEPS),
        "finite_difference_derivatives": finite_difference,
        "plus_losses": plus_losses,
        "minus_losses": minus_losses,
        "relative_errors": relative_errors,
        "minimum_relative_error": min(relative_errors),
        "maximum_allowed_relative_error": MAX_RELATIVE_ERROR,
        "gradient_norm_host_float64": float(
            gradient_norm
        ),
        "direction": "normalized_custom_vjp_gradient",
        "direction_nonzero_fraction": float(
            onp.mean(direction_vector != 0.0)
        ),
        "passed": passed,
    }


def _target_with_indices(prepared, indices):
    hard = jax.jit(
        lambda eta: hard_orthogonal_boundaries(
            eta,
            prepared.roi,
            indices,
        )
    )(prepared.eta)
    jax.block_until_ready(hard)
    return PreparedOrthogonalTarget(
        problem=prepared.problem,
        eta=prepared.eta,
        roi=prepared.roi,
        melted=prepared.melted,
        slice_indices=indices,
        hard_boundaries=hard,
    )


def _full_chain(target, parameters, microbatch):
    bridge.configure(
        target.hard_boundaries,
        device="cuda",
        microbatch=microbatch,
    )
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
    start = time.time()
    (loss_and_aux, gradients) = value_and_gradient(
        parameters,
        jnp.asarray(config.BETA_LEVELS[-1], dtype=jnp.float32),
    )
    loss, component_aux = loss_and_aux
    plane_components = component_aux[-1]
    components = {
        "total": loss,
        **{
            name: value
            for name, value in zip(
                bridge.COMPONENT_NAMES[1:],
                component_aux[:-1],
            )
        },
    }
    loss.block_until_ready()
    summary = _gradient_summary(gradients)
    result = {
        "loss": float(loss),
        "components": {
            name: float(components[name])
            for name in bridge.COMPONENT_NAMES
        },
        "plane_components": onp.asarray(
            plane_components,
            dtype=onp.float64,
        ).tolist(),
        "gradient": summary,
        "elapsed_seconds": time.time() - start,
        "passed": bool(
            onp.isfinite(float(loss))
            and float(loss) != 0.0
            and summary["finite"]
            and summary["nonzero"]
            and all(
                leaf["finite"] and leaf["nonzero"]
                for leaf in summary["leaves"]
            )
        ),
    }
    print(
        f"full-chain slices="
        f"{[len(getattr(target.slice_indices, plane)) for plane in PLANE_NAMES]} "
        f"L={result['loss']:.6e} "
        f"|g|={summary['l2_norm_float64']:.6e} "
        f"elapsed={result['elapsed_seconds']:.1f}s",
        flush=True,
    )
    return result, gradients


def _render_candidate(target, parameters):
    power = mlp_power(parameters, target.problem.time_grid)
    eta = jax.jit(target.problem.simulate)(power)
    eta.block_until_ready()
    soft = jax.jit(
        lambda values: soft_orthogonal_boundaries(
            values,
            target.roi,
            target.slice_indices,
            config.BETA_LEVELS[-1],
        )
    )(eta)
    jax.block_until_ready(soft)
    return onp.asarray(power), _plane_arrays(soft)


def _components(target, candidate, microbatch):
    bridge.configure(
        target,
        device="cuda",
        microbatch=microbatch,
    )
    return bridge.components_np(candidate)


def _selected_from_full_components(full_components, selected_indices):
    rows = []
    per_plane = {}
    for plane in PLANE_NAMES:
        indices = onp.asarray(
            getattr(selected_indices, plane),
            dtype=onp.int64,
        )
        plane_values = {}
        for component in bridge.COMPONENT_NAMES:
            full = onp.asarray(
                full_components["planes"][plane][
                    f"per_slice_{component}"
                ],
                dtype=onp.float64,
            )
            plane_values[component] = float(full[indices].mean())
        per_plane[plane] = plane_values
        rows.append(
            [
                plane_values[component]
                for component in bridge.COMPONENT_NAMES
            ]
        )
    values = onp.asarray(rows, dtype=onp.float64)
    return {
        **{
            component: float(values[:, index].mean())
            for index, component in enumerate(bridge.COMPONENT_NAMES)
        },
        "planes": per_plane,
    }


def _slice_sufficiency(
    selected_target,
    full_target,
    parameters,
    selected_gradient,
    full_gradient,
    microbatch,
):
    _, full_candidate = _render_candidate(full_target, parameters)
    full_components = _components(
        full_target.hard_boundaries,
        full_candidate,
        microbatch,
    )
    subset_components = _selected_from_full_components(
        full_components,
        selected_target.slice_indices,
    )
    selected_vector = _tree_vector(selected_gradient)
    full_vector = _tree_vector(full_gradient)
    denominator = max(
        onp.linalg.norm(selected_vector) * onp.linalg.norm(full_vector),
        onp.finfo(onp.float64).tiny,
    )
    cosine = float(onp.vdot(selected_vector, full_vector) / denominator)
    norm_ratio = float(
        onp.linalg.norm(selected_vector)
        / max(onp.linalg.norm(full_vector), onp.finfo(onp.float64).tiny)
    )
    plane_errors = {}
    for plane in PLANE_NAMES:
        sampled = subset_components["planes"][plane]["total"]
        full = float(full_components["planes"][plane]["total"])
        plane_errors[plane] = abs(sampled - full) / max(
            abs(full),
            onp.finfo(onp.float64).tiny,
        )
    aggregate_error = abs(
        subset_components["total"] - float(full_components["total"])
    ) / max(
        abs(float(full_components["total"])),
        onp.finfo(onp.float64).tiny,
    )
    sufficient = bool(
        cosine >= 0.95
        and 0.8 <= norm_ratio <= 1.25
        and aggregate_error <= 0.10
        and max(plane_errors.values()) <= 0.15
    )
    return {
        "selected_counts": {
            plane: len(getattr(selected_target.slice_indices, plane))
            for plane in PLANE_NAMES
        },
        "full_counts": {
            plane: len(getattr(full_target.slice_indices, plane))
            for plane in PLANE_NAMES
        },
        "selected_pixel_count": int(
            sum(
                onp.prod(shape)
                for shape in expected_boundary_shapes(
                    selected_target.roi,
                    selected_target.slice_indices,
                ).values()
            )
        ),
        "full_pixel_count": int(
            sum(
                onp.prod(shape)
                for shape in expected_boundary_shapes(
                    full_target.roi,
                    full_target.slice_indices,
                ).values()
            )
        ),
        "gradient_cosine_selected_vs_full": cosine,
        "gradient_norm_ratio_selected_over_full": norm_ratio,
        "aggregate_loss_relative_error": aggregate_error,
        "plane_loss_relative_errors": plane_errors,
        "thresholds": {
            "minimum_gradient_cosine": 0.95,
            "gradient_norm_ratio_range": [0.8, 1.25],
            "maximum_aggregate_loss_relative_error": 0.10,
            "maximum_plane_loss_relative_error": 0.15,
        },
        "selected_sufficient": sufficient,
    }


def _collapsed_discrimination(
    checkpoint,
    selected_target,
    full_target,
    microbatch,
):
    parameters = load_checkpoint(checkpoint)
    initial_parameters = initialize_mlp(jax.random.PRNGKey(0))
    states = {}
    for state_name, state_parameters in (
        ("initial", initial_parameters),
        ("collapsed", parameters),
    ):
        _, selected_candidate = _render_candidate(
            selected_target,
            state_parameters,
        )
        selected = _components(
            selected_target.hard_boundaries,
            selected_candidate,
            microbatch,
        )
        _, full_candidate = _render_candidate(
            full_target,
            state_parameters,
        )
        full = _components(
            full_target.hard_boundaries,
            full_candidate,
            microbatch,
        )
        states[state_name] = {
            "selected_loss": float(selected["total"]),
            "full_loss": float(full["total"]),
        }
    selected_ratio = (
        states["collapsed"]["selected_loss"]
        / states["initial"]["selected_loss"]
    )
    full_ratio = (
        states["collapsed"]["full_loss"]
        / states["initial"]["full_loss"]
    )
    return {
        "checkpoint": str(checkpoint),
        "states": states,
        "collapsed_over_initial_loss_ratio": {
            "selected": selected_ratio,
            "full": full_ratio,
        },
        "ratio_relative_difference": abs(
            selected_ratio - full_ratio
        ) / max(abs(full_ratio), onp.finfo(onp.float64).tiny),
    }


def run(output_directory, *, collapsed_checkpoint=None):
    output = Path(output_directory)
    experiment.assert_output_available(output)
    selected_target = prepare_target()
    if tuple(selected_target.roi) != EXPECTED_ROI:
        raise ValueError(
            f"unexpected target ROI {selected_target.roi}; "
            f"expected {EXPECTED_ROI}"
        )
    full_target = _target_with_indices(
        selected_target,
        selected_slice_indices(selected_target.roi, full=True),
    )

    microbatch, attempts, probe = _select_microbatch(
        selected_target.hard_boundaries
    )
    direction = _directional_derivative(
        selected_target.hard_boundaries
    )
    parameters = initialize_mlp(jax.random.PRNGKey(0))
    selected_chain, selected_gradient = _full_chain(
        selected_target,
        parameters,
        microbatch,
    )
    full_chain, full_gradient = _full_chain(
        full_target,
        parameters,
        microbatch,
    )
    sufficiency = _slice_sufficiency(
        selected_target,
        full_target,
        parameters,
        selected_gradient,
        full_gradient,
        microbatch,
    )
    collapsed = None
    if collapsed_checkpoint is not None:
        collapsed = _collapsed_discrimination(
            collapsed_checkpoint,
            selected_target,
            full_target,
            microbatch,
        )

    output.mkdir(parents=True)
    report_directory = output / "reports"
    numpy_directory = output / "numpy"
    report_directory.mkdir()
    numpy_directory.mkdir()
    torch = sys.modules["torch"]
    report = {
        "experiment": "orthogonal_vgg_design_preflight",
        "optimizer_updates_executed": 0,
        "target_seed": 1,
        "candidate_seed": 1,
        "beta": config.BETA_LEVELS[-1],
        "roi_zx": list(selected_target.roi),
        "expected_roi_zx": list(EXPECTED_ROI),
        "selected_shapes": {
            plane: list(shape)
            for plane, shape in expected_boundary_shapes(
                selected_target.roi,
                selected_target.slice_indices,
            ).items()
        },
        "full_shapes": {
            plane: list(shape)
            for plane, shape in expected_boundary_shapes(
                full_target.roi,
                full_target.slice_indices,
            ).items()
        },
        "vgg_microbatch_attempts": attempts,
        "selected_vgg_microbatch": microbatch,
        "vgg_probe": {
            **{
                name: float(probe[name])
                for name in bridge.COMPONENT_NAMES
            },
            "gradient_norm_host_float64": float(
                onp.linalg.norm(_tree_vector(probe["gradients"]))
            ),
        },
        "bridge_directional_derivative": direction,
        "selected_full_chain": selected_chain,
        "full_slice_full_chain": full_chain,
        "slice_sufficiency": sufficiency,
        "collapsed_checkpoint_discrimination": collapsed,
        "vgg": bridge.metadata(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "jax": jax.__version__,
            "numpy": onp.__version__,
            "torch": torch.__version__,
            "torchvision": sys.modules["torchvision"].__version__,
            "jax_backend": jax.default_backend(),
            "jax_devices": [str(device) for device in jax.devices()],
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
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
        direction["passed"]
        and selected_chain["passed"]
        and full_chain["passed"]
    )
    with (report_directory / "preflight.json").open(
        "w",
        encoding="utf-8",
    ) as stream:
        json.dump(report, stream, indent=2)
    onp.savez_compressed(
        numpy_directory / "preflight.npz",
        selected_gradient=_tree_vector(selected_gradient),
        full_gradient=_tree_vector(full_gradient),
        finite_difference_steps=onp.asarray(
            direction["finite_difference_steps"]
        ),
        finite_difference_derivatives=onp.asarray(
            direction["finite_difference_derivatives"]
        ),
        finite_difference_relative_errors=onp.asarray(
            direction["relative_errors"]
        ),
        selected_counts=onp.asarray(
            [
                len(getattr(selected_target.slice_indices, plane))
                for plane in PLANE_NAMES
            ],
            dtype=onp.int64,
        ),
        full_counts=onp.asarray(
            [
                len(getattr(full_target.slice_indices, plane))
                for plane in PLANE_NAMES
            ],
            dtype=onp.int64,
        ),
    )
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--collapsed-checkpoint", type=Path)
    options = parser.parse_args()
    report = run(
        options.output_dir,
        collapsed_checkpoint=options.collapsed_checkpoint,
    )
    if not report["passed"]:
        raise SystemExit("orthogonal VGG design preflight did not pass")


if __name__ == "__main__":
    main()
