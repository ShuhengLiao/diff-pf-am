"""Evaluate current same- and different-init checkpoints on three planes."""

import argparse
import json
from pathlib import Path

import jax
import numpy as np

from src.pf.shsh_design import config
from src.pf.shsh_design.descriptors_3d import (
    COMPONENT_NAMES,
    PLANE_NAMES,
    aggregate_orthogonal_descriptors,
    orthogonal_raw_components,
)
from src.pf.shsh_design.optimize import load_checkpoint
from src.pf.shsh_design.problem import build_forward_problem, mlp_power
from src.pf.shsh_design.workflow_3d import prepare_target_3d


def _component_mapping(values):
    values = np.asarray(values)
    return {
        plane: {
            component: float(values[plane_index, component_index])
            for component_index, component in enumerate(COMPONENT_NAMES)
        }
        for plane_index, plane in enumerate(PLANE_NAMES)
    }


def _evaluate(problem, parameters, target):
    shape = (
        config.NZ,
        config.NY,
        config.NX,
        config.NUM_ORIENTATIONS,
    )
    power = mlp_power(parameters, problem.time_grid)
    eta = jax.jit(problem.simulate)(power)
    descriptor = jax.jit(
        lambda value: aggregate_orthogonal_descriptors(
            value,
            problem.basis,
            shape,
            target.roi,
            target.slice_indices,
        )
    )(eta)
    raw = orthogonal_raw_components(descriptor, target.descriptor)
    raw = np.asarray(raw)
    plane_means = np.mean(raw, axis=1)
    xz_scales = np.maximum(raw[0], 1.0e-30)
    ratios_to_xz = raw / xz_scales[None, :]
    target_power = np.asarray(target.problem.ground_truth_power)
    power = np.asarray(power)
    nrmse = float(
        np.sqrt(np.mean((power - target_power) ** 2))
        / config.POWER_RANGE
    )
    correlation = float(np.corrcoef(power, target_power)[0, 1])
    return {
        "raw_components": _component_mapping(raw),
        "plane_mean_raw_mse": {
            plane: float(plane_means[index])
            for index, plane in enumerate(PLANE_NAMES)
        },
        "component_ratio_to_xz": _component_mapping(ratios_to_xz),
        "power_nrmse_over_200_w": nrmse,
        "power_pearson_correlation": correlation,
    }


def run(output_path, same_checkpoint, different_checkpoint, full_slices=False):
    target = prepare_target_3d(full_slices=full_slices)
    same_parameters = load_checkpoint(same_checkpoint)
    different_parameters = load_checkpoint(different_checkpoint)
    different_problem = build_forward_problem(2)
    result = {
        "grid": [config.NX, config.NY, config.NZ],
        "roi_zx": list(target.roi),
        "slice_counts": {
            plane: len(getattr(target.slice_indices, plane))
            for plane in PLANE_NAMES
        },
        "same_init": _evaluate(
            target.problem,
            same_parameters,
            target,
        ),
        "different_init": _evaluate(
            different_problem,
            different_parameters,
            target,
        ),
        "direct_target_loss": float(
            np.mean(
                np.asarray(
                    orthogonal_raw_components(
                        target.descriptor,
                        target.descriptor,
                    )
                )
            )
        ),
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--same-checkpoint", type=Path, required=True)
    parser.add_argument("--different-checkpoint", type=Path, required=True)
    parser.add_argument("--full-slices", action="store_true")
    options = parser.parse_args()
    run(
        options.output,
        options.same_checkpoint,
        options.different_checkpoint,
        full_slices=options.full_slices,
    )


if __name__ == "__main__":
    main()
