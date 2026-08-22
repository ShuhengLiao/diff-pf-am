"""Render the cross-init morphology plate from retained hard-forward states."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
    _configure_style,
    _save_cross_init_morphology_figure,
)


def render(input_path, output_path):
    with np.load(Path(input_path), allow_pickle=False) as archive:
        if int(archive["schema_version"]) != 1:
            raise RuntimeError("unsupported cross-init forward-state schema")
        labels = tuple(str(value) for value in archive["labels"])
        processes = np.asarray(archive["processes"], dtype=np.float64)
        eta = np.asarray(archive["eta"])
        maximum_temperature = np.asarray(archive["maximum_temperature"])
        shape = tuple(int(value) for value in archive["shape_zyx"])
        spacing = tuple(float(value) for value in archive["spacing_mm"])
        xz_index = int(archive["xz_index"])
        liquidus = float(archive["liquidus_temperature"])
        colors = np.asarray(archive["colors"])

    if eta.shape[0] != 3 or maximum_temperature.shape[0] != 3:
        raise RuntimeError("forward-state archive must contain exactly three states")
    if eta.shape[1] != int(np.prod(shape)):
        raise RuntimeError("retained eta does not match shape_zyx")
    if maximum_temperature.shape[1] != int(np.prod(shape)):
        raise RuntimeError("retained maximum_temperature does not match shape_zyx")
    if processes.shape != (3, 2):
        raise RuntimeError("retained processes must have shape (3, 2)")

    config = argparse.Namespace(
        spacing=spacing,
        nucleation=argparse.Namespace(liquidus_temperature=liquidus),
    )
    problem = {
        "shape_zyx": shape,
        "xz_index": xz_index,
        "config": config,
    }
    panels = tuple(
        (
            labels[index],
            tuple(processes[index]),
            {
                "eta": eta[index],
                "maximum_temperature": maximum_temperature[index],
            },
        )
        for index in range(3)
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _configure_style()
    _save_cross_init_morphology_figure(
        output_path, problem, panels, colors
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    render(arguments.input, arguments.output)


if __name__ == "__main__":
    main()
