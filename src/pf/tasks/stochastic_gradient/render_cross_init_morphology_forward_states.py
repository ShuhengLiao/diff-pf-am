"""Render morphology plates from retained hard-forward states."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
    _configure_style,
    _save_cross_init_morphology_figure,
)


DEFAULT_PANELS = ("initial", "best", "target")
CANONICAL_ROLES = frozenset(("initial", "best", "final", "target"))


def _infer_roles(labels):
    roles = []
    for label in labels:
        if label == "Initial A":
            roles.append("initial")
        elif label.startswith("Best"):
            roles.append("best")
        elif label.startswith("Final"):
            roles.append("final")
        elif label == "Target B":
            roles.append("target")
        else:
            roles.append("snapshot")
    return tuple(roles)


def _select_panel_indices(labels, roles, selectors):
    selectors = tuple(str(value) for value in selectors)
    if not selectors:
        raise ValueError("at least one panel selector is required")
    indices = []
    for selector in selectors:
        normalized = selector.lower()
        matches = (
            [index for index, role in enumerate(roles) if role == normalized]
            if normalized in CANONICAL_ROLES
            else [index for index, label in enumerate(labels) if label == selector]
        )
        if len(matches) != 1:
            raise ValueError(
                f"panel selector {selector!r} matched {len(matches)} retained states"
            )
        indices.append(matches[0])
    if len(indices) != len(set(indices)):
        raise ValueError("panel selectors must identify unique retained states")
    return tuple(indices)


def render(input_path, output_path, panels=DEFAULT_PANELS):
    with np.load(Path(input_path), allow_pickle=False) as archive:
        schema_version = int(archive["schema_version"])
        if schema_version not in (1, 3):
            raise RuntimeError("unsupported forward-state schema")
        labels = tuple(str(value) for value in archive["labels"])
        roles = (
            tuple(str(value) for value in archive["state_roles"])
            if schema_version == 3
            else _infer_roles(labels)
        )
        processes = np.asarray(archive["processes"], dtype=np.float64)
        eta = np.asarray(archive["eta"])
        maximum_temperature = np.asarray(archive["maximum_temperature"])
        shape = tuple(int(value) for value in archive["shape_zyx"])
        spacing = tuple(float(value) for value in archive["spacing_mm"])
        xz_index = int(archive["xz_index"])
        liquidus = float(archive["liquidus_temperature"])
        colors = np.asarray(archive["colors"])

    expected_states = 3 if schema_version == 1 else len(labels)
    if (
        eta.shape[0] != expected_states
        or maximum_temperature.shape[0] != expected_states
    ):
        raise RuntimeError(
            "forward-state arrays do not match the retained state count"
        )
    if eta.shape[1] != int(np.prod(shape)):
        raise RuntimeError("retained eta does not match shape_zyx")
    if maximum_temperature.shape[1] != int(np.prod(shape)):
        raise RuntimeError("retained maximum_temperature does not match shape_zyx")
    if processes.shape != (expected_states, 2):
        raise RuntimeError("retained process values do not match the state count")
    if len(labels) != expected_states or len(roles) != expected_states:
        raise RuntimeError("retained labels and roles do not match the state count")
    if schema_version == 3 and any(
        roles.count(role) != 1 for role in CANONICAL_ROLES
    ):
        raise RuntimeError(
            "schema-3 archive must contain one Initial, Best, Final, and Target"
        )

    selected = _select_panel_indices(labels, roles, panels)
    config = argparse.Namespace(
        spacing=spacing,
        nucleation=argparse.Namespace(liquidus_temperature=liquidus),
    )
    problem = {"shape_zyx": shape, "xz_index": xz_index, "config": config}
    selected_panels = tuple(
        (
            labels[index],
            tuple(processes[index]),
            {
                "eta": eta[index],
                "maximum_temperature": maximum_temperature[index],
            },
        )
        for index in selected
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _configure_style()
    _save_cross_init_morphology_figure(
        output_path, problem, selected_panels, colors
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--panels", nargs="+", default=DEFAULT_PANELS)
    arguments = parser.parse_args()
    render(arguments.input, arguments.output, panels=arguments.panels)


if __name__ == "__main__":
    main()
