"""Render the completed High-to-Low Kaiming-SwiGLU run offline.

Figure contract:
    Core conclusion: test whether morphology-only optimization sustains a
        directional power response toward the strong High-to-Low target.
    Evidence: loss, controller-gradient, power recovery, and the retained
        Initial/Best/Final/Target morphology plate.
    Archetype: quantitative grid plus image plate; Python/matplotlib.
    Export: editable SVG/PDF and 600-dpi PNG.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.pf.tasks.stochastic_gradient.plot_mlp_time_control_2um import (
    _apply_relative_frame_style,
    _completed_best_update,
    _configure_style,
    _read_rows,
    _save_figure,
    _style_axis,
    render_controls,
    render_loss,
    render_morphology,
)


def render_gradient(history_path, output_path):
    _configure_style()
    rows = _read_rows(history_path)
    updates = []
    norms = []
    for row in rows:
        value = row.get("controller_gradient_norm", "")
        if value != "":
            updates.append(int(row["update"]))
            norms.append(float(value))
    if updates != list(range(50)) or not np.all(np.isfinite(norms)):
        raise RuntimeError("controller gradient trajectory must cover finite u0-u49")
    figure, axis = plt.subplots(figsize=(82.0 / 25.4, 58.0 / 25.4))
    axis.plot(updates, norms, color="#6A3D9A")
    axis.set_xlim(0, 50)
    axis.set_xlabel("Update")
    axis.set_ylabel("Gradient norm")
    _style_axis(axis)
    figure.tight_layout(pad=0.6)
    _apply_relative_frame_style(axis)
    _save_figure(figure, output_path)


def render_all(output_dir, *, best_update):
    output = Path(output_dir)
    figures = output / "figures"
    paths = {
        "loss": figures / "loss_trajectory.png",
        "power": figures / "power_recovery.png",
        "morphology": figures / "morphology.png",
        "gradient": figures / "controller_gradient_norm.png",
    }
    render_loss(
        output / "reports" / "trajectory.csv", paths["loss"], best_update
    )
    render_controls(
        output / "numpy" / "control_curves.npz",
        paths["power"],
        best_update,
        initial_label="Kaiming SwiGLU Init u0",
    )
    render_morphology(
        output / "numpy" / "morphology_forward_states.npz",
        paths["morphology"],
    )
    render_gradient(output / "reports" / "trajectory.csv", paths["gradient"])
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    arguments = parser.parse_args()
    paths = render_all(
        arguments.output_dir,
        best_update=_completed_best_update(arguments.output_dir),
    )
    print(json.dumps({name: str(path) for name, path in paths.items()}))


if __name__ == "__main__":
    main()
