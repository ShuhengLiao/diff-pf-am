"""Recover V2-4H loss and morphology figures from exported hard XZ fields."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.pf.orientations import build_orientation_bank
from src.pf.tasks.stochastic_gradient.run_hard_v2_backward_comparison_5um import (
    _write_json,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_event_time_poc_5um import (
    _morphology_fields_from_xz,
    _save_morphology_fields_figure,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_pv_cet_map_5um import (
    _configure_style,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
    _save_loss_figure,
    gradient_behavior,
)


def _read_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        raw = list(csv.DictReader(stream))
    if tuple(int(row["update"]) for row in raw) != tuple(range(101)):
        raise RuntimeError("history must contain updates 0 through 100")
    numeric = {
        "update",
        "qP",
        "qv",
        "power_W",
        "velocity_mm_per_s",
        "image_loss",
        "normalized_boundary",
        "melt_guard",
        "best_image_loss_so_far",
        "best_boundary_so_far",
        "gradient_qP",
        "gradient_qv",
        "gradient_norm",
    }
    rows = []
    for source in raw:
        row = dict(source)
        for key in numeric:
            if key == "update":
                row[key] = int(row[key])
            elif row[key] != "":
                row[key] = float(row[key])
        rows.append(row)
    return rows


def _panel(name, label, process, data, metadata, colors):
    fields = _morphology_fields_from_xz(
        data[f"eta_xz_{name}"],
        data[f"maximum_temperature_xz_{name}"],
        metadata["liquidus_temperature_K"],
        colors,
    )
    return label, tuple(process), fields


def run(history_path, snapshot_data_path, snapshot_metadata_path, output_dir):
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    figures = output / "figures"
    reports = output / "reports"
    figures.mkdir()
    reports.mkdir()
    rows = _read_rows(history_path)
    metadata = json.loads(Path(snapshot_metadata_path).read_text(encoding="utf-8"))
    colors = build_orientation_bank(metadata["num_orientations"], seed=1).ipf_z_colors
    best_update = min(
        (update for update in range(101) if rows[update]["melt_guard"] == 0.0),
        key=lambda update: (rows[update]["image_loss"], update),
    )
    with np.load(snapshot_data_path, allow_pickle=False) as data:
        progression = []
        for update in (0, 20, 50, 100):
            progression.append(
                _panel(
                    f"update_{update}",
                    "Initial" if update == 0 else f"Update {update}",
                    (rows[update]["power_W"], rows[update]["velocity_mm_per_s"]),
                    data,
                    metadata,
                    colors,
                )
            )
        progression.append(
            _panel(
                "target",
                "Target",
                metadata["target_process"],
                data,
                metadata,
                colors,
            )
        )
        morphology = (
            progression[0],
            _panel(
                f"update_{best_update}",
                "Best",
                (rows[best_update]["power_W"], rows[best_update]["velocity_mm_per_s"]),
                data,
                metadata,
                colors,
            ),
            progression[-1],
        )
        _configure_style()
        _save_loss_figure(
            figures / "vgg_spatial_induction_lr01_5um_loss.png",
            rows,
            n_updates=100,
        )
        _save_morphology_fields_figure(
            figures / "vgg_spatial_induction_lr01_5um_progression.png",
            tuple(progression),
        )
        _save_morphology_fields_figure(
            figures / "vgg_spatial_induction_lr01_5um_morphology.png",
            morphology,
        )
    initial = rows[0]
    best = rows[best_update]
    final = rows[100]
    recovered = {
        "trajectory_complete": True,
        "original_run_exit": 1,
        "postprocessing_recovered_locally": True,
        "history_row_count": len(rows),
        "gradient_call_count": 100,
        "initial": initial,
        "update_20": rows[20],
        "update_50": rows[50],
        "best": best,
        "final": final,
        "initial_to_best_improvement_fraction": 1.0
        - best["image_loss"] / initial["image_loss"],
        "final_relative_degradation_from_best": final["image_loss"]
        / best["image_loss"]
        - 1.0,
        "gradient_behavior": gradient_behavior(rows),
        "snapshot_export": metadata,
        "scientific_verdict": "pending-visual-review",
    }
    _write_json(
        reports / "vgg_spatial_induction_lr01_5um_recovered_summary.json",
        recovered,
    )
    return recovered


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", required=True)
    parser.add_argument("--snapshot-data", required=True)
    parser.add_argument("--snapshot-metadata", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main():
    arguments = _parse_args()
    run(
        arguments.history,
        arguments.snapshot_data,
        arguments.snapshot_metadata,
        arguments.output_dir,
    )


if __name__ == "__main__":
    main()
