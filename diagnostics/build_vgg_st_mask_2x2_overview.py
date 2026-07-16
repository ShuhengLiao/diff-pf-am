"""Build a visual and machine-readable overview of the four ST/mask results."""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/local_results/pf/vgg_st_solid_mask_2x2_i300_20260716"
CASES = (
    (
        "single_with_mask",
        "Single ST + solid mask",
        OUT / "01_single_st_with_solid_mask",
    ),
    (
        "single_without_mask",
        "Single ST + no solid mask",
        OUT / "02_single_st_without_solid_mask",
    ),
    (
        "double_with_mask_partial",
        "Double ST + solid mask\n(partial: stopped at iter 103)",
        OUT / "03_double_st_with_solid_mask_partial_iter103",
    ),
    (
        "double_unmasked_argmax_detached",
        "Double ST + unmasked argmax forward\n(detached solid-gate backward)",
        OUT / "04_double_st_unmasked_argmax_detached_backward",
    ),
)
LOG_ROW = re.compile(
    r"iteration=(\d+) loss=([0-9.eE+-]+) m=([0-9.eE+-]+) "
    r"k=([0-9.eE+-]+).*?beta=([0-9.eE+-]+)"
)


def completed_case(path: Path) -> dict:
    report = json.loads((path / "reports/calibration.json").read_text())
    history = report["history"]
    objective = np.asarray([row["objective_vgg_loss"] for row in history], dtype=float)
    best = int(np.argmin(objective))
    final = report["final"]
    return {
        "status": "complete",
        "completed_iterations": int(report["config"]["n_iters"]),
        "initial_objective": float(report["initial"]["objective_vgg_loss"]),
        "final_objective": float(final["objective_vgg_loss"]),
        "best_logged_objective": float(objective[best]),
        "best_logged_iteration": int(history[best]["iteration"]),
        "final_scales": [float(value) for value in final["scales"]],
        "final_hard_vgg_loss": float(final["diagnostics"]["hard_vgg_loss"]),
        "final_hard_iou": float(final["diagnostics"]["hard_iou"]),
        "final_hard_f1": float(final["diagnostics"]["hard_f1"]),
        "config": {
            "observation_mode": report["config"]["observation_mode"],
            "solid_only_boundary": report["config"].get("solid_only_boundary"),
            "hard_forward": report["config"].get("image_st", {}).get(
                "forward_boundary"
            ),
            "solid_mask_gradient_detached": report["config"].get(
                "solid_mask_gradient_detached", False
            ),
            "rate_scale": float(final["rate_scale"]),
        },
    }


def partial_case(path: Path) -> dict:
    matches = []
    for line in (path / "logs/calibration.log").read_text().splitlines():
        match = LOG_ROW.search(line)
        if match:
            matches.append(tuple(float(value) for value in match.groups()))
    values = np.asarray(matches, dtype=float)
    best = int(np.argmin(values[:, 1]))
    return {
        "status": "partial_interrupted",
        "completed_iterations": int(values[-1, 0]),
        "initial_objective": float(values[0, 1]),
        "latest_objective": float(values[-1, 1]),
        "best_logged_objective": float(values[best, 1]),
        "best_logged_iteration": int(values[best, 0]),
        "latest_scales": values[-1, 2:4].tolist(),
        "config": {
            "observation_mode": "image_st",
            "solid_only_boundary": True,
            "hard_forward": "hard_argmax_solid_only",
            "solid_mask_gradient_detached": False,
            "rate_scale": 1e-3,
            "boundary_beta": float(values[-1, 4]),
        },
        "trajectory": values[:, :2].tolist(),
    }


def main() -> None:
    manifest = {
        "matrix_definition": {
            "rows": ["single ST", "double ST"],
            "columns": ["with solid mask", "without hard-forward solid mask"],
            "double_st_without_mask_note": (
                "The hard forward is unmasked argmax; the soft backward still uses a "
                "solid gate whose gradient is detached."
            ),
        },
        "cases": {},
    }
    figure, axes = plt.subplots(2, 2, figsize=(11.2, 10.2), constrained_layout=True)
    for axis, (key, title, path) in zip(axes.flat, CASES, strict=True):
        report_path = path / "reports/calibration.json"
        if report_path.exists():
            case = completed_case(path)
            with np.load(path / "numpy/final_state_summary.npz") as data:
                hard_roi = data["hard_roi"]
            axis.imshow(hard_roi, cmap="gray", vmin=0.0, vmax=1.0, origin="upper")
            axis.set_title(
                f"{title}\n"
                f"objective {case['initial_objective']:.3f} → "
                f"{case['final_objective']:.3f}; "
                f"m={case['final_scales'][0]:.3f}, "
                f"κ={case['final_scales'][1]:.3f}",
                fontsize=11,
            )
            axis.set_xticks([])
            axis.set_yticks([])
        else:
            case = partial_case(path)
            trajectory = np.asarray(case.pop("trajectory"), dtype=float)
            axis.plot(trajectory[:, 0], trajectory[:, 1], color="C3", linewidth=1.2)
            axis.scatter(
                case["best_logged_iteration"],
                case["best_logged_objective"],
                color="C2",
                zorder=3,
                label="best",
            )
            axis.set_title(
                f"{title}\n"
                f"best={case['best_logged_objective']:.3f} at iter "
                f"{case['best_logged_iteration']}; latest={case['latest_objective']:.3f}",
                fontsize=11,
            )
            axis.set_xlabel("iteration")
            axis.set_ylabel("hard-forward VGG loss")
            axis.grid(alpha=0.25)
            axis.legend()
        case["folder"] = str(path.relative_to(OUT))
        manifest["cases"][key] = case
    figure.suptitle("ST × solid-mask result matrix", fontsize=16)
    figure_path = OUT / "overview_2x2.png"
    figure.savefig(figure_path, dpi=190, bbox_inches="tight")
    plt.close(figure)
    manifest["overview_figure"] = str(figure_path.relative_to(OUT))
    manifest_path = OUT / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    print(f"saved {figure_path}")
    print(f"saved {manifest_path}")


if __name__ == "__main__":
    main()
