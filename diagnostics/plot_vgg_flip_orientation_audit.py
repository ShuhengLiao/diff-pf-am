"""Visual audit of the vertical orientation used by the VGG calibration path."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import matplotlib.pyplot as plt
import numpy as np

from src.pf.calibration.data_alignment import DEFAULT_BBOX, crop, exp0_real_mask, load_real_and_mask


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REPRESENTATIVE_NPZ = (
    DATA_DIR
    / "local_results/pf/vgg_soft_experimental_tl1609_noclip_lr0p01_iter300"
    / "numpy/final_eta_gap_diagnostic.npz"
)
OUTPUT_DIR = DATA_DIR / "local_results/pf/vgg_st_hyperparameter_probe"


def resize(array: np.ndarray, shape: tuple[int, int], method: str) -> np.ndarray:
    return np.asarray(jax.image.resize(array, shape, method=method, antialias=False))


def representative_boundary() -> np.ndarray:
    data = np.load(REPRESENTATIVE_NPZ)
    return np.asarray(data["hard_boundary"], dtype=np.float32)


def prepare_sim(
    boundary: np.ndarray,
    mask_roi: np.ndarray,
    bbox: tuple[int, int, int, int],
    *,
    flip: bool,
) -> np.ndarray:
    sim = np.flip(boundary, axis=0) if flip else boundary
    sim = resize(sim, (201, 201), "linear")
    sim = sim[:151, :201]
    return crop(sim, bbox) * mask_roi


def main() -> None:
    bbox = DEFAULT_BBOX
    real, exp0, mask_roi, _mask_inner = load_real_and_mask(bbox)
    flip_condition = bool(exp0[0].sum() < exp0[-1].sum())

    raw_exp0_mask = exp0 > 1.0e-12
    flipped_exp0_mask = np.flip(raw_exp0_mask, axis=0)
    used_mask_full = exp0_real_mask(exp0, real.shape)
    target_roi = crop(real, bbox) * mask_roi

    boundary = representative_boundary()
    sim_no_flip = prepare_sim(boundary, mask_roi, bbox, flip=False)
    sim_with_flip = prepare_sim(boundary, mask_roi, bbox, flip=True)

    fig, axes = plt.subplots(2, 3, figsize=(14.4, 8.4), constrained_layout=True)
    panels = [
        (raw_exp0_mask, "Raw exp0 mask\n(bottom-heavy coordinates)", "gray"),
        (flipped_exp0_mask, "exp0 mask after vertical flip\n(surface moved to top)", "gray"),
        (real, "Experimental GB array (gb.npy)\nNO flip in VGG target", "magma"),
        (used_mask_full, "Mask actually used\nflip(exp0) → resize/crop", "gray"),
        (target_roi, "Actual VGG truth ROI\ngb[bbox] × flipped-exp0 mask", "magma"),
        (sim_with_flip, "Actual VGG simulation ROI\nflip(sim) × same mask", "magma"),
    ]
    for ax, (image, title, cmap) in zip(axes.flat, panels, strict=True):
        ax.imshow(image, origin="upper", cmap=cmap, interpolation="nearest")
        ax.set_title(title, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        "VGG vertical-orientation audit: truth pixels are not flipped; sim and exp0 mask are",
        fontsize=14,
    )
    figure_dir = OUTPUT_DIR / "figures"
    report_dir = OUTPUT_DIR / "reports"
    figure_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    figure_path = figure_dir / "vgg_flip_orientation_audit.png"
    fig.savefig(figure_path, dpi=180)
    plt.close(fig)

    report = {
        "flip_condition": "exp0[0].sum() < exp0[-1].sum()",
        "flip_condition_value": flip_condition,
        "exp0_first_row_sum": float(exp0[0].sum()),
        "exp0_last_row_sum": float(exp0[-1].sum()),
        "ground_truth_pixels_flipped": False,
        "simulation_boundary_flipped": flip_condition,
        "experimental_mask_flipped": flip_condition,
        "bbox": list(bbox),
        "target_roi_shape": list(target_roi.shape),
        "used_mask_row_sums_first_middle_last": [
            int(used_mask_full[0].sum()),
            int(used_mask_full[len(used_mask_full) // 2].sum()),
            int(used_mask_full[-1].sum()),
        ],
        "representative_sim_no_flip_mean": float(sim_no_flip.mean()),
        "representative_sim_with_flip_mean": float(sim_with_flip.mean()),
        "figure": str(figure_path.relative_to(ROOT)),
    }
    report_path = report_dir / "vgg_flip_orientation_audit.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(figure_path)
    print(report_path)


if __name__ == "__main__":
    main()
