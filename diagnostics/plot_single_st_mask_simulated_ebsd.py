"""Plot final simulated IPF-z EBSD maps with and without the solid mask."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from orix import plot
from orix.quaternion import Orientation, symmetry
from orix.vector import Vector3d


ROOT = Path(__file__).resolve().parents[1]
PF_RESULTS = ROOT / "data/local_results/pf"
RUNS = (
    (
        "Single ST with solid mask",
        PF_RESULTS / "vgg_single_st_solid_beta_schedule_i300",
    ),
    (
        "Single ST without solid mask",
        PF_RESULTS / "vgg_single_st_unmasked_beta_schedule_i300",
    ),
)
OUT = PF_RESULTS / "vgg_single_st_mask_comparison_i300"


def ipf_z_colors() -> np.ndarray:
    quaternions = np.load(ROOT / "data/numpy/full1/quat.npy")
    orientations = Orientation(quaternions)
    color_key = plot.IPFColorKeyTSL(symmetry.Oh, Vector3d((0, 0, 1)))
    return np.asarray(color_key.orientation2color(orientations))


def main() -> None:
    colors = ipf_z_colors()
    images = []
    ids_by_name = {}
    reports = {}
    for title, path in RUNS:
        with np.load(path / "numpy/final_state_summary.npz") as data:
            orientation_ids = data["orientation_ids"].copy()
        report = json.loads((path / "reports/calibration.json").read_text())
        ids_by_name[title] = orientation_ids
        reports[title] = report
        images.append(np.rot90(colors[orientation_ids], 2))

    figure, axes = plt.subplots(1, 2, figsize=(10.8, 5.3), constrained_layout=True)
    for axis, (title, _path), image in zip(axes, RUNS, images, strict=True):
        final = reports[title]["final"]
        axis.imshow(image, interpolation="nearest", origin="upper")
        axis.set_title(
            f"{title}\n"
            rf"$m_g={final['scales'][0]:.3f}\times$, "
            rf"$\kappa_g={final['scales'][1]:.3f}\times$",
            fontsize=12,
        )
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_aspect("equal")
    figure.suptitle("Final simulated EBSD (IPF-Z colors)", fontsize=15)
    figure_path = OUT / "figures/single_st_mask_simulated_ebsd_i300.png"
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(figure_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(figure)

    masked = ids_by_name[RUNS[0][0]]
    unmasked = ids_by_name[RUNS[1][0]]
    melt_pool = np.load(ROOT / "data/ambench/melt_pool/exp0.npy") > 0.5
    summary = {
        "ipf_direction": "z",
        "num_orientation_colors": int(colors.shape[0]),
        "orientation_id_agreement_fraction_all": float(np.mean(masked == unmasked)),
        "orientation_id_agreement_fraction_melt_pool": float(
            np.mean(masked[melt_pool] == unmasked[melt_pool])
        ),
        "orientation_id_agreement_fraction_outside_melt_pool": float(
            np.mean(masked[~melt_pool] == unmasked[~melt_pool])
        ),
        "figure": str(figure_path.relative_to(ROOT)),
    }
    report_path = OUT / "reports/single_st_mask_simulated_ebsd_i300.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"saved {figure_path}")
    print(f"saved {report_path}")


if __name__ == "__main__":
    main()
