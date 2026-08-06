"""Test whether isotropic AC preserves a prescribed vertical-column substrate."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from src.pf.tasks.run_isotropic_columnar_baseline_probe import run as run_baseline


GRID_SHAPE_ZYX = (100, 100, 100)
NUM_COLUMNS_YX = (10, 10)
NUM_ORIENTATIONS = 30
SEED = 20260803
CELL_SIZE_UM = 2.0


def prescribed_columnar_orientation_indices():
    ny, nx = GRID_SHAPE_ZYX[1:]
    columns_y, columns_x = NUM_COLUMNS_YX
    spacing_y = ny / columns_y
    spacing_x = nx / columns_x
    rng = np.random.default_rng(SEED)
    seeds = []
    for row in range(columns_y):
        for column in range(columns_x):
            y = (row + 0.5) * spacing_y + rng.uniform(-2.0, 2.0)
            x = (column + 0.5) * spacing_x + rng.uniform(-2.0, 2.0)
            seeds.append((y, x))
    seeds = np.asarray(seeds, dtype=np.float64)
    y, x = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    _, column_id = cKDTree(seeds).query(
        np.stack((y.reshape(-1), x.reshape(-1)), axis=1)
    )
    column_id = column_id.reshape(ny, nx).astype(np.int16)
    column_orientation = (
        np.arange(seeds.shape[0], dtype=np.int16) % NUM_ORIENTATIONS
    )
    orientation_yx = column_orientation[column_id]
    for axis in (0, 1):
        lower = [slice(None), slice(None)]
        upper = [slice(None), slice(None)]
        lower[axis] = slice(None, -1)
        upper[axis] = slice(1, None)
        lower = tuple(lower)
        upper = tuple(upper)
        different_columns = column_id[lower] != column_id[upper]
        same_orientation = orientation_yx[lower] == orientation_yx[upper]
        if np.any(different_columns & same_orientation):
            raise RuntimeError("adjacent prescribed columns share an orientation")
    orientation_zyx = np.broadcast_to(
        orientation_yx[None, :, :], GRID_SHAPE_ZYX
    ).copy()
    areas_um2 = np.bincount(
        column_id.reshape(-1), minlength=seeds.shape[0]
    ) * CELL_SIZE_UM**2
    equivalent_diameters_um = 2.0 * np.sqrt(areas_um2 / np.pi)
    metadata = {
        "construction": "jittered 2D Voronoi columns extruded along z",
        "column_count": int(seeds.shape[0]),
        "columns_yx": list(NUM_COLUMNS_YX),
        "seed": SEED,
        "cell_size_um": CELL_SIZE_UM,
        "median_equivalent_column_diameter_um": float(
            np.median(equivalent_diameters_um)
        ),
        "minimum_equivalent_column_diameter_um": float(
            np.min(equivalent_diameters_um)
        ),
        "maximum_equivalent_column_diameter_um": float(
            np.max(equivalent_diameters_um)
        ),
        "initial_median_height_to_diameter_ratio": float(
            GRID_SHAPE_ZYX[0]
            * CELL_SIZE_UM
            / np.median(equivalent_diameters_um)
        ),
        "orientation_channels": NUM_ORIENTATIONS,
        "adjacent_columns_have_distinct_orientations": True,
    }
    return orientation_zyx.reshape(-1), column_id, seeds, column_orientation, metadata


def run(out_dir):
    out_dir = Path(out_dir)
    indices, column_id, seeds, column_orientation, metadata = (
        prescribed_columnar_orientation_indices()
    )
    report = run_baseline(
        out_dir=out_dir,
        case="full1",
        n_grains=64000,
        num_orientations=NUM_ORIENTATIONS,
        initial_orientation_indices_override=indices,
        initial_condition_label="prescribed_vertical_voronoi_columns",
        initial_condition_metadata=metadata,
    )
    layout_path = out_dir / "numpy" / "prescribed_columnar_layout.npz"
    np.savez_compressed(
        layout_path,
        column_id_yx=column_id,
        seed_coordinates_yx=seeds,
        column_orientation=column_orientation,
    )
    layout_report = {
        "task": "prescribed columnar initial substrate",
        "complete": True,
        **metadata,
        "layout_npz": str(layout_path),
        "baseline_morphological_columnar_pass": report["final_morphology"][
            "morphological_columnar_pass"
        ],
    }
    report_path = out_dir / "reports" / "prescribed_columnar_layout_report.json"
    report_path.write_text(
        json.dumps(layout_report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"layout_report": layout_report}), flush=True)
    return report, layout_report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    arguments = parser.parse_args()
    run(arguments.out_dir)


if __name__ == "__main__":
    main()
