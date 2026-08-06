"""Scan the recommended power-speed grid for a wider and deeper melt pool."""
import argparse
import csv
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.ss316l_design.parameters import (
    DOMAIN_MM,
    DT_S,
    FULL_GRID_SHAPE_ZYX,
    LASER_OFF_TIME_S,
    REDUCED_GRID_SHAPE_ZYX,
)
from src.pf.ss316l_design.problem import _cell_centers
from src.pf.ss316l_design.thermal import (
    hard_liquid,
    make_temperature_at_step,
    melt_envelope_metrics,
)


POWERS_W = (220.0, 250.0, 280.0, 310.0, 340.0, 370.0)
VELOCITIES_MM_PER_S = (800.0, 1000.0)
TARGET_WIDTH_UM = (120.0, 140.0)
TARGET_DEPTH_UM = (65.0, 75.0)
SAMPLE_INTERVAL_S = 2.0e-6


def scan_case(power_W, velocity_mm_per_s, grid="reduced"):
    """Measure the hard-liquid envelope over the complete laser-on history."""
    shape = REDUCED_GRID_SHAPE_ZYX if grid == "reduced" else FULL_GRID_SHAPE_ZYX
    nz, ny, nx = shape
    length, width, height = DOMAIN_MM
    spacing = (length / nx, width / ny, height / nz)
    temperature_at_step = make_temperature_at_step(
        _cell_centers(shape), velocity_mm_per_s
    )
    stride = max(1, int(round(SAMPLE_INTERVAL_S / DT_S)))
    final_step = int(round(LASER_OFF_TIME_S / DT_S))
    steps = jnp.arange(0, final_step + 1, stride, dtype=jnp.int32)

    @jax.jit
    def scan():
        def one(mask, step):
            value = hard_liquid(temperature_at_step(step, power_W))
            return mask | value, None

        initial = jnp.zeros((int(np.prod(shape)),), dtype=bool)
        return jax.lax.scan(one, initial, steps)[0]

    mask = scan()
    metrics = {
        key: value.item()
        for key, value in jax.device_get(
            melt_envelope_metrics(mask, shape, spacing)
        ).items()
    }
    return {
        "power_W": float(power_W),
        "velocity_mm_per_s": float(velocity_mm_per_s),
        "line_energy_J_per_mm": float(power_W / velocity_mm_per_s),
        "grid": grid,
        "grid_shape_zyx": list(shape),
        "sample_interval_s": SAMPLE_INTERVAL_S,
        **metrics,
    }


def select_case(rows):
    """Choose the lowest-line-energy non-penetrating case inside both targets."""
    passing = [
        row
        for row in rows
        if TARGET_WIDTH_UM[0] <= row["width_um"] <= TARGET_WIDTH_UM[1]
        and TARGET_DEPTH_UM[0] <= row["depth_um"] <= TARGET_DEPTH_UM[1]
        and not row["through_thickness"]
    ]
    if not passing:
        return None
    return min(
        passing,
        key=lambda row: (
            row["line_energy_J_per_mm"],
            -row["velocity_mm_per_s"],
            row["power_W"],
        ),
    )


def run(output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reduced = [
        scan_case(power, velocity, "reduced")
        for power in POWERS_W
        for velocity in VELOCITIES_MM_PER_S
    ]
    reduced_selection = select_case(reduced)
    full = None
    if reduced_selection is not None:
        full = scan_case(
            reduced_selection["power_W"],
            reduced_selection["velocity_mm_per_s"],
            "full",
        )
    report = {
        "target_width_um": list(TARGET_WIDTH_UM),
        "target_depth_um": list(TARGET_DEPTH_UM),
        "reduced_rows": reduced,
        "reduced_selection": reduced_selection,
        "full_verification": full,
        "full_pass": bool(full is not None and select_case([full]) is not None),
    }
    (output_dir / "thermal_scan.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    with (output_dir / "thermal_scan.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(reduced[0]))
        writer.writeheader()
        writer.writerows(reduced)
        if full is not None:
            writer.writerow(full)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    arguments = parser.parse_args()
    run(arguments.output_dir)


if __name__ == "__main__":
    main()
