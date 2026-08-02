"""Measure the temperature gradient across a sphere at its event step."""
import argparse
import json
from pathlib import Path

import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.ambbench_case0 import (
    build_compact_sphere_case0_problem,
)
from src.pf.gaussian_nucleation.compact_sphere.config import (
    CompactSphereConfig,
)
from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    build_compact_sphere_stencil,
)
from src.pf.gaussian_nucleation.ambbench_case0 import (
    LIQUIDUS_TEMPERATURE,
    SOLIDUS_TEMPERATURE,
)
from src.pf.tasks.run_compact_sphere_stage_d import _single_site_bank
from src.pf.tasks.run_compact_sphere_stage_d_gauss_temperature_probe import (
    make_gauss_legendre_temperature_at_step,
)


CASES = (
    {
        "label": "surface_r5",
        "site_linear_index": 954904,
        "orientation": 3,
        "radius_um": 5.0,
        "event_step": 5513,
    },
    {
        "label": "surface_r8",
        "site_linear_index": 954904,
        "orientation": 3,
        "radius_um": 8.0,
        "event_step": 5513,
    },
    {
        "label": "deep_r18",
        "site_linear_index": 414910,
        "orientation": 0,
        "radius_um": 18.0,
        "event_step": 2306,
    },
)


def _weighted_fraction(mask, weights):
    return float(np.sum(weights[mask]) / np.sum(weights))


def run(out_dir, gauss_order=32):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    reports = out_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)

    problem = build_compact_sphere_case0_problem(
        n_steps=50,
        chunk=50,
        proposal_density_m3=0.0,
        sphere_config=CompactSphereConfig(),
    )
    rows = []
    for case in CASES:
        sphere = CompactSphereConfig(
            radius_um=case["radius_um"],
            interface_width_um=4.0,
            ac_substeps=4,
        )
        bank = _single_site_bank(
            case["site_linear_index"], case["orientation"], 0.5
        )
        stencil = build_compact_sphere_stencil(
            problem["config"], bank, sphere
        )
        valid = np.asarray(stencil.target_valid[0], dtype=bool)
        indices = np.asarray(stencil.target_cell_indices[0])[valid]
        weights = np.asarray(stencil.kernel_weights[0])[valid]
        centroids = problem["centroids"][indices]
        temperature_at_step = make_gauss_legendre_temperature_at_step(
            centroids, gauss_order
        )
        temperature = np.asarray(
            temperature_at_step(
                case["event_step"], problem["thermal_parameters"]
            )
        ).reshape(-1)
        undercooling = SOLIDUS_TEMPERATURE - temperature
        below_solidus = temperature <= SOLIDUS_TEMPERATURE
        undercooled_12 = undercooling >= 12.0
        above_liquidus = temperature > LIQUIDUS_TEMPERATURE
        core = weights >= 1.0 - 1e-7
        rows.append(
            {
                **case,
                "coordinate_zyx": [
                    int(value)
                    for value in np.unravel_index(
                        case["site_linear_index"],
                        problem["config"].grid_shape,
                    )
                ],
                "support_cell_count": int(indices.size),
                "core_cell_count": int(np.count_nonzero(core)),
                "kernel_weight_sum": float(np.sum(weights)),
                "temperature_K_min": float(np.min(temperature)),
                "temperature_K_p05": float(
                    np.percentile(temperature, 5.0)
                ),
                "temperature_K_median": float(np.median(temperature)),
                "temperature_K_p95": float(
                    np.percentile(temperature, 95.0)
                ),
                "temperature_K_max": float(np.max(temperature)),
                "support_fraction_below_solidus": float(
                    np.mean(below_solidus)
                ),
                "kernel_weight_fraction_below_solidus": _weighted_fraction(
                    below_solidus, weights
                ),
                "support_fraction_at_least_12K_undercooled": float(
                    np.mean(undercooled_12)
                ),
                "kernel_weight_fraction_at_least_12K_undercooled": (
                    _weighted_fraction(undercooled_12, weights)
                ),
                "support_fraction_above_liquidus": float(
                    np.mean(above_liquidus)
                ),
                "kernel_weight_fraction_above_liquidus": _weighted_fraction(
                    above_liquidus, weights
                ),
                "core_fraction_below_solidus": float(
                    np.mean(below_solidus[core])
                ),
                "core_temperature_K_min": float(np.min(temperature[core])),
                "core_temperature_K_max": float(np.max(temperature[core])),
            }
        )

    report = {
        "probe": "compact-sphere event support temperature",
        "gauss_legendre_order": int(gauss_order),
        "solidus_temperature_K": SOLIDUS_TEMPERATURE,
        "liquidus_temperature_K": LIQUIDUS_TEMPERATURE,
        "cases": rows,
    }
    (reports / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--gauss-order", type=int, default=32)
    arguments = parser.parse_args()
    run(arguments.out_dir, arguments.gauss_order)


if __name__ == "__main__":
    main()
