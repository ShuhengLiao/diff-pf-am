"""Diagnose why strict-history descendants reopen columnar CET channels."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from src.pf.gaussian_nucleation.compact_sphere.ambbench_case0 import (
    build_compact_sphere_case0_problem,
)
from src.pf.independent_zeta.history_channels import (
    classify_gate_failed_channels,
    deep_liquid_track,
    direct_owner_support_masks,
)
from src.pf.independent_zeta.operational_cet import (
    SIX_CONNECTED,
    substrate_connected_columnar_mask,
)
from src.pf.independent_zeta.overlapping_compact import (
    build_overlap_permitting_bank,
    build_overlap_permitting_stencil,
)
from src.pf.tasks.run_compact_sphere_cet_domain_threshold_sweep import (
    cet_topology_metrics,
)
from src.pf.tasks.run_compact_sphere_stage_c_indicator_sweep import (
    SOLID_PHI_MIN,
)
from src.pf.tasks.run_independent_cet_probes import (
    CHUNK,
    N_STEPS,
    PROPOSAL_DENSITY_M3,
)
from src.pf.tasks.run_yang2021_radius12_cet_gate import (
    _exact_problem,
    _radius12_sphere,
)


def _write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _count(mask):
    return int(np.count_nonzero(mask))


def _rebuild_stencil(fields):
    sphere = _radius12_sphere()
    problem = build_compact_sphere_case0_problem(
        n_steps=N_STEPS,
        chunk=CHUNK,
        bank_seed=0,
        proposal_density_m3=PROPOSAL_DENSITY_M3,
        sphere_config=sphere,
    )
    problem, _, _, _ = _exact_problem(problem)
    bank = build_overlap_permitting_bank(
        problem["config"],
        sphere,
        problem["initial_orientation_indices"],
        PROPOSAL_DENSITY_M3,
        seed=0,
    )
    stencil = build_overlap_permitting_stencil(
        problem["config"], bank, sphere
    )
    count = int(stencil.num_sites)
    np.testing.assert_array_equal(
        np.asarray(stencil.site_linear_indices[:count]),
        fields["site_linear_indices"],
    )
    np.testing.assert_array_equal(
        np.asarray(stencil.orientations[:count]),
        fields["site_orientations"],
    )
    spacing = tuple(
        1000.0 * float(value) for value in problem["config"].spacing[::-1]
    )
    return stencil, spacing


def _component_rows(mask, direct, multiplicity, spacing):
    labels, count = ndimage.label(mask, structure=SIX_CONNECTED)
    rows = []
    for component_id in range(1, count + 1):
        component = labels == component_id
        coordinates = np.argwhere(component)
        if not coordinates.size:
            continue
        lower = coordinates.min(axis=0)
        upper = coordinates.max(axis=0)
        rows.append(
            {
                "component_id": component_id,
                "cell_count": _count(component),
                "direct_owner_support_cells": _count(component & direct),
                "grown_descendant_cells": _count(component & ~direct),
                "overlapped_support_cells": _count(
                    component & (multiplicity > 1)
                ),
                "z_min_um": float((lower[0] + 0.5) * spacing[0]),
                "z_max_um": float((upper[0] + 0.5) * spacing[0]),
                "y_min_um": float((lower[1] + 0.5) * spacing[1]),
                "y_max_um": float((upper[1] + 0.5) * spacing[1]),
                "x_min_um": float((lower[2] + 0.5) * spacing[2]),
                "x_max_um": float((upper[2] + 0.5) * spacing[2]),
            }
        )
    rows.sort(key=lambda row: row["cell_count"], reverse=True)
    return rows


def run(history_npz, out_dir):
    history_npz = Path(history_npz)
    out_dir = Path(out_dir)
    reports_dir = out_dir / "reports"
    numpy_dir = out_dir / "numpy"
    reports_dir.mkdir(parents=True, exist_ok=True)
    numpy_dir.mkdir(parents=True, exist_ok=True)
    with np.load(history_npz) as archive:
        fields = {name: np.asarray(archive[name]) for name in archive.files}
    required = {
        "final_owner_id",
        "owner_event_step",
        "history_min_q",
        "history_min_zeta",
        "first_strict_history_step",
        "final_descendant",
        "qualified_descendant",
        "qualified_operational_columnar",
        "final_phi",
        "ever_liquid",
        "track_solid",
        "fired",
        "site_linear_indices",
        "site_orientations",
    }
    missing = required - fields.keys()
    if missing:
        raise KeyError(f"history probe is missing fields: {sorted(missing)}")

    stencil, spacing = _rebuild_stencil(fields)
    masks = classify_gate_failed_channels(
        fields["final_descendant"],
        fields["qualified_descendant"],
        fields["qualified_operational_columnar"],
        fields["owner_event_step"],
        fields["first_strict_history_step"],
        fields["history_min_q"],
        fields["history_min_zeta"],
    )
    direct, multiplicity = direct_owner_support_masks(
        fields["final_owner_id"], fields["fired"], stencil
    )
    final_solid = fields["final_phi"] >= SOLID_PHI_MIN
    track_solid = fields["track_solid"].astype(bool)

    oracle_qualified = masks["timing_oracle_qualified"] & track_solid
    oracle_columnar = substrate_connected_columnar_mask(
        final_solid,
        fields["ever_liquid"],
        oracle_qualified,
    )
    oracle_topology, oracle_sections = cet_topology_metrics(
        oracle_qualified,
        oracle_columnar,
        track_solid,
        spacing,
    )

    deep_track = deep_liquid_track(
        track_solid, fields["first_strict_history_step"]
    )
    deep_qualified = fields["qualified_descendant"].astype(bool) & deep_track
    deep_columnar = substrate_connected_columnar_mask(
        final_solid,
        fields["first_strict_history_step"] >= 0,
        deep_qualified,
    )
    deep_topology, deep_sections = cet_topology_metrics(
        deep_qualified,
        deep_columnar,
        deep_track,
        spacing,
    )

    cause_rows = []
    for name in (
        "q_only_failure",
        "zeta_only_failure",
        "both_failure",
        "late_strict",
        "never_strict",
    ):
        mask = masks[name]
        cause_rows.append(
            {
                "cause": name,
                "descendant_cells": _count(mask),
                "columnar_channel_cells": _count(mask & masks["channel"]),
                "direct_owner_support_cells": _count(mask & direct),
                "grown_descendant_cells": _count(mask & ~direct),
                "any_fired_support_cells": _count(mask & (multiplicity > 0)),
                "overlapped_support_cells": _count(mask & (multiplicity > 1)),
            }
        )
    component_rows = _component_rows(
        masks["channel"], direct, multiplicity, spacing
    )

    if _count(masks["late_fillable_channel"]):
        timing_conclusion = (
            "Some channel cells become deep liquid only after their owner event; "
            "the timing-oracle topology tests the maximum benefit of delaying."
        )
    else:
        timing_conclusion = (
            "No channel cell becomes deep liquid after its owner event; delaying "
            "the same events cannot convert the channel into qualified descendants."
        )
    if oracle_topology["pass"]:
        intervention = (
            "A delayed history-aware event rule is sufficient in the timing-oracle "
            "upper bound and should be tested dynamically."
        )
    elif deep_topology["pass"]:
        intervention = (
            "The remaining bypass is outside the deep-liquid domain. Keep the fixed "
            "physics and evaluate strict CET on the same q/zeta-qualified remelt mask; "
            "do not force nuclei into cells that never became deep liquid."
        )
    else:
        intervention = (
            "Neither event delay nor a history-consistent track closes the channel. "
            "The fixed thermal/zeta history does not provide an eligible barrier, so "
            "a physical-field or population-placement change is required."
        )

    np.savez_compressed(
        numpy_dir / "seed00_gate_failed_channel_probe.npz",
        **masks,
        direct_owner_support=direct,
        fired_support_multiplicity=multiplicity,
        timing_oracle_columnar=oracle_columnar,
        deep_liquid_track=deep_track,
        deep_liquid_columnar=deep_columnar,
    )
    _write_csv(reports_dir / "gate_failed_causes.csv", cause_rows)
    _write_csv(reports_dir / "gate_failed_channel_components.csv", component_rows)
    _write_csv(reports_dir / "timing_oracle_sections.csv", oracle_sections)
    _write_csv(reports_dir / "deep_liquid_sections.csv", deep_sections)

    report = {
        "task": "gate-failed CET channel cause and fixed-physics fillability probe",
        "complete": True,
        "independent_probe": True,
        "default_solver_modified": False,
        "physics_parameters_changed": False,
        "history_npz": str(history_npz),
        "gate_failed_descendant_cells": _count(masks["gate_failed"]),
        "gate_failed_columnar_channel_cells": _count(masks["channel"]),
        "late_fillable_channel_cells": _count(masks["late_fillable_channel"]),
        "never_fillable_channel_cells": _count(masks["never_fillable_channel"]),
        "direct_owner_support_channel_cells": _count(masks["channel"] & direct),
        "grown_channel_cells": _count(masks["channel"] & ~direct),
        "overlapped_support_channel_cells": _count(
            masks["channel"] & (multiplicity > 1)
        ),
        "cause_counts": {
            row["cause"]: row["descendant_cells"] for row in cause_rows
        },
        "timing_oracle_topology": oracle_topology,
        "deep_liquid_consistent_topology": deep_topology,
        "timing_conclusion": timing_conclusion,
        "fixed_physics_intervention": intervention,
        "interpretation": (
            "The timing oracle is an upper bound, not a production nucleation rule. "
            "It relabels only cells that eventually satisfy the unchanged q/zeta "
            "history gate and therefore cannot hide never-liquid channels."
        ),
    }
    report_path = reports_dir / "seed00_gate_failed_channel_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--history-npz", required=True)
    parser.add_argument("--out-dir", required=True)
    arguments = parser.parse_args()
    run(arguments.history_npz, arguments.out_dir)


if __name__ == "__main__":
    main()
