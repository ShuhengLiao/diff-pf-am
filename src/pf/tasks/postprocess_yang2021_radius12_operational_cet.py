"""Write corrected operational-CET artifacts for the independent zeta probe."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.pf.independent_zeta.operational_cet import (
    substrate_connected_columnar_mask,
)
from src.pf.tasks.run_compact_sphere_cet_domain_threshold_sweep import (
    cet_topology_metrics,
)
from src.pf.tasks.run_compact_sphere_stage_c_indicator_sweep import (
    SOLID_PHI_MIN,
    solid_phase_indicator,
)
from src.pf.tasks.run_compact_sphere_stage_e import (
    _columnar_mask,
    _equiaxed_mask,
)


def _safe_fraction(numerator, denominator):
    return float(numerator / max(int(denominator), 1))


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _baseline_metrics(track_solid, control_track_solid, ever_liquid):
    union = track_solid | control_track_solid
    intersection = track_solid & control_track_solid
    track_fraction = _safe_fraction(
        np.count_nonzero(track_solid), np.count_nonzero(ever_liquid)
    )
    control_fraction = _safe_fraction(
        np.count_nonzero(control_track_solid), np.count_nonzero(ever_liquid)
    )
    iou = _safe_fraction(
        np.count_nonzero(intersection), np.count_nonzero(union)
    )
    return {
        "track_solid_fraction": track_fraction,
        "control_track_solid_fraction": control_fraction,
        "treatment_control_track_solid_iou": iou,
        "baseline_shifted": bool(
            iou < 0.95 or abs(track_fraction - control_fraction) > 0.02
        ),
    }


def _checks(topology):
    criteria = topology["criteria"]
    return {
        "maximum_equiaxed_share": bool(
            topology["maximum_equiaxed_share"]
            >= criteria["minimum_equiaxed_share"]
        ),
        "equiaxed_y_span_fraction": bool(
            topology["maximum_equiaxed_y_span_fraction"]
            >= criteria["minimum_equiaxed_y_span_fraction"]
        ),
        "columnar_z_reach_fraction": bool(
            topology["minimum_columnar_z_reach_fraction"]
            <= criteria["maximum_columnar_z_reach_fraction"]
        ),
        "sustained_cet_band_um": bool(
            topology["maximum_passing_band_um"]
            >= criteria["minimum_sustained_band_um"]
        ),
    }


def _analyze(
    final_solid,
    ever_liquid,
    track_solid,
    control_track_solid,
    equiaxed,
    legacy_columnar,
    spacing_zyx_um,
    source_mode,
):
    operational_columnar = substrate_connected_columnar_mask(
        final_solid, ever_liquid, equiaxed
    )
    legacy_topology, _ = cet_topology_metrics(
        equiaxed, legacy_columnar, track_solid, spacing_zyx_um
    )
    operational_topology, section_rows = cet_topology_metrics(
        equiaxed, operational_columnar, track_solid, spacing_zyx_um
    )
    track_count = int(np.count_nonzero(track_solid))
    equiaxed_fraction = _safe_fraction(
        np.count_nonzero(equiaxed), track_count
    )
    baseline = _baseline_metrics(
        track_solid, control_track_solid, ever_liquid
    )
    operational_success = bool(operational_topology["pass"])
    return operational_columnar, section_rows, {
        "definition": (
            "Remove equiaxed cells before 3D six-connected component labeling; "
            "retain only non-equiaxed remelted-solid components that directly "
            "touch final unmelted solid."
        ),
        "source_mode": source_mode,
        "legacy_topology": legacy_topology,
        "operational_topology": operational_topology,
        "strict_four_metric_checks": _checks(operational_topology),
        "legacy_columnar_cell_count": int(np.count_nonzero(legacy_columnar)),
        "operational_columnar_cell_count": int(
            np.count_nonzero(operational_columnar)
        ),
        "equiaxed_track_cell_count": int(np.count_nonzero(equiaxed)),
        "equiaxed_track_fraction": equiaxed_fraction,
        "equiaxed_fraction_high": bool(equiaxed_fraction >= 0.8),
        "descriptive_high_equiaxed_threshold": 0.8,
        **baseline,
        "operational_success": operational_success,
        "conclusion": (
            "seed 0 operational CET; equiaxed fraction is high and baseline "
            "is shifted, so grain count and morphology are not material-calibrated"
            if operational_success and baseline["baseline_shifted"]
            else "seed 0 operational CET"
            if operational_success
            else "seed 0 does not satisfy the operational CET topology gate"
        ),
    }


def _write_artifacts(
    reports_dir,
    numpy_dir,
    stem,
    report,
    section_rows,
    arrays,
):
    reports_dir = Path(reports_dir)
    numpy_dir = Path(numpy_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    numpy_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / f"{stem}_report.json"
    sections_path = reports_dir / f"{stem}_sections.csv"
    numpy_path = numpy_dir / f"{stem}.npz"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_csv(sections_path, section_rows)
    np.savez_compressed(numpy_path, **arrays)
    return {
        "report": str(report_path),
        "sections": str(sections_path),
        "numpy": str(numpy_path),
    }


def postprocess_saved_npz(input_path, out_dir, spacing_um=2.0):
    input_path = Path(input_path)
    out_dir = Path(out_dir)
    with np.load(input_path) as data:
        source = {name: np.asarray(data[name]) for name in data.files}
    ever_liquid = source["ever_liquid"].astype(bool)
    track_solid = source["track_solid"].astype(bool)
    control_track_solid = source["control_track_solid"].astype(bool)
    equiaxed = source["equiaxed"].astype(bool)
    legacy_columnar = source["columnar"].astype(bool)
    if "final_solid" in source:
        final_solid = source["final_solid"].astype(bool)
        source_mode = "saved_final_solid"
    else:
        final_solid = track_solid | ~ever_liquid
        source_mode = "reconstructed_as_track_solid_or_never_melted"
    if "control_final_solid" in source:
        control_final_solid = source["control_final_solid"].astype(bool)
    else:
        control_final_solid = control_track_solid | ~ever_liquid
    spacing = (float(spacing_um),) * 3
    operational_columnar, rows, report = _analyze(
        final_solid,
        ever_liquid,
        track_solid,
        control_track_solid,
        equiaxed,
        legacy_columnar,
        spacing,
        source_mode,
    )
    report.update(
        {
            "task": "postprocess existing seed-0 radius-12 operational CET",
            "input": str(input_path),
            "spacing_zyx_um": list(spacing),
            "physics_parameters_changed": False,
        }
    )
    arrays = {
        **source,
        "final_solid": final_solid,
        "control_final_solid": control_final_solid,
        "legacy_columnar": legacy_columnar,
        "operational_columnar": operational_columnar,
    }
    outputs = _write_artifacts(
        out_dir / "reports",
        out_dir / "numpy",
        "seed00_operational_cet_posthoc",
        report,
        rows,
        arrays,
    )
    report["outputs"] = outputs
    (out_dir / "reports" / "seed00_operational_cet_posthoc_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def write_rerun_operational_artifacts(
    problem, result, stencil, reports_dir, numpy_dir
):
    treatment, control, ever_liquid, event_step, event_temperature = result
    shape = tuple(int(value) for value in problem["config"].grid_shape)
    eta = np.asarray(treatment.eta)
    control_eta = np.asarray(control.eta)
    melted = np.asarray(ever_liquid, dtype=bool).reshape(shape)
    fired = np.asarray(treatment.fired, dtype=bool)
    captured = np.asarray(treatment.captured, dtype=bool)
    equiaxed, q, phi, dominant = _equiaxed_mask(
        eta, control_eta, fired, stencil, shape
    )
    final_solid = phi >= SOLID_PHI_MIN
    track_solid = final_solid & melted
    equiaxed_track = equiaxed & track_solid
    legacy_columnar = _columnar_mask(final_solid, melted, equiaxed_track)
    control_q = np.sum(control_eta**2, axis=1).reshape(shape)
    control_phi = np.asarray(
        solid_phase_indicator(control_eta, np)
    ).reshape(shape)
    control_dominant = np.argmax(control_eta, axis=1).reshape(shape)
    control_final_solid = control_phi >= SOLID_PHI_MIN
    control_track_solid = control_final_solid & melted
    spacing = tuple(
        1000.0 * float(value) for value in problem["config"].spacing[::-1]
    )
    operational_columnar, rows, report = _analyze(
        final_solid,
        melted,
        track_solid,
        control_track_solid,
        equiaxed_track,
        legacy_columnar,
        spacing,
        "saved_final_solid_from_rerun",
    )
    flat_indices = np.arange(eta.shape[0])
    dominant_flat = dominant.reshape(-1)
    dominant_delta = (
        eta[flat_indices, dominant_flat] ** 2
        - control_eta[flat_indices, dominant_flat] ** 2
    ).reshape(shape)
    count = stencil.num_sites
    report.update(
        {
            "task": "same-parameter seed-0 radius-12 operational CET rerun",
            "spacing_zyx_um": list(spacing),
            "physics_parameters_changed": False,
            "full_eta_saved": False,
            "saved_lineage_evidence": (
                "equiaxed connectivity mask, legacy and operational columnar "
                "masks, dominant and control-dominant orientation, and the "
                "dominant-orientation eta-squared treatment-control difference"
            ),
        }
    )
    arrays = {
        "q": q.astype(np.float32),
        "control_q": control_q.astype(np.float32),
        "phi": phi.astype(np.float32),
        "control_phi": control_phi.astype(np.float32),
        "zeta": np.asarray(treatment.zeta, dtype=np.float32).reshape(shape),
        "control_zeta": np.asarray(control.zeta, dtype=np.float32).reshape(shape),
        "dominant": dominant.astype(np.int16),
        "control_dominant": control_dominant.astype(np.int16),
        "dominant_eta2_control_delta": dominant_delta.astype(np.float32),
        "ever_liquid": melted,
        "final_solid": final_solid,
        "control_final_solid": control_final_solid,
        "track_solid": track_solid,
        "control_track_solid": control_track_solid,
        "equiaxed": equiaxed_track,
        "legacy_columnar": legacy_columnar & track_solid,
        "operational_columnar": operational_columnar,
        "fired": fired[:count],
        "captured": captured[:count],
        "event_step": np.asarray(event_step[:count]),
        "event_temperature_K": np.asarray(event_temperature[:count]),
        "site_linear_indices": np.asarray(stencil.site_linear_indices[:count]),
        "site_orientations": np.asarray(stencil.orientations[:count]),
    }
    outputs = _write_artifacts(
        reports_dir,
        numpy_dir,
        "seed00_operational_cet_rerun",
        report,
        rows,
        arrays,
    )
    report["outputs"] = outputs
    (Path(reports_dir) / "seed00_operational_cet_rerun_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--spacing-um", type=float, default=2.0)
    arguments = parser.parse_args()
    report = postprocess_saved_npz(
        arguments.input, arguments.out_dir, arguments.spacing_um
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
