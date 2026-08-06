"""Export saved operational CET fields for ParaView without reconstructing eta."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyvista as pv


SPACING_UM = (2.0, 2.0, 2.0)


def _cell_array(value):
    return np.asarray(value).reshape(-1, order="C")


def _morphology_class(fields):
    track = fields["track_solid"].astype(bool)
    equiaxed = fields["equiaxed"].astype(bool)
    columnar = fields["operational_columnar"].astype(bool)
    classes = np.zeros(track.shape, dtype=np.uint8)
    classes[track] = 3
    classes[columnar & track] = 2
    classes[equiaxed & track] = 1
    return classes


def export(npz_path, out_dir, label, history_npz=None):
    npz_path = Path(npz_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with np.load(npz_path) as archive:
        fields = {name: np.asarray(archive[name]) for name in archive.files}
    required = {
        "q",
        "control_q",
        "phi",
        "control_phi",
        "zeta",
        "control_zeta",
        "dominant",
        "control_dominant",
        "dominant_eta2_control_delta",
        "ever_liquid",
        "final_solid",
        "track_solid",
        "equiaxed",
        "legacy_columnar",
        "operational_columnar",
    }
    missing = required - fields.keys()
    if missing:
        raise KeyError(f"operational CET archive is missing: {sorted(missing)}")
    shape = tuple(int(value) for value in fields["q"].shape)
    if len(shape) != 3 or any(fields[name].shape != shape for name in required):
        raise ValueError("saved CET volume fields must share one 3D shape")
    nz, ny, nx = shape
    grid = pv.ImageData(
        dimensions=(nx + 1, ny + 1, nz + 1),
        spacing=SPACING_UM,
        origin=(0.0, 0.0, 0.0),
    )
    vtk_fields = {
        "q": fields["q"].astype(np.float32),
        "control_q": fields["control_q"].astype(np.float32),
        "phi": fields["phi"].astype(np.float32),
        "control_phi": fields["control_phi"].astype(np.float32),
        "zeta": fields["zeta"].astype(np.float32),
        "control_zeta": fields["control_zeta"].astype(np.float32),
        "dominant_orientation": fields["dominant"].astype(np.int16),
        "control_dominant_orientation": fields["control_dominant"].astype(
            np.int16
        ),
        "dominant_eta2_control_delta": fields[
            "dominant_eta2_control_delta"
        ].astype(np.float32),
        "ever_liquid": fields["ever_liquid"].astype(np.uint8),
        "final_solid": fields["final_solid"].astype(np.uint8),
        "track_solid": fields["track_solid"].astype(np.uint8),
        "equiaxed": fields["equiaxed"].astype(np.uint8),
        "legacy_columnar": fields["legacy_columnar"].astype(np.uint8),
        "operational_columnar": fields["operational_columnar"].astype(
            np.uint8
        ),
        "morphology_class": _morphology_class(fields),
    }
    history_source = None
    if history_npz is not None:
        history_source = Path(history_npz)
        with np.load(history_source) as archive:
            history = {
                name: np.asarray(archive[name]) for name in archive.files
            }
        optional = {
            "nucleus_owner_id": "final_owner_id",
            "history_qualified_descendant": "qualified_descendant",
            "pre_event_min_q": "pre_event_min_q",
            "pre_event_min_zeta": "pre_event_min_zeta",
        }
        for output_name, source_name in optional.items():
            if source_name in history:
                value = history[source_name]
                if value.shape != shape:
                    raise ValueError(
                        f"history field {source_name} does not match {shape}"
                    )
                if value.dtype == bool:
                    value = value.astype(np.uint8)
                elif np.issubdtype(value.dtype, np.floating):
                    value = value.astype(np.float32)
                vtk_fields[output_name] = value
    for name, value in vtk_fields.items():
        grid.cell_data[name] = _cell_array(value)
    grid.field_data["coordinate_unit_um"] = np.asarray([1.0], np.float32)
    grid.field_data["morphology_class_outside_track"] = np.asarray([0], np.int8)
    grid.field_data["morphology_class_equiaxed"] = np.asarray([1], np.int8)
    grid.field_data["morphology_class_operational_columnar"] = np.asarray(
        [2], np.int8
    )
    grid.field_data["morphology_class_other_track_solid"] = np.asarray(
        [3], np.int8
    )

    vti_path = out_dir / f"{label}_final_fields.vti"
    vtu_path = out_dir / f"{label}_final_fields.vtu"
    grid.save(vti_path, binary=True)
    unstructured = grid.cast_to_unstructured_grid()
    unstructured.save(vtu_path, binary=True)

    check = pv.read(vtu_path)
    if check.n_cells != nx * ny * nz:
        raise RuntimeError("VTU cell count changed during export")
    for name, value in vtk_fields.items():
        saved = np.asarray(check.cell_data[name])
        expected = _cell_array(value)
        if saved.shape != expected.shape or not np.array_equal(
            saved, expected, equal_nan=True
        ):
            raise RuntimeError(f"VTU round-trip mismatch for {name}")
    report = {
        "task": "operational CET ParaView export",
        "complete": True,
        "source_npz": str(npz_path),
        "history_npz": str(history_source) if history_source else None,
        "grid_shape_zyx": list(shape),
        "spacing_xyz_um": list(SPACING_UM),
        "bounds_xyz_um": list(check.bounds),
        "cell_count": int(check.n_cells),
        "point_count": int(check.n_points),
        "cell_fields": list(vtk_fields),
        "full_eta_reconstructed": False,
        "vti": str(vti_path),
        "vtu": str(vtu_path),
        "vti_bytes": int(vti_path.stat().st_size),
        "vtu_bytes": int(vtu_path.stat().st_size),
        "round_trip_verified": True,
    }
    report_path = out_dir / f"{label}_vtk_export_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--history-npz")
    arguments = parser.parse_args()
    export(
        arguments.npz,
        arguments.out_dir,
        arguments.label,
        history_npz=arguments.history_npz,
    )


if __name__ == "__main__":
    main()
