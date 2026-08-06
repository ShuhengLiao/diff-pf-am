"""Strict lineage-aware CET metrics and radius selection."""
import numpy as np
from scipy import ndimage

from src.pf.independent_zeta.operational_cet import (
    substrate_connected_columnar_mask,
)


MIN_EQUIAXED_SHARE = 0.50
MIN_COLUMNAR_SHARE = 0.10
MAX_AMBIGUOUS_SHARE = 0.05
MIN_EQUIAXED_Y_SPAN_FRACTION = 0.80
MAX_COLUMNAR_Z_REACH_FRACTION = 0.80
MIN_CET_BAND_UM = 20.0


def _longest_true_run(values):
    padded = np.pad(np.asarray(values, dtype=np.int8), (1, 1))
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    stops = np.flatnonzero(changes == -1)
    if not starts.size:
        return 0, -1, -1
    lengths = stops - starts
    index = int(np.argmax(lengths))
    return int(lengths[index]), int(starts[index]), int(stops[index])


def strict_cet_metrics(
    owner,
    ambiguous,
    final_solid,
    ever_liquid,
    maximum_initial_owner,
    spacing_zyx_um,
):
    """Evaluate hard-forward coexistence, blocking, and sustained-band gates."""
    owner = np.asarray(owner, dtype=np.int32)
    ambiguous = np.asarray(ambiguous, dtype=bool)
    final_solid = np.asarray(final_solid, dtype=bool)
    ever_liquid = np.asarray(ever_liquid, dtype=bool)
    if not (
        owner.shape == ambiguous.shape == final_solid.shape == ever_liquid.shape
        and owner.ndim == 3
    ):
        raise ValueError("strict CET fields must be matching 3D arrays")
    track = final_solid & ever_liquid
    unowned = track & (ambiguous | (owner == 0))
    equiaxed = track & ~unowned & (owner > int(maximum_initial_owner))
    initial_owner = track & ~unowned & (owner <= int(maximum_initial_owner))
    initial_owner &= owner > 0
    connected = substrate_connected_columnar_mask(
        final_solid, ever_liquid, equiaxed | unowned
    )
    columnar = initial_owner & connected

    spacing_z, spacing_y, spacing_x = (
        float(value) for value in spacing_zyx_um
    )
    del spacing_z, spacing_y
    structure = ndimage.generate_binary_structure(2, 2)
    rows = []
    passes = []
    for x_index in range(track.shape[2]):
        track_section = track[:, :, x_index]
        equiaxed_section = equiaxed[:, :, x_index]
        columnar_section = columnar[:, :, x_index]
        ambiguous_section = unowned[:, :, x_index]
        count = int(np.count_nonzero(track_section))
        equiaxed_share = float(np.count_nonzero(equiaxed_section) / max(count, 1))
        columnar_share = float(np.count_nonzero(columnar_section) / max(count, 1))
        ambiguous_share = float(np.count_nonzero(ambiguous_section) / max(count, 1))
        y_span = 0.0
        z_reach = 1.0 if count else 0.0
        if count:
            track_z, track_y = np.where(track_section)
            track_y_span = int(track_y.max() - track_y.min() + 1)
            track_z_min = int(track_z.min())
            track_z_span = int(track_z.max() - track_z_min + 1)
            labels, components = ndimage.label(
                equiaxed_section, structure=structure
            )
            for component in range(1, components + 1):
                _, component_y = np.where(labels == component)
                if component_y.size:
                    y_span = max(
                        y_span,
                        float(
                            (component_y.max() - component_y.min() + 1)
                            / max(track_y_span, 1)
                        ),
                    )
            columnar_z, _ = np.where(columnar_section)
            z_reach = (
                float(
                    (columnar_z.max() - track_z_min + 1)
                    / max(track_z_span, 1)
                )
                if columnar_z.size
                else 0.0
            )
        section_pass = bool(
            count
            and equiaxed_share >= MIN_EQUIAXED_SHARE
            and columnar_share >= MIN_COLUMNAR_SHARE
            and ambiguous_share <= MAX_AMBIGUOUS_SHARE
            and y_span >= MIN_EQUIAXED_Y_SPAN_FRACTION
            and z_reach <= MAX_COLUMNAR_Z_REACH_FRACTION
        )
        passes.append(section_pass)
        rows.append(
            {
                "x_index": x_index,
                "x_um": (x_index + 0.5) * spacing_x,
                "track_solid_cells": count,
                "equiaxed_share": equiaxed_share,
                "source_connected_columnar_share": columnar_share,
                "ambiguous_unowned_share": ambiguous_share,
                "largest_equiaxed_y_span_fraction": y_span,
                "columnar_z_reach_fraction": z_reach,
                "section_pass": section_pass,
            }
        )
    run_cells, start, stop = _longest_true_run(passes)
    band_um = run_cells * spacing_x
    summary = {
        "pass": bool(band_um >= MIN_CET_BAND_UM),
        "maximum_passing_band_um": float(band_um),
        "passing_band_x_um": (
            [start * spacing_x, stop * spacing_x] if run_cells else None
        ),
        "track_solid_cell_count": int(np.count_nonzero(track)),
        "equiaxed_cell_count": int(np.count_nonzero(equiaxed)),
        "source_connected_columnar_cell_count": int(np.count_nonzero(columnar)),
        "ambiguous_unowned_cell_count": int(np.count_nonzero(unowned)),
        "criteria": {
            "minimum_equiaxed_share": MIN_EQUIAXED_SHARE,
            "minimum_source_connected_columnar_share": MIN_COLUMNAR_SHARE,
            "maximum_ambiguous_unowned_share": MAX_AMBIGUOUS_SHARE,
            "minimum_equiaxed_y_span_fraction": MIN_EQUIAXED_Y_SPAN_FRACTION,
            "maximum_columnar_z_reach_fraction": MAX_COLUMNAR_Z_REACH_FRACTION,
            "minimum_sustained_band_um": MIN_CET_BAND_UM,
        },
    }
    return summary, rows


def select_radius(radius_rows, parameter_names):
    """Choose the first radius with at least two of three survivors in both sets."""
    names = tuple(parameter_names)
    for radius in sorted({float(row["radius_um"]) for row in radius_rows}):
        rows = [row for row in radius_rows if float(row["radius_um"]) == radius]
        counts = {
            name: sum(
                bool(row["site_pass"])
                for row in rows
                if row["parameter_name"] == name
            )
            for name in names
        }
        if all(counts[name] >= 2 for name in names):
            return radius
    return None
