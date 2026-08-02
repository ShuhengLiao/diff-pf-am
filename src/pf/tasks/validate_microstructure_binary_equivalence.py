"""Validate differentiable descriptors against independent binary references."""

import argparse
from datetime import datetime
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from src.pf.microstructure.descriptors_lineal import (
    axis_cld,
    directional_cld,
    make_line_geometry,
)
from src.pf.microstructure.descriptors_orientation import (
    curvature_statistics,
    structure_tensor_moments,
)
from src.pf.microstructure.descriptors_scalar import intercept_statistics
from src.pf.microstructure.edge_fields import edge_fields_from_orientation_ids
from src.pf.microstructure.render import (
    render_cell_field,
    render_edge_fields,
    rendered_spacing,
)
from src.pf.tasks.analyze_vgg_boundary_statistics import (
    boundary_orientation_pdf,
    global_boundary_intercept_density,
)
from src.pf.tasks.microstructure_binary_reference import (
    hard_axis_cld,
    hard_directional_cld,
    hard_intercept_statistics,
)


STRICT_ABSOLUTE_TOLERANCE = 1.0e-5
AXIS_CLD_WASSERSTEIN_TOLERANCE = 2.0e-3
LEGACY_DENSITY_RELATIVE_TOLERANCE = 0.06
ORIENTATION_ANGLE_TOLERANCE_DEGREES = 5.0
CURVATURE_RELATIVE_TOLERANCE = 0.2
DIRECTIONAL_CLD_WASSERSTEIN_TOLERANCE = 4.0


def _fixtures(size):
    rows, columns = np.indices((size, size))
    vertical = np.zeros((size, size), np.int32)
    vertical[:, size // 2 :] = 1
    grid = (rows // 8) * 10 + columns // 8
    diagonal = (columns > rows).astype(np.int32)
    radius = size // 4
    circle = (
        (rows - size // 2) ** 2 + (columns - size // 2) ** 2 <= radius**2
    ).astype(np.int32)
    return {
        "vertical": vertical,
        "grid": grid.astype(np.int32),
        "diagonal": diagonal,
        "circle": circle,
    }, radius


def _relative_error(candidate, target):
    return abs(float(candidate) - float(target)) / max(abs(float(target)), 1.0e-12)


def _axial_summary(bin_centers_degrees, probability):
    probability = np.asarray(probability, dtype=np.float64)
    moment = np.sum(
        probability
        * np.exp(2.0j * np.deg2rad(np.asarray(bin_centers_degrees)))
    )
    return {
        "angle_degrees": float(0.5 * np.rad2deg(np.angle(moment)) % 180.0),
        "magnitude": float(abs(moment)),
    }


def _angle_error(left, right):
    difference = abs(float(left) - float(right)) % 180.0
    return min(difference, 180.0 - difference)


def _default_output_directory():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("data/local_results") / f"{timestamp}_binary_descriptor_validation"


def run(output_directory, *, size=41, spacing=(1.0, 1.0)):
    output_directory = Path(output_directory)
    reports_directory = output_directory / "reports"
    numpy_directory = output_directory / "numpy"
    reports_directory.mkdir(parents=True, exist_ok=True)
    numpy_directory.mkdir(parents=True, exist_ok=True)

    fixtures, circle_radius = _fixtures(size)
    roi = np.ones((size, size), dtype=bool)
    render_shape = (2 * size + 1, 2 * size + 1)
    render_roi = np.ones(render_shape, dtype=bool)
    render_spacing = rendered_spacing(spacing)
    geometry = make_line_geometry(render_roi, render_spacing)
    bin_centers = np.arange(1, 41, dtype=np.float32)

    report = {
        "schema_version": 1,
        "configuration": {
            "size": size,
            "cell_spacing": list(spacing),
            "rendered_spacing": list(render_spacing),
            "bin_centers": bin_centers.tolist(),
            "bandwidth": 1.0,
            "strict_absolute_tolerance": STRICT_ABSOLUTE_TOLERANCE,
            "axis_cld_wasserstein_tolerance": AXIS_CLD_WASSERSTEIN_TOLERANCE,
            "legacy_density_relative_tolerance": (
                LEGACY_DENSITY_RELATIVE_TOLERANCE
            ),
            "orientation_angle_tolerance_degrees": (
                ORIENTATION_ANGLE_TOLERANCE_DEGREES
            ),
            "curvature_relative_tolerance": CURVATURE_RELATIVE_TOLERANCE,
            "directional_cld_wasserstein_tolerance": (
                DIRECTIONAL_CLD_WASSERSTEIN_TOLERANCE
            ),
        },
        "cases": {},
    }
    arrays = {}
    strict_pass = True
    compatibility_pass = True
    proxy_pass = True

    for case_name, orientation_ids in fixtures.items():
        fields = edge_fields_from_orientation_ids(orientation_ids, roi)
        differentiable_scalar = intercept_statistics(fields, spacing)
        hard_scalar = hard_intercept_statistics(orientation_ids, roi, spacing)
        scalar_errors = {}
        for name in (
            "count_axis0",
            "count_axis1",
            "length_axis0",
            "length_axis1",
            "density",
            "agi_axis0",
            "agi_axis1",
        ):
            if name.startswith("agi") and not hard_scalar[
                "valid_" + name.removeprefix("agi_")
            ]:
                continue
            scalar_errors[name] = abs(
                float(getattr(differentiable_scalar, name)) - hard_scalar[name]
            )
        scalar_pass = bool(
            max(scalar_errors.values(), default=0.0)
            <= STRICT_ABSOLUTE_TOLERANCE
        )

        differentiable_axis = axis_cld(
            fields,
            spacing,
            bin_centers=jnp.asarray(bin_centers),
            bandwidth=1.0,
        )
        hard_axis = hard_axis_cld(
            orientation_ids, roi, spacing, bin_centers, bandwidth=1.0
        )
        axis_wasserstein = {}
        for axis in (0, 1):
            differentiable_cdf = np.cumsum(
                np.asarray(getattr(differentiable_axis, f"axis{axis}")[0])
            )
            hard_cdf = np.cumsum(hard_axis[f"axis{axis}"][0])
            axis_wasserstein[f"axis{axis}"] = float(
                np.sum(np.abs(differentiable_cdf - hard_cdf))
            )
        axis_pass = bool(
            max(axis_wasserstein.values())
            <= AXIS_CLD_WASSERSTEIN_TOLERANCE
        )

        rendered = render_edge_fields(fields)
        rendered_boundary = np.asarray(rendered.union)
        rendered_support = np.asarray(render_cell_field(fields.cell_weight))
        binary_boundary = rendered_boundary > 0.5
        binary_support = rendered_support > 0.5
        legacy_density = global_boundary_intercept_density(
            binary_boundary,
            binary_support,
            pixel_size_um=render_spacing[0],
        )
        legacy_density_relative_error = _relative_error(
            legacy_density, differentiable_scalar.density
        )
        legacy_density_pass = bool(
            legacy_density_relative_error <= LEGACY_DENSITY_RELATIVE_TOLERANCE
        )

        differentiable_directional = directional_cld(
            jnp.asarray(rendered_boundary),
            jnp.asarray(rendered_support),
            geometry,
            bin_centers=jnp.asarray(bin_centers),
            bandwidth=1.0,
        )
        hard_directional = hard_directional_cld(
            binary_boundary,
            binary_support,
            geometry,
            bin_centers,
            bandwidth=1.0,
        )
        directional_wasserstein = np.sum(
            np.abs(
                np.asarray(differentiable_directional.grouped_count_cdf)
                - hard_directional["grouped_count_cdf"]
            ),
            axis=-1,
        )
        hybrid_wasserstein = directional_wasserstein.copy()
        hybrid_wasserstein[0] = axis_wasserstein["axis1"]
        hybrid_wasserstein[3] = axis_wasserstein["axis0"]
        hybrid_cld_pass = bool(
            hybrid_wasserstein.max()
            <= DIRECTIONAL_CLD_WASSERSTEIN_TOLERANCE
        )

        tensor = structure_tensor_moments(
            rendered.union,
            render_cell_field(fields.cell_weight),
            render_spacing,
            smoothing_sigma=1.0,
            tensor_sigma=2.0,
        )
        centers, orientation_probability = boundary_orientation_pdf(
            binary_boundary, binary_support
        )
        hard_orientation = _axial_summary(centers, orientation_probability)
        differentiable_orientation = {
            "angle_degrees": float(
                0.5
                * np.rad2deg(
                    np.arctan2(
                        float(tensor.moment_imag), float(tensor.moment_real)
                    )
                )
                % 180.0
            ),
            "magnitude": float(tensor.moment_magnitude),
        }
        orientation_error = _angle_error(
            hard_orientation["angle_degrees"],
            differentiable_orientation["angle_degrees"],
        )
        orientation_valid = bool(
            hard_orientation["magnitude"] > 0.2
            and differentiable_orientation["magnitude"] > 0.2
        )
        orientation_pass = bool(
            not orientation_valid
            or orientation_error <= ORIENTATION_ANGLE_TOLERANCE_DEGREES
        )

        case_report = {
            "strict_face": {
                "errors": scalar_errors,
                "pass": scalar_pass,
            },
            "raw_axis_cld": {
                "wasserstein": axis_wasserstein,
                "pass": axis_pass,
            },
            "legacy_density": {
                "raw_face_value": float(differentiable_scalar.density),
                "legacy_rendered_value": float(legacy_density),
                "relative_error": legacy_density_relative_error,
                "pass": legacy_density_pass,
            },
            "rendered_directional_cld_proxy": {
                "wasserstein_by_angle": directional_wasserstein.tolist(),
                "status": "diagnostic_only",
                "note": (
                    "The 0 and 90 degree rendered values include digital lines "
                    "coincident with a boundary; production uses raw face CLD "
                    "for those two directions."
                ),
            },
            "hybrid_directional_cld_proxy": {
                "wasserstein_by_angle": hybrid_wasserstein.tolist(),
                "axis_source": {
                    "0_degrees": "raw_axis1_faces",
                    "90_degrees": "raw_axis0_faces",
                    "other_angles": "rendered_union",
                },
                "pass": hybrid_cld_pass,
            },
            "orientation_proxy": {
                "hard": hard_orientation,
                "differentiable": differentiable_orientation,
                "angle_error_degrees": orientation_error,
                "valid": orientation_valid,
                "pass": orientation_pass,
            },
        }
        if case_name == "circle":
            curvature = curvature_statistics(
                fields,
                spacing,
                bin_centers=jnp.linspace(0.0, 0.5, 51),
                bandwidth=0.01,
                gradient_epsilon=1.0e-3,
                smoothing_sigma=1.5,
            )
            target_curvature = 1.0 / (circle_radius * spacing[0])
            curvature_relative_error = _relative_error(
                curvature.mean_absolute_curvature, target_curvature
            )
            curvature_pass = bool(
                curvature_relative_error <= CURVATURE_RELATIVE_TOLERANCE
            )
            case_report["curvature_proxy"] = {
                "differentiable_value": float(
                    curvature.mean_absolute_curvature
                ),
                "hard_geometric_value": target_curvature,
                "relative_error": curvature_relative_error,
                "pass": curvature_pass,
            }
            proxy_pass = proxy_pass and curvature_pass

        report["cases"][case_name] = case_report
        strict_pass = strict_pass and scalar_pass and axis_pass
        compatibility_pass = compatibility_pass and legacy_density_pass
        proxy_pass = proxy_pass and orientation_pass and hybrid_cld_pass
        arrays[f"{case_name}_differentiable_directional_cdf"] = np.asarray(
            differentiable_directional.grouped_count_cdf
        )
        arrays[f"{case_name}_hard_directional_cdf"] = hard_directional[
            "grouped_count_cdf"
        ]

    report["strict_pass"] = bool(strict_pass)
    report["compatibility_pass"] = bool(compatibility_pass)
    report["proxy_pass"] = bool(proxy_pass)
    report["overall_pass"] = bool(
        strict_pass and compatibility_pass and proxy_pass
    )
    report_path = reports_directory / "report.json"
    numpy_path = numpy_directory / "curves.npz"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(numpy_path, **arrays)
    print(report_path.resolve())
    print(numpy_path.resolve())
    if not strict_pass:
        raise SystemExit(1)
    return report


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--size", type=int, default=41)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    run(
        arguments.output_dir or _default_output_directory(),
        size=arguments.size,
    )
