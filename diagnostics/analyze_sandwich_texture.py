"""Offline Sandwich TAO100 texture diagnostics from retained native XZ labels.

Run from the repository root with ``python -m diagnostics.analyze_sandwich_texture``.
The input bundle contains six retained label maps; no solver is imported or run.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from orix.crystal_map import Phase
from orix.quaternion import symmetry
from orix.vector import Miller, Vector3d

from src.pf.orientations import build_orientation_bank, orientations_from_euler


DONORS = ("mild_cosine", "central_pulse", "constant_300")
INPUT_ROLES = ("u0", "u97", "u100", *DONORS)
STATES = ("Target", "u0", "u97", "u100")
TITLES = ("Target", "Initial u0", "Best u97", "Final u100")
FAMILIES = ((0, 0, 1), (1, 1, 0), (1, 1, 1))
TARGET_KEYS = (
    "schema_version", "target_locked", "donor_names", "source_archives",
    "segment_boundaries_px", "source_windows_xz_px", "translations_xz_px",
    "scale_factors_xz", "feather_width_px", "boundary_extent_xz_um",
)
MARKER_SCALE = 1000.0  # Matplotlib marker area (pt^2) per unit area fraction.


def read_npz(path, keys=None):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in (archive.files if keys is None else keys)}


def validate_inputs(bundle, target):
    np.testing.assert_array_equal(bundle["roles"], INPUT_ROLES)
    if int(bundle["schema_version"]) != 1 or int(target["schema_version"]) != 3:
        raise ValueError("Unsupported input schema")
    if not bool(target["target_locked"]):
        raise ValueError("The target must be the frozen full-domain Sandwich")
    labels = bundle["labels_xz"]
    if labels.shape != (6, 50, 260) or labels.dtype.kind not in "iu":
        raise ValueError("Expected six integer native XZ label maps")
    if labels.min() < 0 or labels.max() >= 20:
        raise ValueError("Labels must index the 20-orientation library")
    np.testing.assert_array_equal(bundle["shape_zyx"], np.tile([50, 100, 260], (6, 1)))
    np.testing.assert_allclose(bundle["spacing_mm"], np.full((6, 3), .002), rtol=0, atol=1e-12)
    np.testing.assert_array_equal(bundle["xz_index"], np.full(6, 50))
    np.testing.assert_array_equal(bundle["candidate_updates"], [0, 97, 100])
    np.testing.assert_array_equal(target["donor_names"], DONORS)
    np.testing.assert_array_equal(target["source_archives"], bundle["source_archives"][3:])
    np.testing.assert_array_equal(target["boundary_extent_xz_um"], [0, 520, 0, 100])
    np.testing.assert_array_equal(target["segment_boundaries_px"], [0, 166, 351, 521])
    np.testing.assert_array_equal(target["source_windows_xz_px"],
                                  [[66, 232, 0, 100], [50, 235, 0, 100], [227, 397, 0, 100]])
    np.testing.assert_array_equal(target["translations_xz_px"], [[-66, 0], [116, 0], [124, 0]])
    np.testing.assert_array_equal(target["scale_factors_xz"], np.ones((3, 2)))
    if int(target["feather_width_px"]) != 4 or float(bundle["anisotropy_epsilon"]) != 0:
        raise ValueError("Frozen feather width or isotropic physics metadata changed")
    if int(bundle["orientation_seed"]) != 1:
        raise ValueError("Unexpected orientation library seed")
    bank = build_orientation_bank(20, seed=1)
    np.testing.assert_allclose(bundle["euler_angles_rad"], bank.euler_angles, rtol=0, atol=1e-12)
    matrices = bundle["sample_to_crystal_matrices"]
    np.testing.assert_allclose(matrices, bank.orientation_matrices, rtol=0, atol=1e-12)
    np.testing.assert_allclose(matrices @ matrices.swapaxes(-1, -2),
                               np.tile(np.eye(3), (20, 1, 1)), rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(matrices), 1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(bundle["orientation_colors"],
                               np.tile(bank.ipf_z_colors, (6, 1, 1)), rtol=0, atol=1e-6)
    return bank


def native_owner(observation_coordinate, size):
    """Exact categorical ownership from retained edge-centered renderer.

    Source: 76017e5, collect_sandwich_donors_2um.morphology_canvas.
    The first and final observation pixels use the adjoining native cell.
    """
    coordinate = np.asarray(observation_coordinate)
    if np.any(coordinate < 0) or np.any(coordinate > 2 * size):
        raise ValueError("Mapped coordinate leaves the donor domain")
    return np.clip(np.floor((coordinate - 1) / 2).astype(np.int64), 0, size - 1)


def target_reference(donor_labels, target):
    """Invert the saved affine observation map at native cell centers.

    The retained donor observation starts at physical x=8 um. Its 1 um
    observation lattice is distinct from the 2 um native PF cell lattice.
    No RGB interpolation or reconstruction of a physical eta state is used.
    """
    nz, nx = donor_labels.shape[1:]
    x, z = 2 * np.arange(nx) + 1, 2 * np.arange(nz) + 1
    cuts = target["segment_boundaries_px"]
    segments = np.searchsorted(cuts[1:], x, side="right")
    source_x = np.empty(nx, np.int64)
    source_z = np.empty((3, nz), np.int64)
    for index in range(3):
        chosen = segments == index
        sx, sz = target["scale_factors_xz"][index]
        tx, tz = target["translations_xz_px"][index]
        xs = (x[chosen] - tx) / sx
        zs = (z - tz) / sz
        x0, x1, z0, z1 = target["source_windows_xz_px"][index]
        if np.any(xs < x0) or np.any(xs >= x1) or np.any(zs < z0) or np.any(zs > z1):
            raise ValueError("Native center is outside its saved donor crop")
        source_x[chosen] = native_owner(xs + 8, nx)
        source_z[index] = native_owner(zs, nz)
    source_z_grid = source_z[segments].T
    reference = donor_labels[segments[None, :], source_z_grid, source_x[None, :]]
    half = int(target["feather_width_px"]) // 2
    feather_pixels = np.concatenate([np.arange(s - half, s + half) for s in cuts[1:-1]])
    excluded_columns = np.unique(native_owner(feather_pixels, nx))
    valid = np.ones((nz, nx), bool)
    valid[:, excluded_columns] = False
    return dict(
        target_orientation_label_xz=reference,
        valid_texture_mask=valid,
        target_donor_index_x=np.asarray(segments, np.int16),
        donor_native_x_index=source_x,
        donor_native_z_index=source_z_grid,
        excluded_native_x_columns=excluded_columns,
        feather_observation_columns=feather_pixels,
        x_centers_um=x, z_centers_um=z,
    )


def populations(labels, valid):
    counts = np.stack([np.bincount(state[valid], minlength=20) for state in labels])
    if not valid.any():
        raise ValueError("Empty texture ROI")
    np.testing.assert_array_equal(counts.sum(axis=1), np.full(len(labels), valid.sum()))
    fractions = counts / valid.sum()
    np.testing.assert_allclose(fractions.sum(axis=1), 1, rtol=0, atol=1e-14)
    return counts, fractions


def pole_locations(orientations, hkl):
    """Cubic family normals in sample coordinates, one pole per +/- pair."""
    family = Miller(hkl=hkl, phase=Phase(point_group=symmetry.Oh)).symmetrise(unique=True).unit
    vectors = orientations.inv().outer(family).data
    # Half-open upper hemisphere: on its equator retain +y, then +x.
    # The frozen library has no exactly equatorial poles, but this also
    # handles identity/axis-aligned fixtures without antipodal double counts.
    x, y, z = np.moveaxis(vectors, -1, 0)
    tolerance = 1e-12
    keep = (z > tolerance) | ((np.abs(z) <= tolerance) &
                              ((y > tolerance) | ((np.abs(y) <= tolerance) & (x > 0))))
    multiplicity = family.size // 2
    np.testing.assert_array_equal(keep.sum(axis=1), np.full(orientations.size, multiplicity))
    indices = np.broadcast_to(np.arange(orientations.size)[:, None], keep.shape)[keep]
    return Vector3d(vectors[keep]), indices, multiplicity


def ipf_locations(orientations, direction):
    return (orientations * Vector3d(direction)).in_fundamental_sector(symmetry.Oh)


def plot_style():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager
    font = font_manager.FontProperties(fname=font_manager.findfont("Arial")).get_name()
    matplotlib.rcParams.update({
        "font.family": font, "font.size": 11, "mathtext.fontset": "custom",
        "mathtext.rm": font, "mathtext.it": font + ":italic", "mathtext.bf": font + ":bold",
        "mathtext.fallback": "stix", "axes.grid": False, "figure.facecolor": "white",
        "xtick.direction": "in", "ytick.direction": "in",
    })


def marker_legend(fig):
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], linestyle="none", marker="o", markersize=np.sqrt(MARKER_SCALE * f),
                      markerfacecolor="#2878ad", markeredgecolor="#202020", markeredgewidth=.35)
               for f in (.01, .05, .10)]
    fig.legend(handles, ("1%", "5%", "10%"), title="Orientation area fraction",
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, .005))


def scatter(ax, vectors, weights):
    order = np.argsort(-weights, kind="stable")
    ax.scatter(vectors[order], s=MARKER_SCALE * weights[order], color="#2878ad",
               edgecolors="#202020", linewidths=.35, clip_on=False)


def save_figure(fig, path):
    import matplotlib.pyplot as plt
    fig.savefig(path, dpi=600, facecolor="white")
    plt.close(fig)


def specimen_labels(ax):
    from matplotlib.axes import Axes
    # Keep labels outside the pole disk so near-equatorial poles stay visible.
    Axes.text(ax, .5, 1.035, "TD (y)", transform=ax.transAxes, ha="center", va="bottom")
    Axes.text(ax, 1.035, .5, "SD (x)", transform=ax.transAxes, ha="left", va="center")


def plot_diagnostics(orientations, fractions, directory):
    plot_style()
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes
    from orix.measure import pole_density_function
    # Import registers the library's standard stereographic and IPF axes.
    from orix import plot  # noqa: F401

    poles = [pole_locations(orientations, hkl) for hkl in FAMILIES]
    fig, axes = plt.subplots(3, 4, figsize=(13, 10.5), subplot_kw={"projection": "stereographic"})
    fig.subplots_adjust(left=.08, right=.94, top=.91, bottom=.12, wspace=.40, hspace=.24)
    for row, (vectors, ids, _) in enumerate(poles):
        for col, ax in enumerate(axes[row]):
            scatter(ax, vectors, fractions[col, ids])
            specimen_labels(ax)
            if row == 0:
                ax.set_title(TITLES[col], pad=32)
        Axes.text(axes[row, 0], -.13, .5, "{" + "".join(map(str, FAMILIES[row])) + "}",
                          transform=axes[row, 0].transAxes, ha="right", va="center", fontsize=13)
    marker_legend(fig)
    save_figure(fig, directory / "sandwich_texture_pf_discrete.png")

    fig, axes = plt.subplots(2, 4, figsize=(13, 6.7),
                             subplot_kw={"projection": "ipf", "symmetry": symmetry.Oh})
    fig.subplots_adjust(left=.09, right=.97, top=.89, bottom=.16, wspace=.24, hspace=.42)
    for row, (direction, label) in enumerate([((0, 0, 1), "IPF-BD"), ((1, 0, 0), "IPF-SD")]):
        vectors = ipf_locations(orientations, direction)
        for col, ax in enumerate(axes[row]):
            scatter(ax, vectors, fractions[col])
            if row == 0:
                ax.set_title(TITLES[col], pad=25)
        Axes.text(axes[row, 0], -.24, .5, label, transform=axes[row, 0].transAxes,
                          ha="right", va="center", fontsize=12)
    marker_legend(fig)
    save_figure(fig, directory / "sandwich_texture_ipf.png")

    densities = []
    for vectors, ids, multiplicity in poles:
        densities.append([pole_density_function(vectors, weights=f[ids] / multiplicity,
                           resolution=1, sigma=5, hemisphere="upper", symmetry=None,
                           log=False, mrd=True) for f in fractions])
    vmax = max(float(hist.max()) for row in densities for hist, _ in row)
    fig, axes = plt.subplots(3, 4, figsize=(13, 10.5), subplot_kw={"projection": "stereographic"})
    fig.subplots_adjust(left=.08, right=.86, top=.91, bottom=.055, wspace=.42, hspace=.27)
    for row in range(3):
        for col, ax in enumerate(axes[row]):
            hist, (x, y) = densities[row][col]
            mesh = ax.pcolormesh(x, y, hist, cmap="viridis", vmin=0, vmax=vmax, shading="flat")
            mesh.set_clip_path(ax.patch)
            specimen_labels(ax)
            if row == 0:
                ax.set_title(TITLES[col], pad=32)
        Axes.text(axes[row, 0], -.13, .5, "{" + "".join(map(str, FAMILIES[row])) + "}",
                          transform=axes[row, 0].transAxes, ha="right", va="center", fontsize=13)
    cax = fig.add_axes((.94, .25, .014, .48))
    fig.colorbar(mesh, cax=cax, label="MRD")
    save_figure(fig, directory / "sandwich_texture_pf_density.png")
    return vmax


def run(input_bundle, target_path, output_dir):
    bundle = read_npz(input_bundle)
    target = read_npz(target_path, TARGET_KEYS)
    bank = validate_inputs(bundle, target)
    reference = target_reference(bundle["labels_xz"][3:], target)
    np.testing.assert_array_equal(reference["excluded_native_x_columns"], [81, 82, 83, 174, 175])
    if reference["valid_texture_mask"].sum() != 12750:
        raise ValueError("Unexpected valid area")
    labels = np.concatenate((reference["target_orientation_label_xz"][None], bundle["labels_xz"][:3]))
    counts, fractions = populations(labels, reference["valid_texture_mask"])
    paths = [output_dir / "numpy/texture_reference.npz", output_dir / "orientation_population.csv"]
    paths += [output_dir / "figures" / f"sandwich_texture_{suffix}.png"
              for suffix in ("pf_discrete", "ipf", "pf_density")]
    if any(path.exists() for path in paths):
        raise FileExistsError("Refusing to overwrite existing texture diagnostics")
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
    orientations = orientations_from_euler(bank.euler_angles)
    vmax = plot_diagnostics(orientations, fractions, output_dir / "figures")
    metadata = dict(
        schema_version=np.int32(1), states=np.asarray(STATES), labels_xz=labels,
        counts=counts, area_fractions=fractions, **reference,
        euler_angles_rad=bank.euler_angles, sample_to_crystal_matrices=bank.orientation_matrices,
        crystal_to_sample_matrices=bank.orientation_matrices.swapaxes(-1, -2),
        orientation_colors=bank.ipf_z_colors, symmetry=np.asarray("Oh / m-3m"),
        euler_convention=np.asarray("Bunge ZXZ; radians; sample-to-crystal"),
        specimen_axes=np.asarray(["x=SD", "y=TD", "z=BD"]),
        roi=np.asarray("Full native XZ including unmelted substrate; shared seam exclusion"),
        input_bundle=np.asarray(str(input_bundle.resolve())), target_archive=np.asarray(str(target_path.resolve())),
        source_archives=bundle["source_archives"], orientation_helper_source=bundle["orientation_helper_source"],
        source_windows_xz_px=target["source_windows_xz_px"], translations_xz_px=target["translations_xz_px"],
        scale_factors_xz=target["scale_factors_xz"], segment_boundaries_px=target["segment_boundaries_px"],
        donor_observation_extent_xz_um=np.array([8, 506, 0, 100]),
        categorical_mapping_source=np.asarray("76017e5: collect_sandwich_donors_2um.py; refine_sandwich_target_2um.py"),
        projection=np.asarray("orix stereographic, upper hemisphere"),
        density_sigma_degrees=np.float64(5), density_resolution_degrees=np.float64(1),
        density_scale_mrd=np.array([0., vmax]), marker_area_scale=np.float64(MARKER_SCALE),
        spacing_mm=bundle["spacing_mm"][0], shape_zyx=bundle["shape_zyx"][0], xz_index=bundle["xz_index"][0],
        anisotropy_epsilon=np.float64(0),
    )
    np.savez_compressed(paths[0], **metadata)
    restored = read_npz(paths[0])
    for key, value in metadata.items():
        np.testing.assert_array_equal(restored[key], value)
        if restored[key].dtype != np.asarray(value).dtype:
            raise ValueError(f"Roundtrip dtype changed: {key}")
    with paths[1].open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("state", "orientation_id", "cell_count", "area_fraction"))
        for state, count, fraction in zip(STATES, counts, fractions, strict=True):
            writer.writerows((state, i, int(count[i]), f"{fraction[i]:.12g}") for i in range(20))
    print(f"Valid cells per state: {reference['valid_texture_mask'].sum()}; shared MRD range: 0–{vmax:.6g}")
    print(f"Outputs: {output_dir.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-bundle", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.input_bundle, args.target, args.output_dir)
