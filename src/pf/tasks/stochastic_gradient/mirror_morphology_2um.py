"""Observation archives and the frozen 800 W mirror-design controller."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

POWER_SCALE_W = 800.0
INITIAL_POWER_W = 150.0
N_UPDATES = 50
MILESTONES = (0, 1, 10, 20, 30, 40, 50)
SHAPE = (50, 100, 260)
BBOX = (0, 50, 4, 253)
BOUNDARY_SHAPE = (101, 499)
EXTENT = (8., 506., 0., 100.)
# FP32 basis reduction at 800 W differs by up to two ULPs across CPU backends.
POWER_ATOL_W = 2.e-4


def read(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def basis_data(num_coefficients=12):
    from src.pf.tasks.stochastic_gradient.diagnose_bspline_time_control_2um import _build_basis
    tau, knots, basis, greville = _build_basis(num_coefficients)
    return dict(basis_tau=tau, knots=knots, basis_matrix=basis.astype(np.float32), greville=greville)


def initial_q(num_coefficients=12):
    return np.full(num_coefficients, INITIAL_POWER_W / POWER_SCALE_W, np.float32)


def power_from_q(basis, q):
    """JAX operations also make the power scale part of the differentiated path."""
    import jax.numpy as jnp
    return jnp.float32(POWER_SCALE_W) * (jnp.asarray(basis, jnp.float32) @ q)


def flip_x(value):
    return np.ascontiguousarray(np.asarray(value)[:, ::-1])


def crop_roi(value):
    z0, z1, x0, x1 = BBOX
    return np.asarray(value)[z0:z1, x0:x1]


def boundary_from_eta_xz(eta_xz):
    from src.pf.tasks.stochastic_gradient.run_bspline_dists_region_vgg_10step_2um import boundary_from_xz
    if eta_xz.shape[:2] != (50, 260) or eta_xz.dtype != np.float32:
        raise ValueError("source needs native FP32 2 um eta on the full center XZ")
    return boundary_from_xz(eta_xz, BBOX, 10.)


def load_source(spec, *, full=False):
    """Use projected arrays for selection; only real eta can build the Target."""
    archive_path = Path(spec["archive"])
    if not archive_path.is_file():
        raise FileNotFoundError(archive_path)
    preview = None
    if spec.get("preview_archive"):
        preview = read(spec["preview_archive"])
    if preview is not None and not full:
        index = int(spec["preview_index"])
        return dict(dominant_xz=preview["dominant"][index], melted_xz=preview["melted"][index],
                    colors=preview["colors"], process=preview["processes"][index],
                    shape_zyx=preview["shape_zyx"], spacing_mm=preview["spacing_mm"])
    with np.load(archive_path, allow_pickle=False) as archive:
        prefixed = spec.get("archive_format") == "prefixed_target_v1"
        eta_key = "target_eta" if prefixed else "eta"
        state = {key: archive[key] for key in archive.files if key != eta_key}
        if "dominant_xz" not in state or full:
            state["eta"] = archive[eta_key]
    if prefixed:
        for old, new in (("target_maximum_temperature", "maximum_temperature"),
                         ("target_P_active", "P_active"), ("target_P_visual", "P_visual")):
            if old in state:
                state[new] = state.pop(old)
    index = spec.get("state_index")
    if index is not None:
        index = int(index)
        state["eta"] = state["eta"][index]
        state["maximum_temperature"] = state["maximum_temperature"][index]
        state["process"] = state["processes"][index]
    if "colors" not in state:
        if "orientation_colors" in state:
            state["colors"] = state["orientation_colors"]
        elif preview is not None:
            state["colors"] = preview["colors"]
        elif "orientation_color_seed" in spec:
            from src.pf.orientations import build_orientation_bank
            state["colors"] = np.asarray(build_orientation_bank(
                state["eta"].shape[-1], seed=int(spec["orientation_color_seed"])).ipf_z_colors)
        else:
            raise ValueError("source archive has no orientation colors")
    if tuple(state["shape_zyx"]) != SHAPE:
        raise ValueError("source is not the native 520 x 200 x 100 um / 2 um grid")
    np.testing.assert_allclose(state["spacing_mm"], [.002] * 3, rtol=0, atol=1.e-12)
    if int(state["xz_index"]) != 50:
        raise ValueError("source is not the full center XZ")
    if "eta" in state:
        eta = state["eta"]
        if eta.shape != (int(np.prod(SHAPE)), len(state["colors"])) or eta.dtype != np.float32:
            raise ValueError(f"source eta shape/dtype: {eta.shape}/{eta.dtype}")
        if not np.isfinite(eta).all():
            raise ValueError("source eta contains NaN/Inf")
        state["eta_xz"] = eta.reshape((*SHAPE, -1))[:, 50]
        state["dominant_xz"] = state["eta_xz"].argmax(axis=-1)
    if "maximum_temperature" in state:
        maximum = state["maximum_temperature"]
        if maximum.shape != (int(np.prod(SHAPE)),) or not np.isfinite(maximum).all():
            raise ValueError("invalid source maximum_temperature")
        state["maximum_temperature_xz"] = maximum.reshape(SHAPE)[:, 50]
        state["melted_xz"] = state["maximum_temperature_xz"] >= float(state["liquidus_temperature"])
    if preview is not None and full:
        index = int(spec["preview_index"])
        np.testing.assert_array_equal(state["dominant_xz"], preview["dominant"][index])
        np.testing.assert_array_equal(state["melted_xz"], preview["melted"][index])
        np.testing.assert_array_equal(state["process"], preview["processes"][index])
    return state


def morphology_fields(dominant, melted, colors):
    from src.pf.tasks.stochastic_gradient.run_hard_v2_pv_cet_map_5um import hard_orientation_boundary
    dominant, melted = np.asarray(dominant), np.asarray(melted, bool)
    rgb = np.ones((*dominant.shape, 3), np.float32)
    rgb[melted] = np.asarray(colors)[dominant[melted]]
    alpha = np.asarray(hard_orientation_boundary(dominant, np.ones_like(melted)))
    rgba = np.zeros((*alpha.shape, 4), np.float32)
    rgba[..., 3] = alpha
    return rgb, rgba


def draw_morphology(ax, state, label, *, extent=(0., 520., 0., 100.)):
    for field in morphology_fields(state["dominant_xz"], state["melted_xz"], state["colors"]):
        ax.imshow(field, origin="lower", interpolation="nearest", extent=extent, aspect="equal")
    ax.set(xlim=extent[:2], ylim=extent[2:], xlabel=r"$x$ (µm)", ylabel=r"$z$ (µm)",
           xticks=(extent[0], (extent[0] + extent[1]) / 2, extent[1]), yticks=(0, 50, 100))
    ax.set_title(label, loc="left", fontsize=9, pad=5)


def independent_metrics(boundary, maximum_xz, target):
    values = dict(boundary_mse=float(np.mean((np.asarray(boundary, np.float64) - target["boundary"]) ** 2)),
                  mirror_melt_iou=None, mirror_melt_dice=None)
    if "melt_mask_roi" in target:
        candidate = crop_roi(maximum_xz) >= float(target["liquidus_temperature"])
        reference = target["melt_mask_roi"]
        intersection = int(np.count_nonzero(candidate & reference))
        union = int(np.count_nonzero(candidate | reference))
        total = int(np.count_nonzero(candidate)) + int(np.count_nonzero(reference))
        values.update(mirror_melt_iou=intersection / union if union else 1.,
                      mirror_melt_dice=2 * intersection / total if total else 1.)
    return values


def validate_target(target):
    if int(target["schema_version"]) != 1 or str(target["state_role"]) != "synthetic_morphology_target":
        raise ValueError("not a synthetic mirror target archive")
    for key in ("boundary", "source_boundary"):
        image = target[key]
        if image.shape != BOUNDARY_SHAPE or image.dtype != np.float32 or not np.isfinite(image).all():
            raise ValueError(f"invalid {key}")
    np.testing.assert_array_equal(target["boundary"], flip_x(target["source_boundary"]))
    np.testing.assert_array_equal(target["fixed_observation_bbox"], BBOX)
    np.testing.assert_array_equal(target["boundary_extent_xz_um"], EXTENT)
    if float(target["boundary_beta"]) != 10. or not bool(target["vgg_vertical_flip"]):
        raise ValueError("changed target observation")
    if any(key in target for key in ("q", "P_active", "power_W", "eta", "nucleation_history")):
        raise ValueError("synthetic target must not have a fictional physical state/control")
    if "melt_mask_roi" in target:
        if target["melt_mask_roi"].shape != (50, 249) or target["melt_mask_roi"].dtype != bool:
            raise ValueError("invalid target melt observation")
        np.testing.assert_array_equal(target["melt_mask_roi"], flip_x(target["source_melt_mask_roi"]))


def source_provenance(spec, state):
    result = dict(spec)
    for key in ("process", "P_active", "fixed_velocity_mm_per_s", "target_seed", "seed", "source_commit"):
        if key in state:
            result[key] = np.asarray(state[key]).tolist()
    result["archive"] = str(Path(spec["archive"]).resolve())
    return result
