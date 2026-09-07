"""Build a synthetic horizontal-mirror Target from one retained real PF state."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.pf.tasks.stochastic_gradient import mirror_morphology_2um as mirror


def construct_target(source, provenance):
    boundary = mirror.boundary_from_eta_xz(source["eta_xz"])
    target = dict(schema_version=np.asarray(1, np.int32),
                  state_role=np.asarray("synthetic_morphology_target"),
                  label=np.asarray("Mirror Target"), boundary=mirror.flip_x(boundary), source_boundary=boundary,
                  source_archive=np.asarray(provenance["archive"]),
                  provenance_json=np.asarray(json.dumps(provenance)),
                  transform=np.asarray("horizontal mirror along scan direction on native ROI observation"),
                  fixed_observation_bbox=np.asarray(mirror.BBOX, np.int32),
                  boundary_extent_xz_um=np.asarray(mirror.EXTENT, np.float64),
                  mirror_axis_x_um=np.asarray(257., np.float64), boundary_beta=np.asarray(10., np.float32),
                  vgg_vertical_flip=np.asarray(True),
                  source_dominant_roi=mirror.crop_roi(source["dominant_xz"]),
                  dominant_roi=mirror.flip_x(mirror.crop_roi(source["dominant_xz"])),
                  colors=np.asarray(source["colors"]),
                  shape_zyx=np.asarray(mirror.SHAPE, np.int32),
                  spacing_mm=np.asarray(source["spacing_mm"]), xz_index=np.asarray(50, np.int32))
    if "maximum_temperature_xz" in source:
        original = mirror.crop_roi(source["maximum_temperature_xz"])
        liquidus = source["liquidus_temperature"]
        target.update(source_maximum_temperature_roi=original,
                      maximum_temperature_roi=mirror.flip_x(original),
                      liquidus_temperature=np.asarray(liquidus),
                      source_melt_mask_roi=original >= liquidus,
                      melt_mask_roi=mirror.flip_x(original >= liquidus))
    mirror.validate_target(target)
    return target


def plot_target(source, target, directory):
    import matplotlib.pyplot as plt
    from src.pf.tasks.stochastic_gradient.analyze_300w300w_wd_50step_2um import style, save_figure
    style()
    fig, ax = plt.subplots(figsize=(8., 2.2))
    mirror.draw_morphology(ax, source, "Source: full center XZ")
    save_figure(fig, [ax], directory / "source_full_xz.png")
    fig, axes = plt.subplots(2, 2, figsize=(12., 3.5))
    for column, (prefix, label) in enumerate((("source_", "Source"), ("", "Mirror Target"))):
        if "melt_mask_roi" in target:
            fields = dict(dominant_xz=target[f"{prefix}dominant_roi"],
                          melted_xz=target[f"{prefix}melt_mask_roi"], colors=target["colors"])
            mirror.draw_morphology(axes[0, column], fields, label, extent=mirror.EXTENT)
        else:
            axes[0, column].set_visible(False)
        ax = axes[1, column]
        ax.imshow(1 - target[f"{prefix}boundary"], origin="lower", cmap="gray", vmin=0, vmax=1,
                  extent=mirror.EXTENT, interpolation="nearest", aspect="equal")
        ax.set(xlabel=r"$x$ (µm)", ylabel=r"$z$ (µm)", xticks=(8, 257, 506), yticks=(0, 50, 100))
        ax.set_title(f"{label}: soft boundary", loc="left", fontsize=9)
    save_figure(fig, [ax for ax in axes.flat if ax.get_visible()], directory / "source_mirror_target.png")


def build(selection, output_dir):
    from src.pf.tasks.stochastic_gradient.run_local_wd_density_10step_2um import base
    from src.pf.vgg_design.local_wd_density_loss import LocalWassersteinDensity

    source = mirror.load_source(selection, full=True)
    provenance = mirror.source_provenance(selection, source)
    target = construct_target(source, provenance)
    visual = LocalWassersteinDensity(target["boundary"][None])
    with visual.torch.no_grad():
        raw_wd, raw_density, density_scales = visual.raw_terms(visual.torch.tensor(target["source_boundary"][None]))
        self_wd, self_density, _ = visual.raw_terms(visual.torch.tensor(target["boundary"][None]))
    scores = dict(source_vs_mirror_wd=float(raw_wd), source_vs_mirror_density=float(raw_density),
                  density_by_scale=[float(x) for x in density_scales],
                  target_self_wd=float(self_wd), target_self_density=float(self_density))
    if not all(np.isfinite(v) for v in (float(raw_wd), float(raw_density), float(self_wd), float(self_density))):
        raise RuntimeError("STOP: nonfinite Target precheck")
    if float(raw_wd) <= 1.e-6 or float(raw_density) <= 1.e-6:
        raise RuntimeError(f"STOP: Source/mirror nearly indistinguishable: {scores}")
    if abs(float(self_wd)) > 1.e-6 or abs(float(self_density)) > 1.e-6:
        raise RuntimeError("STOP: Target self loss is not zero")
    output_dir.mkdir(parents=True, exist_ok=False)
    for name in ("numpy", "figures", "reports"):
        (output_dir / name).mkdir()
    retained = {k: np.asarray(source[k]) for k in
                ("eta", "shape_zyx", "spacing_mm", "xz_index", "colors")}
    for key in ("maximum_temperature", "liquidus_temperature", "process", "P_active", "fixed_velocity_mm_per_s"):
        if key in source:
            retained[key] = np.asarray(source[key])
    retained.update(schema_version=np.asarray(1, np.int32), state_role=np.asarray("source"),
                    seed=np.asarray(selection["seed"], np.int32), label=np.asarray(selection["label"]),
                    boundary=target["source_boundary"], provenance_json=np.asarray(json.dumps(provenance)))
    base._atomic_savez(output_dir / "numpy/source.npz", **retained)
    base._atomic_savez(output_dir / "numpy/source_projection.npz",
        schema_version=np.asarray(1, np.int32), state_role=np.asarray("source_projection"),
        source_archive=np.asarray(str(output_dir / "numpy/source.npz")),
        **{key: source[key] for key in ("dominant_xz", "melted_xz", "colors")})
    base._atomic_savez(output_dir / "numpy/mirror_target.npz", **target)
    mirror.validate_target(mirror.read(output_dir / "numpy/mirror_target.npz"))
    base._atomic_json(output_dir / "reports/target.json", dict(
        kind="synthetic morphology target", source=provenance, transform=str(target["transform"]),
        formal_extent_xz_um=mirror.EXTENT, mirror_axis_x_um=257., scores=scores,
        loss_settings=visual.metadata, pf_calls=0, target_control_available=False,
        melt_metrics="hard IoU and Dice on matching mirrored native cell-centered ROI; evaluation only"))
    plot_target(source, target, output_dir / "figures")
    print(json.dumps(dict(target=str(output_dir / "numpy/mirror_target.npz"), **scores)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    build(json.loads(args.selection_json.read_text()), args.output_dir)


if __name__ == "__main__":
    main()
