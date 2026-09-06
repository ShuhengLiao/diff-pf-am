"""CPU-only image checks and retained-state evaluation for two visual losses."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path

import numpy as np

from src.pf.tasks.stochastic_gradient import analyze_bspline_vgg_robustness_2um as old

RUNS = {"dists": "01_cuhk100_dists_190w", "region_vgg": "02_cuhk100_region_vgg_190w"}


def implementation_checks(visual, target, candidate):
    import jax
    import jax.numpy as jnp
    torch = visual.torch
    identity = visual.evaluate(target)
    if abs(float(identity["total"])) > 1e-6:
        raise AssertionError(f"self comparison is not zero: {identity}")
    x = torch.tensor(candidate, requires_grad=True)
    direct, _ = visual.evaluate_torch(x)
    direct_gradient = torch.autograd.grad(direct, x)[0].detach().numpy()
    (value, auxiliary), gradient = jax.jit(jax.value_and_grad(visual.loss, has_aux=True))(jnp.asarray(candidate))
    np.testing.assert_allclose(value, float(direct.detach()), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(gradient, direct_gradient, rtol=1e-6, atol=1e-8)
    if not np.isfinite(direct_gradient).all() or not np.linalg.norm(direct_gradient) > 0:
        raise AssertionError("candidate gradient must be finite and nonzero")
    report = {"passed": True, "identity_loss": float(identity["total"]),
              "candidate_loss": float(value), "image_gradient_l2": float(np.linalg.norm(direct_gradient)),
              "bridge_gradient_max_abs_error": float(np.max(np.abs(np.asarray(gradient) - direct_gradient))),
              "all_model_parameters_frozen": all(not p.requires_grad for p in visual.model.parameters())}
    if not report["all_model_parameters_frozen"]:
        raise AssertionError("model parameters must be frozen")
    if visual.kind == "dists":
        x = torch.tensor(candidate, requires_grad=True)
        # A clone bypasses only the fixed-target cache; official forward/formula are identical.
        uncached = visual.model(visual.prepare(x), visual.model.fixed_target.clone(),
                                require_grad=True, batch_average=True)
        uncached_gradient = torch.autograd.grad(uncached, x)[0].detach().numpy()
        np.testing.assert_allclose(float(uncached.detach()), float(value), rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(uncached_gradient, direct_gradient, rtol=1e-6, atol=1e-8)
        report["cached_vs_official_uncached_gradient_max_abs_error"] = float(np.max(np.abs(uncached_gradient - direct_gradient)))
    else:
        from src.pf.vgg_design.dists_region_loss import region_slices
        from src.pf.vgg_design.vgg_bridge import _extract_features
        with torch.no_grad():
            features = _extract_features(visual.model, visual.prepare(torch.tensor(candidate)))
        report["region_position_counts"] = {name: [(z.stop - z.start) * (x.stop - x.start)
                                                    for z, x in region_slices(*f.shape[-2:])]
                                            for name, f in features.items()}
        np.testing.assert_allclose(float(value), 2., rtol=1e-6, atol=1e-6)
    return report


def translated(image, axis, shift=2):
    padding = [(0, 0), (0, 0)]
    padding[axis] = (shift, 0)
    padded = np.pad(image, padding, mode="reflect")
    return padded[:image.shape[0], :image.shape[1]].copy()


def collect_images(args, cfg, target_boundary):
    probe = args.diagnostic_root or old.unique_diagnostic(args.ab_root, "145138")
    geometry = args.geometry_root or old.unique_diagnostic(args.ab_root, "155735")
    previous = args.robustness_root or old.unique_diagnostic(args.ab_root, "171807")
    paths = sorted(p for p in (probe / "numpy").glob("*.npz")
                   if p.stem == "u0" or p.stem.startswith(("adam_A_", "target_fit_")))
    paths.append(geometry / "numpy/geometry_adam.npz")
    images, sources = {}, {}
    for p in paths:
        images[p.stem] = old.boundary(old.arrays(p), cfg)
        sources[p.stem] = {"kind": "retained_simulation", "path": str(p)}
    for kind, folder in old.RUNS.items():
        for p in sorted((previous / folder / "numpy").glob("u[0-9][0-9].npz")):
            if p.stem == "u00":
                continue  # Same common initial state, already included as u0.
            name = f"previous_{kind}_{p.stem}"
            images[name] = old.boundary(old.arrays(p), cfg)
            sources[name] = {"kind": "retained_simulation", "path": str(p)}
    from scipy.ndimage import gaussian_filter
    synthetic = {"target_self": target_boundary,
                 "target_shift_x_2px": translated(target_boundary, 1),
                 "target_shift_z_2px": translated(target_boundary, 0),
                 "target_horizontal_flip": target_boundary[:, ::-1].copy(),
                 "u0_half_contrast": images["u0"] * np.float32(.5),
                 "u0_blur_sigma2": gaussian_filter(images["u0"], sigma=2, mode="reflect")}
    images.update(synthetic)
    sources.update({name: {"kind": "scoring_transform" if name != "target_self" else "frozen_target"}
                    for name in synthetic})
    return images, sources


def figure_style():
    import matplotlib as mpl
    mpl.use("Agg")
    from matplotlib import font_manager
    font = font_manager.FontProperties(fname=font_manager.findfont("Arial", fallback_to_default=True)).get_name()
    mpl.rcParams.update({"font.family": font, "font.size": 9, "mathtext.fontset": "custom",
                         "mathtext.rm": font, "mathtext.it": font + ":italic", "mathtext.bf": font + ":bold",
                         "mathtext.fallback": "stix", "axes.grid": False, "axes.facecolor": "white"})


def save_figure(fig, axes, path):
    import matplotlib.pyplot as plt
    from figures.icces_figs.plot_style import apply_relative_frame_style
    for ax in np.ravel(axes):
        ax.tick_params(direction="in", top=False, right=False)
        for spine in ax.spines.values():
            spine.set_visible(True)
    fig.tight_layout()
    apply_relative_frame_style(np.ravel(axes))
    fig.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_preflight(output, images, scores):
    figure_style()
    import matplotlib.pyplot as plt
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    names = ["target_self", "target_shift_x_2px", "target_shift_z_2px", "target_horizontal_flip", "u0",
             "u0_half_contrast", "u0_blur_sigma2", "geometry_adam"]
    names += [n for n in images if n.startswith("target_fit_") and "plus" in n][:1]
    names += [n for n in ("previous_gaussian_u10", "previous_avgpool_u10") if n in images]
    fig, axes = plt.subplots(len(names), 1, figsize=(9.0, len(names) * 1.15))
    for ax, name in zip(axes, names):
        ax.imshow(1 - images[name], origin="lower", cmap="gray", vmin=0, vmax=1, aspect="equal")
        ax.set_xticks([]); ax.set_yticks([])
        label = name.replace("_", " ")
        if name in ("target_shift_x_2px", "target_shift_z_2px", "target_horizontal_flip", "u0_half_contrast", "u0_blur_sigma2"):
            label += " [scoring test]"
        values = " | ".join(f"{k}: {scores[k][name]['total']:.5g}" for k in RUNS if k in scores)
        ax.text(0, 1.04, f"{label}    {values}", transform=ax.transAxes, va="bottom", fontsize=9)
    save_figure(fig, axes, figures / "image_scoring_check.png")


def preflight(args, cfg, target_boundary):
    from src.pf.vgg_design.dists_region_loss import VisualLoss
    images, sources = collect_images(args, cfg, target_boundary)
    shared = args.output_dir / "shared"
    shared.mkdir(parents=True, exist_ok=True)
    destination = shared / "preflight_scores.json"
    if destination.exists():
        raise FileExistsError(destination)
    np.savez_compressed(shared / "target_boundary.npz", boundary=target_boundary)
    np.savez_compressed(shared / "fit_power.npz", fit_power_W=old.load_fit_power(args))
    report = {"physical_forward_calls": 0, "sources": sources, "variants": {},
              "metadata": {}, "implementation_checks": {}}
    rows = []
    for kind in RUNS:
        visual = None
        try:
            visual = VisualLoss(kind, target_boundary[None], images["u0"][None])
            report["metadata"][kind] = visual.metadata
            report["implementation_checks"][kind] = implementation_checks(visual, target_boundary[None], images["u0"][None])
            scores = {name: {k: float(v) for k, v in visual.evaluate(image[None]).items()}
                      for name, image in images.items()}
            report["variants"][kind] = scores
            rows += [{"variant": kind, "image": name, "image_kind": sources[name]["kind"], **score}
                     for name, score in scores.items()]
        except Exception as error:
            report["implementation_checks"][kind] = {"passed": False, "error": f"{type(error).__name__}: {error}"}
        old.write_json(destination, report)
        del visual
        gc.collect()
    old.write_csv(shared / "preflight_scores.csv", rows)
    plot_preflight(args.output_dir, images, report["variants"])
    print(json.dumps(report, allow_nan=False))


def final(args, cfg, target, target_boundary, *, runs=None):
    runs = RUNS if runs is None else runs
    fit_power = old.load_fit_power(args)
    old.configure(target_boundary, "original")
    rows, summary, series = [], {}, {}
    for kind, folder in runs.items():
        root = args.output_dir / folder
        states = [old.arrays(p) for p in sorted((root / "numpy").glob("u[0-9][0-9].npz"))]
        if not states:
            summary[kind] = {"states_available": 0, "status": "no_optimization_state"}
            continue
        if [int(s["update"]) for s in states] != list(range(len(states))):
            raise ValueError("retained states must be contiguous from u0")
        losses = np.asarray([float(s["total_loss"]) for s in states])
        powers = np.stack([s["power_W"] for s in states])
        qs = np.stack([s["q"] for s in states])
        updates = old.read_csv(root / "reports/updates.csv")
        gradients = np.asarray([[float(r[f"gradient_q_{i:02d}"]) for i in range(1, 13)] for r in updates])
        for state, loss in zip(states, losses):
            image = old.boundary(state, cfg)
            rows.append({"variant": kind, "update": int(state["update"]), "training_loss": float(loss),
                         **{k: float(state[k]) for k in ("dists_loss", "S_region", "C_region", "S_region_normalized",
                                                        "C_region_normalized", "weighted_style", "weighted_content") if k in state},
                         **{f"original_vgg_{k}": v for k, v in old.score(image, cfg).items()},
                         **old.independent_metrics(state, image, target, target_boundary, cfg, fit_power),
                         "P_front_mean_W": float(state["power_W"][:67].astype(np.float64).mean()),
                         "P_back_mean_W": float(state["power_W"][67:].astype(np.float64).mean())})
        summary[kind] = old.trajectory_statistics(losses, powers, gradients, qs)
        software = json.loads((root / "reports/summary.json").read_text())
        archive = root / "numpy/morphology_forward_states.npz"
        summary[kind].update(software=software, morphology_archive_available=archive.exists(),
                             status=old.run_status(software, len(states), archive.exists(), (root / "reports/failure.json").exists()))
        recovery_path = root / "reports/archive_recovery.json"
        if recovery_path.exists():
            recovery = json.loads(recovery_path.read_text())
            summary[kind]["archive_recovery"] = recovery
            if archive.exists() and recovery.get("complete"):
                summary[kind]["status"] = "complete_after_archive_recovery"
        series[kind] = {"loss": losses, "power": powers}
    reports = args.output_dir / "reports"
    reports.mkdir(exist_ok=True)
    old.write_csv(reports / "independent_metrics.csv", rows)
    old.write_json(reports / "comparison.json", summary)
    if series:
        old.plot_results(args.output_dir, series, target["P_active"])
        plot_morphology(args.output_dir, runs=runs)
        plot_common_metrics(args.output_dir, rows)
    print(json.dumps(summary, allow_nan=False))


def plot_common_metrics(output, rows):
    figure_style()
    import matplotlib.pyplot as plt
    fields = (("original_vgg_total", "Original VGG loss"), ("boundary_mse", "Boundary MSE"),
              ("geometry_dice_loss", "Dice loss"), ("target_melt_iou", "Melt IoU"),
              ("target_fit_rms_W", "Target-fit RMS (W)"), ("P_front_minus_back_W", "Front–back power (W)"))
    fig, axes = plt.subplots(2, 3, figsize=(10.0, 5.8))
    for ax, (field, label) in zip(axes.flat, fields):
        for kind in dict.fromkeys(r["variant"] for r in rows):
            selected = [r for r in rows if r["variant"] == kind]
            ax.plot([int(r["update"]) for r in selected], [float(r[field]) for r in selected],
                    marker="o", markersize=3, label=kind)
        ax.set(xlabel="Update", ylabel=label)
    axes.flat[0].legend(frameon=False)
    save_figure(fig, list(axes.flat), output / "figures/common_metrics.png")


def plot_morphology(output, *, runs=None):
    runs = RUNS if runs is None else runs
    figure_style()
    import matplotlib.pyplot as plt
    from src.pf.tasks.stochastic_gradient import run_normalized_bspline_roi_design_50step_2um as normalized
    from src.pf.tasks.stochastic_gradient.plot_normalized_bspline_roi_design_50step_2um import _morphology_fields
    for kind, folder in runs.items():
        path = output / folder / "numpy/morphology_forward_states.npz"
        if not path.exists():
            continue
        states = normalized.load_morphology_archive(path)
        roles = tuple(states["state_roles"])
        fig, axes = plt.subplots(1, 3, figsize=(11.8, 2.1))
        dz, _, dx = np.asarray(states["spacing_mm"]) * 1000
        nz, _, nx = states["shape_zyx"]
        extent = (0, nx * dx, 0, nz * dz)
        for i, (ax, role) in enumerate(zip(axes, ("initial", "best", "target"))):
            role_index = roles.index(role)
            fields = _morphology_fields(states, role_index)
            for field in ("orientation_rgb", "boundary_rgba"):
                ax.imshow(fields[field], origin="lower", interpolation="nearest", extent=extent, aspect="equal")
            ax.set(xlim=extent[:2], ylim=extent[2:], xlabel=r"$x$ (µm)", ylabel=r"$z$ (µm)" if i == 0 else "")
            ax.text(.5, 1.04, str(states["labels"][role_index]), transform=ax.transAxes, ha="center", va="bottom")
        save_figure(fig, axes, output / "figures" / f"{kind}_initial_best_target.png")


def export_morphology_metadata(archive, output):
    """Transfer Tmax and metadata once; large eta arrays travel by unique state."""
    from src.pf.tasks.stochastic_gradient import diagnose_bspline_loss_geometry_first_step_2um as geometry
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    with np.load(archive, allow_pickle=False) as source:
        metadata = {k: source[k] for k in source.files if k != "eta"}
    geometry.save_arrays(output, metadata)


def assemble_morphology_archive(metadata_path, candidate_paths, target_path, output):
    """Reassemble exact retained arrays locally, without a model or PF forward."""
    from src.pf.tasks.stochastic_gradient import diagnose_bspline_loss_geometry_first_step_2um as geometry
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if len(candidate_paths) != 3:
        raise ValueError("three Initial/Best/Final eta paths are required")
    metadata = old.arrays(metadata_path)
    if tuple(metadata["state_roles"]) != ("initial", "best", "final", "target"):
        raise ValueError("unexpected morphology roles")
    etas = []
    for index, path in enumerate(candidate_paths):
        retained = old.arrays(path)
        for source_key, reference in (("q", metadata["candidate_q"][index]),
                                      ("power_W", metadata["power_schedules_W"][index]),
                                      ("update", metadata["candidate_updates"][index])):
            value = retained[source_key]
            if value.dtype != reference.dtype or not np.array_equal(value, reference):
                raise ValueError(f"retained eta {source_key} association differs for role {index}")
        etas.append(retained["eta"])
    with np.load(target_path, allow_pickle=False) as target:
        etas.append(target["eta"])
    expected_shape = (int(np.prod(metadata["shape_zyx"])), len(metadata["colors"]))
    if any(a.shape != expected_shape or a.dtype != np.float32 for a in etas):
        raise ValueError("retained eta shape/dtype differs")
    metadata["eta"] = np.stack(etas)
    # One read-back compares every field, including all full eta values and dtypes.
    geometry.save_arrays(output, metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ab-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target-archive", type=Path)
    parser.add_argument("--diagnostic-root", type=Path)
    parser.add_argument("--geometry-root", type=Path)
    parser.add_argument("--robustness-root", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--final", action="store_true")
    args = parser.parse_args()
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["JAX_ENABLE_X64"] = "0"
    cfg = json.loads((args.ab_root / "runs/01_gpu0_rectangular/reports/run_config.json").read_text())
    target, target_boundary = old.load_target(args, cfg)
    if args.preflight:
        preflight(args, cfg, target_boundary)
    else:
        final(args, cfg, target, target_boundary)


if __name__ == "__main__":
    main()
