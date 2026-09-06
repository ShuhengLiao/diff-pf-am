"""CPU-only retained-state VGG robustness scoring and PNG comparison figures.

No physical forward or backward is constructed. Preflight scores nine frozen
probes and the geometry Adam candidate; final scoring accepts partial runs.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

VARIANTS = {"original": (0.0, "max"), "gaussian": (2.0, "max"), "avgpool": (0.0, "avg")}
RUNS = {"gaussian": "01_cuhk100_gpu0_gaussian", "avgpool": "02_cuhk100_gpu1_avgpool"}


def arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: np.asarray(archive[key]) for key in archive.files}


def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def boundary(state, cfg):
    import jax.numpy as jnp
    from src.pf.ss316l_design.roi_vgg_design import roi_soft_boundary

    if "boundary" in state:
        result = state["boundary"]
    else:
        eta = state["eta_xz"]
        bbox = tuple(cfg["loss"]["fixed_bbox"])
        mask = np.zeros(eta.shape[:2], np.float32)
        z0, z1, x0, x1 = bbox
        mask[z0:z1, x0:x1] = 1
        result = np.asarray(roi_soft_boundary(jnp.asarray(eta), jnp.asarray(mask), bbox,
                            beta=cfg["loss"]["boundary_beta"]))
    if result.shape != (101, 499) or result.dtype != np.float32 or not np.isfinite(result).all():
        raise ValueError("invalid retained rectangular native boundary")
    return result


def load_target(args, cfg):
    from src.pf.tasks.stochastic_gradient import evaluate_bspline_hard_target_reachability_2um as reach

    target = reach.load_hard_target(args.target_archive or cfg["target"]["path"],
                                   expected_sha256=cfg["target"]["sha256"])
    shape = tuple(target["shape_zyx"])
    index = int(target["xz_index"])
    target["eta_xz"] = target["eta"].reshape((*shape, target["eta"].shape[-1]))[:, index]
    target["maximum_temperature_xz"] = target["maximum_temperature"].reshape(shape)[:, index]
    return target, boundary(target, cfg)


def configure(target_boundary, variant):
    from src.pf.vgg_design import vgg_bridge

    sigma, pooling = VARIANTS[variant]
    vgg_bridge.configure(target_boundary[None], device="cpu", microbatch=1,
                         vertical_flip=True, preprocessing="native",
                         gaussian_sigma_native_px=sigma, pooling=pooling)


def score(image, cfg):
    from src.pf.vgg_design import vgg_bridge

    components = vgg_bridge.components_np(image[None])
    style, content = float(components["style"]), float(components["content"])
    ws = 0.5 * style / cfg["normalizers"]["S0"]
    wc = 1.5 * content / cfg["normalizers"]["C0"]
    return {"style": style, "content": content, "weighted_style": ws,
            "weighted_content": wc, "total": ws + wc}


def unique_diagnostic(root, stamp):
    matches = sorted(path for path in (root / "diagnostics").glob(f"*{stamp}*") if path.is_dir())
    if len(matches) != 1:
        raise ValueError(f"expected one diagnostic containing {stamp}; pass explicit path: {matches}")
    return matches[0]


def load_fit_power(args):
    retained = args.output_dir / "shared" / "fit_power.npz"
    if retained.exists():
        power = arrays(retained)["fit_power_W"]
    else:
        geometry = args.geometry_root or unique_diagnostic(args.ab_root, "155735")
        power = arrays(geometry / "numpy" / "geometry_adam_step.npz")["fit_power_W"]
    if power.shape != (134,) or power.dtype != np.float32 or not np.isfinite(power).all():
        raise ValueError("invalid frozen B-spline fit power schedule")
    return power


def run_status(software, state_count, archive_exists, failure_exists):
    if str(software.get("status", "")).upper() == "STOP" or failure_exists:
        return "STOP"
    if software.get("complete") and software.get("software_valid") is True and archive_exists:
        return "complete"
    if state_count == 11:
        return "optimization_finished_archival_pending"
    return "partial_or_stopped"


def preflight(args, cfg, target_boundary):
    old = args.diagnostic_root or unique_diagnostic(args.ab_root, "145138")
    geometry = args.geometry_root or unique_diagnostic(args.ab_root, "155735")
    paths = [p for p in (old / "numpy").glob("*.npz")
             if p.stem == "u0" or p.stem.startswith(("adam_A_", "target_fit_"))]
    if len(paths) != 9:
        raise ValueError(f"expected exactly nine frozen probe states, got {len(paths)}")
    paths.append(geometry / "numpy" / "geometry_adam.npz")
    images = {path.stem: boundary(arrays(path), cfg) for path in paths}
    result = {"schema_version": 1, "physical_forward_calls": 0,
              "sources": {p.stem: str(p) for p in paths}, "variants": {}}
    rows = []
    for variant in VARIANTS:
        configure(target_boundary, variant)
        scores = {name: score(image, cfg) for name, image in images.items()}
        for name, values in scores.items():
            values.update({f"delta_{key}": values[key] - scores["u0"][key]
                           for key in ("total", "weighted_style", "weighted_content")})
            rows.append({"variant": variant, "name": name, **values})
        result["variants"][variant] = scores
    shared = args.output_dir / "shared"
    shared.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(shared / "target_boundary.npz", boundary=target_boundary)
    np.savez_compressed(shared / "fit_power.npz", fit_power_W=load_fit_power(args))
    write_csv(shared / "preflight_scores.csv", rows)
    write_json(shared / "preflight_scores.json", result)
    print(json.dumps({"preflight_complete": True, "path": str(shared / "preflight_scores.json")}))


def independent_metrics(state, image, target, target_boundary, cfg, fit_power):
    import jax.numpy as jnp
    from src.pf.ss316l_design.roi_vgg_design import melt_soft_mask, soft_dice_loss

    temp = state["maximum_temperature_xz"]
    target_temp = target["maximum_temperature_xz"]
    z0, z1, x0, x1 = cfg["loss"]["fixed_bbox"]
    candidate_mask = melt_soft_mask(jnp.asarray(temp), tau_K=2.0)[z0:z1, x0:x1]
    target_mask = melt_soft_mask(jnp.asarray(target_temp), tau_K=2.0)[z0:z1, x0:x1]
    liquidus = float(target["liquidus_temperature"])
    melted, target_melt = temp >= liquidus, target_temp >= liquidus
    union = np.count_nonzero(melted | target_melt)
    power = state["power_W"].astype(np.float64)
    return {"boundary_mse": float(np.mean((image.astype(np.float64) - target_boundary) ** 2)),
            "geometry_dice_loss": float(soft_dice_loss(candidate_mask, target_mask, epsilon=1e-8)),
            "target_melt_iou": float(np.count_nonzero(melted & target_melt) / union) if union else 1.0,
            "P_front_minus_back_W": float(power[:67].mean() - power[67:].mean()),
            "target_fit_rms_W": float(np.sqrt(np.mean((power - fit_power) ** 2))),
            "target_schedule_rms_W": float(np.sqrt(np.mean((power - target["P_active"]) ** 2)))}


def trajectory_statistics(losses, powers, gradients, qs):
    deltas = np.diff(np.asarray(powers, np.float64), axis=0)
    cosines = []
    for left, right in zip(deltas[:-1], deltas[1:]):
        norm = float(np.linalg.norm(left) * np.linalg.norm(right))
        cosines.append(float(np.dot(left, right) / norm) if norm else None)
    return {"states_available": len(losses), "observed_transitions": max(len(losses) - 1, 0),
            "loss_uphill_count": int(np.count_nonzero(np.diff(losses) > 0)),
            "adjacent_actual_power_delta_cosines": cosines,
            "power_direction_reversal_count": sum(c is not None and c < 0 for c in cosines),
            "first_predicted_delta_loss": float(np.dot(gradients[0], qs[1] - qs[0])) if len(qs) > 1 and len(gradients) else None,
            "first_actual_delta_loss": float(losses[1] - losses[0]) if len(losses) > 1 else None,
            "best_update": int(np.argmin(losses)) if len(losses) else None,
            "relative_final_loss": float(losses[-1] / losses[0]) if len(losses) and losses[0] else None}


def plot_results(output, series, target_power):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from figures.icces_figs.plot_style import apply_relative_frame_style

    font = font_manager.FontProperties(fname=font_manager.findfont("Arial", fallback_to_default=True)).get_name()
    mpl.rcParams.update({"font.family": font, "mathtext.fontset": "custom", "mathtext.rm": font,
                        "mathtext.it": font + ":italic", "mathtext.bf": font + ":bold",
                        "mathtext.fallback": "stix", "font.size": 9, "axes.grid": False,
                        "figure.facecolor": "white", "axes.facecolor": "white"})
    figures = output / "figures"
    figures.mkdir(exist_ok=True)

    def save(fig, axes, path):
        for ax in np.ravel(axes):
            ax.tick_params(direction="in", top=False, right=False)
            for spine in ax.spines.values():
                spine.set_visible(True)
        fig.tight_layout()
        apply_relative_frame_style(np.ravel(axes))
        fig.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.0, 3.3))
    for name, values in series.items():
        loss = values["loss"]
        if len(loss) and loss[0]:
            ax.plot(np.arange(len(loss)), loss / loss[0], marker="o", markersize=3, label=name)
    ax.set(xlabel="Update", ylabel=r"Relative loss $L/L_0$")
    ax.legend(frameon=False)
    save(fig, [ax], figures / "relative_loss.png")
    for name, values in series.items():
        fig, ax = plt.subplots(figsize=(5.0, 3.3))
        for update, power in enumerate(values["power"]):
            ax.plot(np.arange(134), power, color=plt.cm.viridis(update / max(1, len(values["power"]) - 1)), linewidth=1.2,
                    label=f"u{update}" if update in (0, len(values["power"]) - 1) else None)
        ax.plot(np.arange(134), target_power, color="#202124", linestyle="--", label="Target")
        ax.set(xlabel="Time bin", ylabel="Power (W)")
        ax.legend(frameon=False)
        save(fig, [ax], figures / f"{name}_power_evolution.png")
        if name not in RUNS:
            continue
        archive = output / RUNS[name] / "numpy" / "morphology_forward_states.npz"
        if not archive.exists():
            continue
        from src.pf.tasks.stochastic_gradient import run_normalized_bspline_roi_design_50step_2um as normalized
        from src.pf.tasks.stochastic_gradient.plot_normalized_bspline_roi_design_50step_2um import _morphology_fields
        states = normalized.load_morphology_archive(archive)
        roles = tuple(states["state_roles"])
        fig, axes = plt.subplots(1, 3, figsize=(11.8, 2.1))
        dz, _, dx = np.asarray(states["spacing_mm"]) * 1000
        nz, _, nx = states["shape_zyx"]
        extent = (0, nx * dx, 0, nz * dz)
        for index, (ax, role) in enumerate(zip(axes, ("initial", "best", "target"))):
            fields = _morphology_fields(states, roles.index(role))
            for field in ("orientation_rgb", "boundary_rgba"):
                ax.imshow(fields[field], origin="lower", interpolation="nearest", extent=extent, aspect="equal")
            ax.set(xlim=extent[:2], ylim=extent[2:], xlabel=r"$x$ (µm)", ylabel=r"$z$ (µm)" if index == 0 else "")
            ax.text(.5, 1.04, role.capitalize(), transform=ax.transAxes, ha="center", va="bottom")
        save(fig, axes, figures / f"{name}_initial_best_target.png")


def final(args, cfg, target, target_boundary):
    fit_power = load_fit_power(args)
    configure(target_boundary, "original")
    rows, summary, series = [], {}, {}
    for variant, folder in RUNS.items():
        root = args.output_dir / folder
        paths = sorted((root / "numpy").glob("u[0-9][0-9].npz"))
        states = [arrays(p) for p in paths]
        if [int(s["update"]) for s in states] != list(range(len(states))):
            raise ValueError("retained updates must be contiguous from u0")
        if not states:
            summary[variant] = {"states_available": 0, "status": "no_saved_state"}
            continue
        losses = np.asarray([float(s["total_loss"]) for s in states])
        powers = np.stack([s["power_W"] for s in states])
        qs = np.stack([s["q"] for s in states])
        updates = read_csv(root / "reports" / "updates.csv")
        gradients = np.asarray([[float(row[f"gradient_q_{i:02d}"]) for i in range(1, 13)] for row in updates])
        for state, loss in zip(states, losses):
            image = boundary(state, cfg)
            original = score(image, cfg)
            rows.append({"variant": variant, "update": int(state["update"]), "training_loss": float(loss),
                         "training_style_raw": float(state["style_raw"]), "training_content_raw": float(state["content_raw"]),
                         **{f"original_vgg_{key}": value for key, value in original.items()},
                         **independent_metrics(state, image, target, target_boundary, cfg, fit_power)})
        summary[variant] = trajectory_statistics(losses, powers, gradients, qs)
        run_summary = root / "reports" / "summary.json"
        software = json.loads(run_summary.read_text()) if run_summary.exists() else {}
        archive_exists = (root / "numpy" / "morphology_forward_states.npz").exists()
        summary[variant]["morphology_archive_available"] = archive_exists
        summary[variant]["software_valid"] = software.get("software_valid")
        summary[variant]["status"] = run_status(
            software, len(states), archive_exists, (root / "reports" / "failure.json").exists()
        )
        series[variant] = {"loss": losses, "power": powers}
    history = read_csv(args.ab_root / "runs" / "01_gpu0_rectangular" / "reports" / "states.csv")[:11]
    write_csv(args.output_dir / "reports" / "historical_original_u0_u10.csv", history)
    if history:
        losses = np.asarray([float(row["total_loss"]) for row in history])
        powers = np.asarray([[float(row[f"P_bin_{i:03d}_W"]) for i in range(1, 135)] for row in history])
        qs = np.asarray([[float(row[f"q_{i:02d}"]) for i in range(1, 13)] for row in history])
        updates = read_csv(args.ab_root / "runs" / "01_gpu0_rectangular" / "reports" / "updates.csv")[:10]
        gradients = np.asarray([[float(row[f"gradient_q_{i:02d}"]) for i in range(1, 13)] for row in updates])
        summary["original"] = trajectory_statistics(losses, powers, gradients, qs)
        series["original"] = {"loss": losses, "power": powers}
    write_csv(args.output_dir / "reports" / "independent_metrics.csv", rows)
    write_json(args.output_dir / "reports" / "comparison.json", summary)
    plot_results(args.output_dir, series, target["P_active"])
    print(json.dumps(summary, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ab-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target-archive", type=Path)
    parser.add_argument("--diagnostic-root", type=Path)
    parser.add_argument("--geometry-root", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--final", action="store_true")
    args = parser.parse_args()
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["JAX_ENABLE_X64"] = "0"
    cfg = json.loads((args.ab_root / "runs" / "01_gpu0_rectangular" / "reports" / "run_config.json").read_text())
    target, target_boundary = load_target(args, cfg)
    if args.preflight:
        preflight(args, cfg, target_boundary)
    else:
        final(args, cfg, target, target_boundary)


if __name__ == "__main__":
    main()
