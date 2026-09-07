"""Offline mirror-design plots and archive checks, including hourly snapshots."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.pf.tasks.stochastic_gradient import mirror_morphology_2um as mirror


def validate_run(run_dir, *, complete, n_updates=mirror.N_UPDATES, initial_q=None, milestones=mirror.MILESTONES, trajectory_name="states.csv"):
    """Only published evaluated states are read; no PF/gradient evaluation."""
    import jax.numpy as jnp
    import optax
    from src.pf.tasks.stochastic_gradient.run_mirror_morphology_design_2um import ADAM, LEARNING_RATE
    with (run_dir / "reports" / trajectory_name).open() as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("no evaluated state is available yet")
    indices = [int(row["update"]) for row in rows]
    if indices != list(range(len(rows))) or (complete and len(rows) != n_updates + 1):
        raise RuntimeError("STOP: evaluated states are not contiguous u0 through terminal state")
    controls = mirror.read(run_dir / "numpy/controller.npz")
    if float(controls["power_scale_W"]) != mirror.POWER_SCALE_W:
        raise RuntimeError("STOP: controller has a stale power scale")
    states = [mirror.read(run_dir / f"numpy/u{u:02d}.npz") for u in indices]
    optimizer = optax.adam(LEARNING_RATE, **ADAM)
    optimizer_state = optimizer.init(jnp.asarray(states[0]["q"]))
    expected_q = mirror.initial_q() if initial_q is None else initial_q
    for u, state in enumerate(states):
        np.testing.assert_array_equal(state["q"], expected_q)
        if int(state["update"]) != u or int(state["adam_count"]) != u:
            raise RuntimeError("STOP: state/optimizer archive offset")
        if float(state["power_scale_W"]) != mirror.POWER_SCALE_W:
            raise RuntimeError("STOP: state has a stale power scale")
        np.testing.assert_allclose(state["power_W"], np.asarray(mirror.power_from_q(controls["basis_matrix"], state["q"])),
                                   rtol=0, atol=mirror.POWER_ATOL_W)
        for key, actual in (("adam_mu", optimizer_state[0].mu), ("adam_nu", optimizer_state[0].nu)):
            np.testing.assert_allclose(state[key], np.asarray(actual), rtol=1.e-5, atol=1.e-7)
        if bool(state["gradient_evaluated"]) != (u < n_updates) or (("gradient_q" in state) != (u < n_updates)):
            raise RuntimeError("STOP: terminal gradient semantics violated")
        if u < len(states) - 1:
            update = mirror.read(run_dir / f"numpy/update_{u:02d}.npz")
            np.testing.assert_array_equal(update["q"], state["q"])
            np.testing.assert_array_equal(update["gradient_q"], state["gradient_q"])
            if int(update["from_update"]) != u or int(update["adam_count"]) != u + 1:
                raise RuntimeError("STOP: update/Adam offset")
            raw, optimizer_state = optimizer.update(jnp.asarray(update["gradient_q"]), optimizer_state, jnp.asarray(state["q"]))
            expected_q = np.asarray(jnp.clip(jnp.asarray(state["q"]) + raw, 0., 1.))
            np.testing.assert_allclose(raw, update["adam_updates_q"], rtol=1.e-5, atol=1.e-7)
            np.testing.assert_allclose(expected_q, update["next_q"], rtol=0, atol=1.e-7)
            np.testing.assert_allclose(update["delta_q"], update["next_q"] - update["q"], rtol=0, atol=0)
            for key, actual in (("adam_mu", optimizer_state[0].mu), ("adam_nu", optimizer_state[0].nu)):
                np.testing.assert_allclose(update[key], np.asarray(actual), rtol=1.e-5, atol=1.e-7)
            expected_q = update["next_q"]
    if complete:
        actual_updates = sorted(p.name for p in (run_dir / "numpy").glob("update_*.npz"))
        if actual_updates != [f"update_{u:02d}.npz" for u in range(n_updates)]:
            raise RuntimeError("STOP: expected the configured number of saved updates")
        checkpoint = mirror.read(run_dir / "checkpoints/latest.npz")
        if int(checkpoint["update"]) != n_updates or int(checkpoint["adam_count"]) != n_updates or float(checkpoint["power_scale_W"]) != mirror.POWER_SCALE_W:
            raise RuntimeError("STOP: terminal checkpoint offset/power scale")
        for key in ("q", "adam_mu", "adam_nu"):
            np.testing.assert_array_equal(checkpoint[key], states[-1][key])
        for u in milestones:
            with np.load(run_dir / f"numpy/morphology/u{u:02d}.npz", allow_pickle=False) as archive:
                for key in ("q", "power_W", "update", "adam_count"):
                    np.testing.assert_array_equal(archive[key], states[u][key])
                if "eta" not in archive or "maximum_temperature" not in archive:
                    raise RuntimeError("STOP: full morphology fields missing")
    return states, rows, controls


def source_text(provenance):
    if "process" in provenance:
        power, velocity = provenance["process"]
        return f"Source: P={power:.3g} W, v={velocity:.3g} mm/s, seed {provenance['seed']}"
    power = np.asarray(provenance["P_active"])
    velocity = provenance["fixed_velocity_mm_per_s"]
    return (f"Source: P={power[:67].mean():.3g} to {power[67:].mean():.3g} W, "
            f"v={velocity:.3g} mm/s, seed {provenance['seed']}")


def small_morphology(path):
    projection = path.with_name("source_projection.npz")
    if path.name == "source.npz" and projection.exists():
        state = mirror.read(projection)
        if (int(state["schema_version"]) != 1 or str(state["state_role"]) != "source_projection"
                or state["dominant_xz"].shape != (50, 260) or state["melted_xz"].shape != (50, 260)
                or state["melted_xz"].dtype != np.bool_):
            raise ValueError("invalid native full-XZ Source projection")
        return {key: state[key] for key in ("dominant_xz", "melted_xz", "colors")}
    state = mirror.read(path)
    if state["eta"].dtype != np.float32 or tuple(state["shape_zyx"]) != mirror.SHAPE:
        raise ValueError("invalid retained morphology")
    dominant = state["eta"].reshape((*mirror.SHAPE, -1))[:, 50].argmax(-1)
    melted = state["maximum_temperature"].reshape(mirror.SHAPE)[:, 50] >= float(state["liquidus_temperature"])
    return dict(dominant_xz=dominant, melted_xz=melted, colors=state["colors"])


def morphology_plots(run_dir, target_dir, target, states, best, destination, complete):
    import matplotlib.pyplot as plt
    from src.pf.tasks.stochastic_gradient.analyze_300w300w_wd_50step_2um import save_figure
    source = small_morphology(target_dir / "numpy/source.npz")
    panels = [("Source", source)]
    chosen = [u for u in mirror.MILESTONES if u < len(states)]
    for u in chosen:
        path = run_dir / f"numpy/morphology/u{u:02d}.npz"
        if path.exists():
            panels.append(("Initial u0" if u == 0 else f"u{u}", small_morphology(path)))
    best_path = run_dir / "numpy/morphology/best.npz"
    with np.load(best_path, allow_pickle=False) as archive:
        best_matches = int(archive["update"]) == best
    if complete and not best_matches:
        raise RuntimeError("STOP: Best morphology does not match minimum total")
    if best_matches:
        panels.append((f"Best u{best}", small_morphology(best_path)))

    def plate(name, panels, extent):
        fig, axes = plt.subplots(len(panels), 1, figsize=(8., 1.8 * len(panels)), squeeze=False)
        for ax, (label, fields) in zip(axes[:, 0], panels, strict=True):
            mirror.draw_morphology(ax, fields, label, extent=extent)
        save_figure(fig, axes[:, 0], destination / name)
    plate("morphology_full_xz.png", panels, (0, 520, 0, 100))
    roi_panels = [(name, dict(dominant_xz=mirror.crop_roi(s["dominant_xz"]),
                             melted_xz=mirror.crop_roi(s["melted_xz"]), colors=s["colors"])) for name, s in panels]
    if "melt_mask_roi" in target:
        roi_panels.insert(1, ("Mirror Target (synthetic)", dict(dominant_xz=target["dominant_roi"],
                             melted_xz=target["melt_mask_roi"], colors=target["colors"])))
    plate("morphology_roi_mirror_comparison.png", roi_panels, mirror.EXTENT)
    boundary_panels = [("Source", target["source_boundary"]), ("Mirror Target", target["boundary"])]
    boundary_panels += [("Initial u0" if u == 0 else f"u{u}", states[u]["boundary"]) for u in chosen]
    boundary_panels += [(f"Best u{best}", states[best]["boundary"])]
    fig, axes = plt.subplots(len(boundary_panels), 1, figsize=(8., 1.65 * len(boundary_panels)), squeeze=False)
    for ax, (label, boundary) in zip(axes[:, 0], boundary_panels, strict=True):
        ax.imshow(1 - boundary, origin="lower", cmap="gray", vmin=0, vmax=1, extent=mirror.EXTENT,
                  interpolation="nearest", aspect="equal")
        ax.set(xlabel=r"$x$ (µm)", ylabel=r"$z$ (µm)", xticks=(8, 257, 506), yticks=(0, 50, 100))
        ax.set_title(label, loc="left", fontsize=9)
    save_figure(fig, axes[:, 0], destination / "boundary_mirror_comparison.png")
    return chosen, best_matches


def plot_metrics(states, rows, controls, best, config, destination):
    import matplotlib.pyplot as plt
    from src.pf.tasks.stochastic_gradient.analyze_300w300w_wd_50step_2um import save_figure
    colors = ("#2166AC", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#202124")
    steps = np.arange(len(states))
    fig, axes = plt.subplots(2, 2, figsize=(10., 6.))
    specs = ((("total_loss", "Total"),), (("wd_normalized", "WD / WD0"), ("density_normalized", "Density / density0")),
             (("wd_raw", "WD"),), (("density_raw", "Density"),))
    for ax, fields in zip(axes.flat, specs, strict=True):
        for (key, label), color in zip(fields, colors):
            ax.plot(steps, [float(s[key]) for s in states], color=color, lw=1.5, label=label)
        ax.set(xlabel="Update", ylabel="Loss", xlim=(0, 50))
        ax.legend(frameon=False)
    save_figure(fig, axes, destination / "loss_components.png")
    fig, axes = plt.subplots(1, 2, figsize=(10., 3.5))
    axes[0].plot(steps, [float(s["boundary_mse"]) for s in states], color=colors[0], lw=1.5)
    axes[0].set(xlabel="Update", ylabel="Boundary MSE", xlim=(0, 50))
    if "mirror_melt_iou" in states[0]:
        for key, label, color in (("mirror_melt_iou", "IoU", colors[0]), ("mirror_melt_dice", "Dice", colors[1])):
            axes[1].plot(steps, [float(s[key]) for s in states], label=label, color=color, lw=1.5)
        axes[1].set(xlabel="Update", ylabel="Melt overlap", xlim=(0, 50), ylim=(0, 1))
        axes[1].legend(frameon=False)
    else:
        axes[1].set_visible(False)
    save_figure(fig, [ax for ax in axes if ax.get_visible()], destination / "independent_metrics.png")
    fig, ax = plt.subplots(figsize=(8., 4.))
    selected = [u for u in mirror.MILESTONES if u < len(states)]
    for u, color in zip(selected, colors):
        ax.plot(controls["basis_tau"], states[u]["power_W"], label="Initial 150 W" if u == 0 else f"u{u}", color=color, lw=1.5)
    ax.plot(controls["basis_tau"], states[best]["power_W"], label=f"Best u{best}", color="#202124", lw=1.6, ls="--")
    ax.set(xlabel="Normalized scan time", ylabel="Power (W)", xlim=(0, 1), ylim=(0, mirror.POWER_SCALE_W))
    ax.set_title(source_text(config["source_provenance"]), loc="left", fontsize=9)
    ax.legend(frameon=False, ncol=3, fontsize=9)
    save_figure(fig, [ax], destination / "power_schedules.png")
    fig, ax = plt.subplots(figsize=(6., 3.6))
    for key, label, color in (("P_front_mean", "Front", colors[0]), ("P_back_mean", "Back", colors[1])):
        ax.plot(steps, [float(row[key]) for row in rows], label=label, color=color, lw=1.5)
    ax.set(xlabel="Update", ylabel="Mean power (W)", xlim=(0, 50), ylim=(0, mirror.POWER_SCALE_W))
    ax.legend(frameon=False)
    save_figure(fig, [ax], destination / "power_means.png")


def analyze(run_dir, target_dir):
    from src.pf.tasks.stochastic_gradient.analyze_300w300w_wd_50step_2um import style
    from src.pf.tasks.stochastic_gradient.run_local_wd_density_10step_2um import base
    summary = json.loads((run_dir / "reports/summary.json").read_text())
    config = json.loads((run_dir / "reports/run_config.json").read_text())
    complete = bool(summary["complete"])
    states, rows, controls = validate_run(run_dir, complete=complete)
    best = int(np.argmin([float(s["total_loss"]) for s in states]))
    target = mirror.read(target_dir / "numpy/mirror_target.npz")
    mirror.validate_target(target)
    for state in states:
        expected = mirror.independent_metrics(state["boundary"], state["maximum_temperature_xz"], target)
        for key, value in expected.items():
            if value is not None:
                np.testing.assert_allclose(state[key], value, rtol=1.e-6, atol=1.e-8)
    destination = run_dir / "figures" / ("final" if complete else f"through_u{len(states) - 1:02d}")
    morphology_updates = [u for u in mirror.MILESTONES if u < len(states)]
    best_view_available = False
    if not destination.exists():
        destination.mkdir(parents=True)
        style()
        plot_metrics(states, rows, controls, best, config, destination)
        morphology_updates, best_view_available = morphology_plots(run_dir, target_dir, target, states, best, destination, complete)
    result = dict(complete=complete, archive_checks_passed=True, evaluated_states=len(states),
                  verified_updates=len(states) - 1, latest_evaluated_update=len(states) - 1,
                  best_update=best, initial=rows[0], best=rows[best], latest=rows[-1],
                  total_relative_change=float(states[-1]["total_loss"] / states[0]["total_loss"] - 1),
                  best_total_relative_change=float(states[best]["total_loss"] / states[0]["total_loss"] - 1),
                  morphology_updates=morphology_updates, best_morphology_in_new_plot=best_view_available,
                  figures=str(destination), pf_calls=0, target_control_available=False,
                  morphology_assessment="requires visual review of the retained figures; loss reduction alone is insufficient")
    base._atomic_json(run_dir / "reports/analysis_summary.json", result)
    print(json.dumps(base._jsonable(result)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--target-dir", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.run_dir.resolve(), args.target_dir.resolve())


if __name__ == "__main__":
    main()
