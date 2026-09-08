"""Offline sketch-run plots from retained arrays; no PF evaluation."""
import argparse
import json
from pathlib import Path

import numpy as np

from src.pf.tasks.stochastic_gradient import mirror_morphology_2um as mirror
from src.pf.tasks.stochastic_gradient.analyze_bspline_dists_region_vgg_2um import figure_style, save_figure
from src.pf.tasks.stochastic_gradient.sketch_target_2um import load_target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_dir
    config = json.loads((root / "reports/run_config.json").read_text())
    summary = json.loads((root / "reports/summary.json").read_text())
    if not summary["complete"] or not summary["software_valid"]:
        raise ValueError("Expected a completed, valid run")
    states = [mirror.read(root / f"numpy/u{u:02d}.npz") for u in range(mirror.N_UPDATES + 1)]
    losses = np.array([float(s["wd_normalized"]) for s in states])
    best = int(np.argmin(losses))
    if best != summary["best_update"]:
        raise ValueError("Best state differs from minimum WD")
    for u, state in enumerate(states):
        assert int(state["update"]) == int(state["adam_count"]) == u
        assert state["q"].shape == (100,) and np.all((state["q"] >= 0) & (state["q"] <= 1))
        assert np.all((state["power_W"] >= -mirror.POWER_ATOL_W) &
                      (state["power_W"] <= mirror.POWER_SCALE_W + mirror.POWER_ATOL_W))
        np.testing.assert_allclose(state["total_loss"], state["wd_normalized"], rtol=0, atol=0)
        assert float(state["density_raw"]) == float(state["density_normalized"]) == 0
    for label, update in (("u00", 0), ("best", best), ("u50", 50)):
        with np.load(root / f"numpy/morphology/{label}.npz", allow_pickle=False) as saved:
            for key in ("update", "q", "power_W", "boundary"):
                np.testing.assert_array_equal(saved[key], states[update][key])
            assert "eta" in saved and "maximum_temperature" in saved
    target = load_target(Path(config["target_archive"]), mirror.BOUNDARY_SHAPE)
    destination = root / "figures"
    destination.mkdir(exist_ok=True)
    figure_style()
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(8, 5.4))
    panels = (("Initial u0", states[0]["boundary"]),
              (f"Best u{best}", states[best]["boundary"]), ("Sketch Target", target["boundary"]))
    for ax, (label, boundary) in zip(axes, panels, strict=True):
        ax.imshow(1 - boundary, origin="lower", cmap="gray", vmin=0, vmax=1,
                  extent=mirror.EXTENT, interpolation="nearest", aspect="equal")
        ax.set(xlabel=r"$x$ (µm)", ylabel=r"$z$ (µm)", xticks=(8, 257, 506), yticks=(0, 50, 100))
        ax.set_title(label, loc="left", fontsize=9)
    save_figure(fig, axes, destination / "initial_best_sketch.png")

    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(np.arange(len(states)), losses, color="#2166AC", lw=1.5)
    ax.scatter([best], [losses[best]], color="#D55E00", label=f"Best u{best}", zorder=3)
    ax.set(xlabel="Update", ylabel=r"WD / WD$_0$", xlim=(0, mirror.N_UPDATES))
    ax.legend(frameon=False)
    save_figure(fig, [ax], destination / "wd_loss.png")

    controls = mirror.read(root / "numpy/controller.npz")
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ("#2166AC", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#202124")
    for u, color in zip(mirror.MILESTONES, colors, strict=True):
        ax.plot(controls["basis_tau"], states[u]["power_W"],
                label="Initial 150 W" if u == 0 else f"u{u}", color=color, lw=1.5)
    ax.plot(controls["basis_tau"], states[best]["power_W"], label=f"Best u{best}", color="#202124", lw=1.6, ls="--")
    ax.set(xlabel="Normalized scan time", ylabel="Power (W)", xlim=(0, 1), ylim=(0, mirror.POWER_SCALE_W))
    ax.legend(frameon=False, ncol=3, fontsize=9)
    save_figure(fig, [ax], destination / "power_evolution.png")
    print(json.dumps(dict(u0_wd=float(states[0]["wd_raw"]), best_wd=float(states[best]["wd_raw"]),
        best_update=best, final_wd=float(states[-1]["wd_raw"]),
        relative_drop=float(1 - losses[best] / losses[0]), final_is_best=best == mirror.N_UPDATES,
        controls_within_bounds=True, complete=True)), flush=True)


if __name__ == "__main__":
    main()
