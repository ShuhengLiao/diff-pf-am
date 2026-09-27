"""Plot saved Recover or Sandwich results without re-running the forward model."""
import argparse
from pathlib import Path


def plot(results, output):
    import numpy as np
    import matplotlib.pyplot as plt
    from diffpf.common.plotting import style, save, accepted_states, boundary_comparison
    style()
    states = accepted_states(results)
    first, last = states[0], states[-1]
    figure, axes = plt.subplots(1, 2, figsize=(6.8, 2.7), layout="constrained")
    axes[0].plot([int(a["update"]) for a in states], [float(a["raw_wd"]) for a in states], marker=".")
    axes[0].set(xlabel="Accepted update", ylabel="WD")
    segments = np.arange(1, first["power_W"].size+1)
    for a, label in ((first,"Initial"),(last,"Final")):
        axes[1].plot(segments, a["power_W"], label=label)
    axes[1].set(xlabel="Power segment", ylabel="Power (W)", ylim=(0,800))
    axes[1].legend(frameon=False)
    save(figure, output, "history_power.png")
    boundary_comparison([first["target_boundary"], first["boundary"], last["boundary"]],
                        ["Target", "Initial", "Final"], first["extent_um"], output)
    figure, axes = plt.subplots(2, 1, figsize=(6.4, 3.5), layout="constrained")
    for ax, a, label in zip(axes, (first,last), ("Initial", "Final")):
        image = a["colors"][np.argmax(a["eta_slice"], axis=-1)]
        ax.imshow(image, origin="lower", extent=a["extent_um"], interpolation="nearest")
        ax.text(0, 1.04, label, transform=ax.transAxes)
        ax.set(xlabel="x (µm)", ylabel="z (µm)")
    save(figure, output, "ipf_sections.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    plot(args.results, args.output_dir)


if __name__ == "__main__":
    main()
