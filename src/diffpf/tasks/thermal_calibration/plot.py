"""Plot saved thermal losses, parameters and melt sections without simulation."""
import argparse
from pathlib import Path


def plot(results, output):
    import numpy as np
    import matplotlib.pyplot as plt
    from diffpf.common.io import read_npz
    from diffpf.common.plotting import style, save, rows
    style()
    history = read_npz(results / "history.npz")
    steps = [int(row["update"]) for row in rows(results / "history.csv")]
    figure, axes = plt.subplots(1, 2, figsize=(6.8, 2.7), layout="constrained")
    axes[0].plot(steps, history["losses"], color="#3465A4", marker=".")
    axes[0].set(xlabel="Adam update", ylabel="Loss")
    for i, name in enumerate((r"$\eta$", r"$\phi_1$", r"$\phi_2$")):
        axes[1].plot(steps, history["parameters"][:, i], label=name)
    axes[1].set(xlabel="Adam update", ylabel="Parameter")
    axes[1].legend(frameon=False)
    save(figure, output, "history.png")
    figure, axes = plt.subplots(1, 3, figsize=(7.1, 2.65), layout="constrained")
    for ax, key, label in zip(axes, ("experiment", "initial_prediction", "final_prediction"),
                              ("Experiment", "Initial", "Final")):
        ax.imshow(history[key], origin="lower", extent=[0, 200, 0, 200], cmap="gray_r",
                  vmin=0, vmax=1, interpolation="nearest")
        ax.text(0, 1.04, label, transform=ax.transAxes)
        ax.set(xlabel="y (µm)", ylabel="z (µm)")
    save(figure, output, "calibration_sections.png")
    case_files = sorted(results.glob("case*.npz"))
    if case_files:
        figure, axes = plt.subplots(1, len(case_files), figsize=(2.25*len(case_files), 2.7),
                                    layout="constrained")
        coordinates = np.arange(1, 200, 2)
        for ax, path in zip(np.atleast_1d(axes), case_files):
            data = read_npz(path)
            ax.contour(coordinates, coordinates, data["experiment"], levels=[.5], colors=["black"])
            ax.contour(coordinates, coordinates, data["prediction"], levels=[.5], colors=["#B74539"])
            ax.set(xlim=(0,200), ylim=(0,200), xlabel="y (µm)", ylabel="z (µm)", aspect="equal")
            ax.text(0, 1.04, path.stem, transform=ax.transAxes)
        from matplotlib.lines import Line2D
        axes[0].legend(handles=[Line2D([],[],color="black",label="Experiment"),
                               Line2D([],[],color="#B74539",label="Prediction")],
                       frameon=False, fontsize=7, loc="lower right")
        save(figure, output, "predicted_sections.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    plot(args.results, args.output_dir)


if __name__ == "__main__":
    main()
