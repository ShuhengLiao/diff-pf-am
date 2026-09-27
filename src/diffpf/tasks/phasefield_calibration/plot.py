"""Plot saved phase-field calibration losses, material values and boundaries."""
import argparse
from pathlib import Path


def plot(results, output):
    import numpy as np
    import matplotlib.pyplot as plt
    from diffpf.common.plotting import style, save, accepted_states, boundary_comparison
    style()
    states = accepted_states(results)
    updates = [int(a["update"]) for a in states]
    figure, axes = plt.subplots(1, 3, figsize=(8.4, 2.6), layout="constrained")
    axes[0].plot(updates, [float(a["raw_wd"]) for a in states], marker=".")
    axes[0].set(xlabel="Accepted update", ylabel="WD")
    for i, (symbol, unit) in enumerate(((r"$m_g$", "J/mm³"), (r"$\kappa_g$", "J/mm"))):
        axes[i+1].plot(updates, [a["material"][i] for a in states], marker=".")
        axes[i+1].set(xlabel="Accepted update", ylabel=f"{symbol} ({unit})")
        axes[i+1].ticklabel_format(axis="y", style="sci", scilimits=(-2,2))
    save(figure, output, "history.png")
    first, last = states[0], states[-1]
    r0, r1, c0, c1 = first["bbox"]
    boundary_comparison([np.flipud(first["target_boundary"]), np.flipud(first["boundary"]),
                          np.flipud(last["boundary"])], ["Experiment", "Initial", "Final"],
                         [c0, c1, 200-r1, 200-r0], output, horizontal_axis="y", side_by_side=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    plot(args.results, args.output_dir)


if __name__ == "__main__":
    main()
