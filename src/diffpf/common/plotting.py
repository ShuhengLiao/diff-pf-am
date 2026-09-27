"""Basic plots of saved arrays. This module does not import a simulator."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from diffpf.common.io import read_npz


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
        "axes.labelsize": 10, "axes.grid": False, "axes.facecolor": "white",
        "axes.spines.top": True, "axes.spines.right": True,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": False, "ytick.right": False, "savefig.dpi": 600})


def save(figure, output, name):
    Path(output).mkdir(parents=True, exist_ok=True)
    figure.savefig(Path(output) / name, facecolor="white")
    plt.close(figure)


def rows(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def accepted_states(results):
    states = sorted((Path(results) / "states").glob("accepted_*.npz"))
    if not states:
        raise FileNotFoundError(f"No saved accepted states in {results}")
    return [read_npz(p) for p in states]


def boundary_comparison(images, labels, extent, output, *, horizontal_axis="x", side_by_side=False):
    shape = (1, len(images)) if side_by_side else (len(images), 1)
    size = (2.4*len(images), 2.8) if side_by_side else (6.4, 1.65*len(images))
    figure, axes = plt.subplots(*shape, figsize=size, layout="constrained")
    for ax, image, label in zip(np.atleast_1d(axes), images, labels):
        ax.imshow(image, origin="lower", extent=extent, cmap="gray_r", vmin=0, vmax=1,
                  interpolation="nearest", aspect="equal")
        ax.text(0, 1.04, label, transform=ax.transAxes)
        ax.set(xlabel=f"{horizontal_axis} (µm)", ylabel="z (µm)")
    save(figure, output, "boundary_comparison.png")
