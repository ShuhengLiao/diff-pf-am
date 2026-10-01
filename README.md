<h1 align="center">Differentiable phase-field simulation for inverse microstructure calibration and design in additive manufacturing</h1>

<p align="center">
  <a href="#overview">Overview</a> &nbsp;|&nbsp;
  <a href="#highlights">Highlights</a> &nbsp;|&nbsp;
  <a href="#installation">Installation</a> &nbsp;|&nbsp;
  <a href="#quickstart">Quickstart</a> &nbsp;|&nbsp;
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10.12-3776AB?logo=python&amp;logoColor=white" alt="Python 3.10.12"/>
  <img src="https://img.shields.io/badge/JAX-0.6.2-5E97F6" alt="JAX 0.6.2"/>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License Apache 2.0"/></a>
</p>

<p align="center">
  <img src="assets/hero/hero.gif" alt="Laser power optimization toward an assembled microstructure target" width="1000"/>
</p>

## Overview

This repository contains the code for *Differentiable phase-field simulation for inverse microstructure calibration and design in additive manufacturing*. The experiments cover thermal calibration, phase-field calibration, and laser power design for simulated and assembled microstructure targets.

![Forward simulation and backward gradient computation](assets/overview.png)

## Highlights

- **Nucleation gradients.** Retain hard seed insertion and compute surrogate gradients through continuous nucleation times with the current insertion decisions fixed.
- **Morphology comparison.** Compare corresponding regions across spatial scales using local statistics of pretrained visual features.
- **Experimental calibration.** Fit thermal and grain evolution parameters to experimental melt pool geometry and grain morphology.
- **Laser power design.** Optimize laser power histories in a high-dimensional design space to approach simulated and assembled grain morphology targets.

## Installation

Requires Linux, an NVIDIA GPU, [uv](https://docs.astral.sh/uv/getting-started/installation/), and the system build dependencies for PETSc.

```bash
git clone https://github.com/ShuhengLiao/diff-pf-am.git
cd diff-pf-am
uv sync --locked --all-extras
uv run --no-sync python -m utils.prepare_weights --output-dir data/weights
```

## Quickstart

Run these commands from the repository root.

```bash
# Thermal calibration from experimental melt pool geometry
# Calibrate heat source parameters against an AM-Bench melt pool section using Adam.
uv run --no-sync python -m tasks.thermal_calibration.run \
  --input-dir data/ambench/thermal --output-dir outputs/thermal

# Phase-field calibration from experimental grain structures
# Calibrate the phase-field parameters m_g and kappa_g against experimental
# grain morphology using BQNLS.
uv run --no-sync python -m tasks.phasefield_calibration.run \
  --input-dir data/ambench/phasefield \
  --weights data/weights/vgg16-397923af.pth --output-dir outputs/phasefield

# Design from a simulated target
# Optimize the laser power history, represented by 100 B-spline coefficients,
# to approach a simulated target from a different initial grain structure.
uv run --no-sync python -m tasks.power_design.run_recover \
  --input-dir data/design \
  --weights data/weights/vgg16-397923af.pth --output-dir outputs/recover

# Design from an assembled target
# Optimize the laser power history to approach an assembled target with a
# predominantly columnar center and transitions to equiaxed grains on both sides.
uv run --no-sync python -m tasks.power_design.run_sandwich \
  --input-dir data/design \
  --weights data/weights/vgg16-397923af.pth --output-dir outputs/sandwich
```

Add `--max-updates 3` to a run command for a short run with the same simulation settings.

## Repository structure

```text
src/
├── core/       Physical models, losses, gradients, and optimization
├── utils/      I/O, runtime setup, plotting, and weight preparation
└── tasks/      Experiment programs and settings
data/
├── ambench/
├── design/
└── weights/
assets/
README.md
pyproject.toml  Environment and dependency definitions
uv.lock         Locked dependencies
.python-version Python version
```

Material constants are in [src/core/materials.py](src/core/materials.py). Calibration settings are in the [thermal](src/tasks/thermal_calibration/settings.py) and [phase-field](src/tasks/phasefield_calibration/settings.py) task directories. Design settings are defined directly in [run_recover.py](src/tasks/power_design/run_recover.py) and [run_sandwich.py](src/tasks/power_design/run_sandwich.py).

## Citation

If you find this code useful, please cite our work.

```bibtex
@article{liao_differentiable_phase_field,
  title = {Differentiable phase-field simulation for inverse microstructure
           calibration and design in additive manufacturing},
  author = {Liao, Shuheng and Zhao, Dazhi and Xie, Ziyuan and
            Hart, A. John and Xue, Tianju},
  journal = {arXiv preprint},
  note = {arXiv identifier to be added}
}
```

## License

The project code is licensed under the [Apache License 2.0](LICENSE). External code, data, and model weights retain their respective terms. Attribution notices are preserved in [THIRD_PARTY.txt](src/core/THIRD_PARTY.txt).

## Acknowledgements

<p align="center">
  <a href="https://www.cuhk.edu.hk/"><img src="assets/affiliations/cuhk.png" alt="The Chinese University of Hong Kong" height="64" align="middle"/></a>
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.mit.edu/"><img src="assets/affiliations/mit.png" alt="Massachusetts Institute of Technology" height="40" align="middle"/></a>
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://hkust.edu.hk/"><img src="assets/affiliations/hkust.svg" alt="The Hong Kong University of Science and Technology" height="64" align="middle"/></a>
</p>
