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
  <img src="assets/hero/hero.gif" alt="Laser power optimization toward a spatially graded grain structure" width="1000"/>
</p>

## Overview

This repository provides a differentiable phase-field framework for model calibration and microstructure design in metal additive manufacturing. The framework combines thermal simulation, discrete nucleation and grain evolution with gradient-based optimization.

We calibrate thermal and phase-field models for IN718 against AM Bench experiments and design laser power histories for prescribed grain morphologies in 316L stainless steel.

![Temperature, nucleation and grain structure simulation followed by VGG-16 morphology comparison, reverse differentiation and parameter updates](assets/overview-loop.png)

## Highlights

- **Large-scale differentiable phase-field simulation.** Compute gradients through three-dimensional phase-field simulations with 1.3 million cells and over 14,000 time steps on a single consumer GPU.
- **Nucleation timing sensitivity.** Account for how changes in process inputs shift nucleation times, improving gradient accuracy while preserving discrete nucleation events.
- **Inverse microstructure design.** Design laser power histories directly from target grain maps to control the spatial distribution of columnar and equiaxed grains.

## Installation

The full framework requires Linux, an NVIDIA GPU and [uv](https://docs.astral.sh/uv/getting-started/installation/). The project builds PETSc and petsc4py from source, so install a C compiler, Make, BLAS and LAPACK before running `uv sync`.

Clone the repository and install the dependencies.

```bash
git clone https://github.com/ShuhengLiao/diff-pf-am.git
cd diff-pf-am
uv sync --locked --all-extras
```

Download the pretrained VGG-16 weights.

```bash
uv run --no-sync python -m utils.prepare_weights \
    --output-dir data/weights
```

## Quickstart

Run the following examples from the repository root.

### Thermal model calibration

Calibrate the heat source parameters against the measured melt pool profile of IN718.

```bash
uv run --no-sync python -m tasks.thermal_calibration.run \
    --input-dir data/ambench/thermal \
    --output-dir outputs/thermal
```

### Phase-field model calibration

Calibrate the phase-field coefficients against experimental grain morphology measured by EBSD.

```bash
uv run --no-sync python -m tasks.phasefield_calibration.run \
    --input-dir data/ambench/phasefield \
    --weights data/weights/vgg16-397923af.pth \
    --output-dir outputs/phasefield
```

### Design toward a target with a known power history

Infer a laser power history from a reference grain map starting from a different initial grain structure.

```bash
uv run --no-sync python -m tasks.power_design.run_reference \
    --input-dir data/design \
    --weights data/weights/vgg16-397923af.pth \
    --output-dir outputs/reference
```

### Design toward a spatially graded grain structure

Design a laser power history to produce a predominantly columnar center with more equiaxed grains on either side.

```bash
uv run --no-sync python -m tasks.power_design.run_graded \
    --input-dir data/design \
    --weights data/weights/vgg16-397923af.pth \
    --output-dir outputs/graded
```

## Repository structure

```text
src/
├── core/                 Physical models and differentiable solvers
├── tasks/                Calibration and process design
└── utils/                Data handling and visualization

data/
├── ambench/              Experimental calibration data
├── design/               Initial structures and design targets
└── weights/              Pretrained model weights

assets/                   README figures and animations
pyproject.toml            Project dependencies
uv.lock                   Locked environment
```

## Related projects

The following open-source projects provide complementary tools for differentiable simulation and additive manufacturing.

- [**JAX-FEM**](https://github.com/deepmodeling/jax-fem) — Differentiable finite element analysis and inverse design.
- [**JAX-AM**](https://github.com/CMSL-HKUST/jax-am) — Differentiable multiphysics simulation for additive manufacturing.
- [**AM Thermomechanical Solver**](https://github.com/ShuhengLiao/AM_Thermomechanical_Solver) — GPU-accelerated thermomechanical simulation for residual stress prediction.
- [**JAX-PF**](https://github.com/SuperkakaSCU/JAX-PF) — Differentiable phase-field simulation and microstructure optimization.

## Citation

If you use this code in your research, please cite our manuscript.

```bibtex
@unpublished{liao_differentiable_phase_field,
  title = {Differentiable phase-field simulation for inverse microstructure
           calibration and design in additive manufacturing},
  author = {Liao, Shuheng and Zhao, Dazhi and Xie, Ziyuan and
            Hart, A. John and Xue, Tianju},
  year = {2026},
  note = {Manuscript}
}
```

## License

The project code is licensed under the [Apache License 2.0](LICENSE). External code, data, and model weights retain their respective terms. Attribution notices are preserved in [THIRD_PARTY.txt](src/core/THIRD_PARTY.txt).

## Affiliations

<p align="center">
  <a href="https://www.cuhk.edu.hk/"><img src="assets/affiliations/cuhk.png" alt="The Chinese University of Hong Kong" height="64" align="middle"/></a>
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.mit.edu/"><img src="assets/affiliations/mit.png" alt="Massachusetts Institute of Technology" height="42" align="middle"/></a>
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://hkust.edu.hk/"><img src="assets/affiliations/hkust.svg" alt="The Hong Kong University of Science and Technology" height="64" align="middle"/></a>
</p>
