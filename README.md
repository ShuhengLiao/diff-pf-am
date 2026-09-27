![Laser power optimization toward an assembled microstructure target](assets/hero/hero.gif)

# Differentiable phase-field simulation for inverse microstructure calibration and design in additive manufacturing

## Overview

This repository contains the code for *Differentiable phase-field simulation for inverse microstructure calibration and design in additive manufacturing*. The experiments cover thermal calibration, phase-field calibration, and laser power design for simulated and assembled microstructure targets.

![Forward simulation and backward gradient computation](assets/overview.png)

## Installation

The simulation examples use Linux, an NVIDIA GPU with a CUDA 12-compatible driver, and FP32. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then clone the repository. Python 3.10.12 is selected by `.python-version`, and dependencies are pinned in `uv.lock`.

```bash
git clone https://github.com/ShuhengLiao/diff-pf-am.git
cd diff-pf-am
```

For thermal calibration:

```bash
uv sync --locked --extra cuda
```

For all examples, PETSc also needs a C compiler, `make`, BLAS, and LAPACK. On Ubuntu or Debian:

```bash
sudo apt-get install build-essential libopenblas-dev liblapack-dev
uv sync --locked --all-extras
```

Prepare the VGG16 weights for phase-field calibration and power design:

```bash
uv run --no-sync python -m utils.prepare_weights --output-dir data/weights
```

This downloads and verifies the weights once. The examples use frozen initial structures, so Neper is not required to run them.

## Examples

Run the following commands from the repository root. Each run writes to a new output directory. The plotting commands read saved results without rerunning the simulation.

### Thermal calibration from experimental melt pool geometry

Calibrate heat-source parameters against an AM-Bench IN718 melt pool section using Adam, then evaluate four additional processing conditions.

```bash
uv run --no-sync python -m tasks.thermal_calibration.run \
  --input-dir data/ambench/thermal --output-dir outputs/thermal

uv run --no-sync python -m tasks.thermal_calibration.plot \
  --results outputs/thermal --output-dir outputs/thermal/plots
```

The fitted parameters are saved in `outputs/thermal/thermal_parameters.json`.

### Phase-field calibration from experimental grain structures

Calibrate the IN718 phase-field parameters $m_g$ and $\kappa_g$ against experimental grain morphology using BQNLS.

```bash
uv run --no-sync python -m tasks.phasefield_calibration.run \
  --input-dir data/ambench/phasefield \
  --weights data/weights/vgg16-397923af.pth --output-dir outputs/phasefield

uv run --no-sync python -m tasks.phasefield_calibration.plot \
  --results outputs/phasefield --output-dir outputs/phasefield/plots
```

The default uses frozen calibrated thermal parameters. To use a new thermal calibration, add `--thermal-parameters outputs/thermal/thermal_parameters.json` to the run command.

### Design from a simulated target

Optimize 100 B-spline coefficients defining the SS316L laser power history to approach a target generated from simulation, starting from a different initial grain structure.

```bash
uv run --no-sync python -m tasks.power_design.run_recover \
  --input-dir data/design \
  --weights data/weights/vgg16-397923af.pth --output-dir outputs/recover

uv run --no-sync python -m tasks.power_design.plot \
  --results outputs/recover --output-dir outputs/recover/plots
```

### Design from an assembled target

Optimize the SS316L laser power history to approach an assembled target with columnar-to-equiaxed transition features on both sides and a predominantly columnar center.

```bash
uv run --no-sync python -m tasks.power_design.run_sandwich \
  --input-dir data/design \
  --weights data/weights/vgg16-397923af.pth --output-dir outputs/sandwich

uv run --no-sync python -m tasks.power_design.plot \
  --results outputs/sandwich --output-dir outputs/sandwich/plots
```

Phase-field calibration and both design examples save accepted states in `states/`, the lowest-loss state in `best.npz`, and the last accepted state in `final.npz`. Add `--max-updates 3` to any run command for a shorter run with the same simulation settings.

## Repository structure

```text
src/
├── core/       Physical models, losses, gradients, and optimization
├── utils/      I/O, runtime setup, plotting, and weight preparation
└── tasks/      Experiment programs and settings
data/
├── ambench/    Thermal and phase-field calibration inputs
├── design/     Frozen structures, orientations, nucleation arrays, and targets
└── weights/    Downloaded VGG16 weights
assets/         Overview image and hero GIF
pyproject.toml  Environment and dependency definitions
uv.lock         Locked dependencies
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

## Acknowledgements

- NIST AM-Bench provides the [melt pool measurements](https://doi.org/10.18434/mds2-2718) and [grain microstructure data](https://doi.org/10.18434/mds2-2775).
- The phase-field formulation follows [Yang et al.](https://doi.org/10.1038/s41524-021-00524-6), with SS316L parameters from [Xie et al.](https://doi.org/10.1007/s00366-026-02290-9).
- The visual loss uses [Wasserstein Distortion](https://github.com/balle-lab/wasserstein-distortion) and pretrained VGG16 weights from torchvision. Source and license details are in [THIRD_PARTY.txt](src/core/THIRD_PARTY.txt) and the [included Apache-2.0 license](src/core/wasserstein_distortion.LICENSE).
