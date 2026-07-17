# Differentiable Phase-field Simulation for Microstructure Tailoring in AM

A JAX / GPU, fully-differentiable Allen–Cahn grain-evolution solver with a moving (Goldak) heat source,
made invertible by a memory-efficient checkpoint adjoint. It supports two inverse problems for laser
powder-bed-fusion additive manufacturing:

- **Example 1 — parameter identification** against real AM-Bench 2022 data (three steps): (1) *thermal*
  calibration of the melt-pool geometry, (2) full-scale *phase-field* calibration of the grain-energy /
  gradient-energy coefficients, and (3) validation vs. the experimental grain structure.
- **Example 2 — high-dimensional process design**: a neural network outputs a time-varying laser power
  `P(t)`; gradient-based optimization drives the simulated microstructure toward a target.

`diff_PF.pdf` is the accompanying slide deck describing the method.

## Setup
```bash
uv venv
uv pip install -r requirements.txt       # jax, numpy, scipy, optax, matplotlib, meshio, pyvista, orix
# Neper (polycrystal mesh generator) must be on PATH. If it is not installed in the uv-managed
# environment, install/provide it externally and set NEPER_BIN below.
```
Run everything through `uv run` **from the repo root** so the `src` package resolves:
```bash
export PYTHONPATH=$(pwd)
export CUDA_VISIBLE_DEVICES=0            # pick a GPU (JAX otherwise uses all visible devices)
# If `neper` is not on PATH, point to it explicitly:
export NEPER_BIN=/path/to/neper
```

## Repository layout

- `src/pf/` — current phase-field implementation, nucleation model, tasks, and tests.
- `src/reference_code/` — retained historical heat-source and VGG-ST calibration workflows.
- `src/legacy/` — superseded implementations, exploratory diagnostics, and comparison workflows.
- `src/allen_cahn.py`, `src/checkpoint.py`, `src/neper_mesh.py`, `src/arguments.py`, and `src/utils.py`
  — shared compatibility modules still used by the current tasks and reference workflows.

See `src/reference_code/README.md` and `src/legacy/README.md` for the detailed split.

## Run (from repo root)
```bash
# Reference calibration workflows
uv run python -m src.reference_code.thermal_calibration       # retained melt-pool calibration
uv run python -m src.reference_code.vgg_st.calibrate          # retained VGG-ST phase-field calibration

# Current process design (full run is 300x100x50 = 1.5M cells)
uv run python -m src.pf.tasks.design_power           # current NN P(t) design
uv run python -m src.pf.tasks.check_power_gradient   # current full value-and-gradient check

# Quick VGG-ST preflight
uv run python -m src.reference_code.vgg_st.calibrate --n-steps 1 --chunk 1 --preflight-only
```

## Current phase-field calibration

The main calibration workflow is the `src.pf` single-ST + solid-mask model. The phase-field
simulation uses hard-forward/soft-backward nucleation (the single straight-through estimator), while
the VGG observation is the differentiable soft boundary restricted to solid material. It optimizes
`m_g`, `kappa_g`, and `rate_scale` together for 500 iterations by default.

The nucleation-rate coordinate is dimensionless:

```text
rho = log(rate_scale / 1e-4) / log(100)
rate_scale = 1e-4 * 100**rho
```

Thus `rho = 0, 0.5, 1` corresponds to `rate_scale = 1e-4, 1e-3, 1e-2`. The optimizer sees one scalar
loss:

```text
L_total = L_VGG + lambda * (ReLU(-rho) + ReLU(rho - 1))
```

The range penalty is exactly zero for `1e-4 <= rate_scale <= 1e-2`. A completed full-model probe over
five rate values and all four boundary-beta stages measured
`max(abs(dL_VGG / d rho)) = 33.6102`; ten times that value is `336.102`, so the production workflow
rounds upward and fixes `lambda = 400`. Production runs enter optimization directly and do not repeat
the probe. No gradient clipping or projection is applied to `rho`; any temporary range violation is
recorded in the report.

For the current `cuhk100` run, GPU 1 is the only allowed device. Do not fall back to GPU 0:

```bash
export CUDA_VISIBLE_DEVICES=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export TF_GPU_ALLOCATOR=cuda_malloc_async
uv run python -m src.pf.tasks.calibrate_vgg_single_st_solid_rate_penalty \
  --vgg-device cuda
```

The default output is `data/local_results/pf/vgg_single_st_solid_rate_relu_i500/`, with logs,
parameter/gradient histories, full and final-100-iteration trends, final maps, seed validation, and
JSON reports stored in type-specific subdirectories.

The gradient-clipped entrypoints and
`src.pf.tasks.calibrate_vgg_single_st_solid_rate_penalty_legacy` are historical experiments retained
for reproducibility; they are not the recommended calibration path.

## Data
`data/ambench/` holds the real **AM-Bench 2022** experimental inputs:
- `melt_pool/exp{0-4}.npy` — melt-pool cross-sections for the 5 single-track cases (Example 1, step 1).
- `grain/` — case-0 grain structure from the EBSD image `grain.jpg`: `gb.npy` (grain boundaries) and
  `mask.npy` (melt-pool mask); line-intercept AGI = 8.94 / 9.17 µm (Example 1, steps 2–3).

`data/neper/`, `data/figures/`, `data/numpy/`, `data/vtk/` are **generated** by running the code and are
git-ignored — they are recreated on first run (the first run needs Neper to build the polycrystal mesh).

## Roadmap / TODO
A working two-example baseline; natural next directions (good student projects):

1. **Richer phase-field physics.**
   - *Anisotropy* — give the grain-boundary energy/mobility a crystallographic dependence (the
     `anisotropy` knob in `arguments.py` is currently unused): inclination- and misorientation-dependent
     `κ_g` / mobility so grains grow competitively along preferred ⟨100⟩ directions (realistic textures).
   - *Nucleation* — the model currently only grows/shrinks the pre-seeded grains; add undercooling-driven
     stochastic nucleation of new grains in the melt → the columnar-to-equiaxed transition (CET) and
     equiaxed zones. (Also worth exploring: latent heat / two-way thermal coupling, solute/curvature effects.)

2. **Calibration — deeper analysis + a more realistic loss.**
   - Quantify identifiability / uncertainty of the calibrated `(m_g, κ_g)` (conditioning, sensitivity),
     and cross-validate across cases 0–4 rather than case 0 alone.
   - Replace the single-slice AGI target with a more faithful loss: full grain-size distribution +
     crystallographic texture (ODF) + spatial two-point statistics, on a clean, resolution-consistent
     melt-pool mask (see the `ex1_step3_todo` groundwork).

3. **Design — richer objectives & settings.**
   - Explore different initial settings (initial polycrystals, domain / scan geometry, power range).
   - Drive the design by **statistics** or **ML-similarity** losses (match a target grain-size
     distribution / texture / perceptual similarity) instead of exact per-cell matching — more physical
     and better-posed than the current cross-entropy objective.

4. **Multi-track / multi-layer.**
   - Extend the single-track design and forward to multi-track hatching and multi-layer builds (with
     inter-track / inter-layer remelting), toward part-scale microstructure control.
