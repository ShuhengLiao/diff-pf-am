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
**Engine** (`src/`) — imported by both examples:
- `allen_cahn.py` — the phase-field engine: `make_rhs` (Allen–Cahn RHS `rhs(eta, T, m_g, kappa_g)`,
  exact `(Σηᵢ²)²` identity energy); `make_get_T` (transient Goldak temperature — fixed power for
  Example 1, or a per-step power schedule `P(t)` for Example 2); `initialization` (one-hot initial eta).
- `checkpoint.py` — `remat_scan`: in-GPU two-level `jax.checkpoint` sqrt-memory integrator, so gradients
  flow through the long time-integration without storing every step.
- `neper_mesh.py` — Neper raster (`.tesr`) polycrystal reader → `RasterDomain`.
- `arguments.py`, `utils.py` — config parser; mesh / VTK / orientation-color utilities.

**Example 1 — calibration (three steps):**
- `ex1_step1_thermal.py` — step 1: melt-pool geometry calibration `(η, φ1, φ2)` vs AM-Bench melt pools.
- `ex1_step2_grain.py` — step 2: full-scale phase-field mean-AGI calibration `(m_g, κ_g)` (~75 min);
  the `figure` subcommand renders the slide-15 initial/AM-Bench/calibrated grid + `data/vtk/` for ParaView.
- `ex1_step3_todo.py` — step 3 vs the real EBSD `grain.jpg`: `compare-baseline` (initial vs step-2
  calibrated — structure, grain-size distributions, AGI vs distance-to-melt-pool-surface),
  `calibrate-dist` (calibrate to the grain-size distribution / lineal-path), `compare-dist` (same
  comparison with the distribution-calibrated params). Also holds the real case-0 grain target
  (`grain.jpg` boundaries, AGI, size distribution).

**Example 2 — process design:**
- `ex2_design.py` — an NN designs the laser-power schedule `P(t)` to hit a target microstructure (grown
  from a ground-truth schedule `y(t)`), on the transient Goldak thermal (`make_get_T`, calibrated
  `(η,φ1,φ2)` + time-varying power) → Allen–Cahn grains; softmax cross-entropy loss, gradients via
  `checkpoint.remat_scan`. `design` mode optimizes + renders; `forward` mode runs the full-mesh forward.

## Run (from repo root, `uv run python -m src.<name>`)
```bash
# Example 1
uv run python -m src.ex1_step1_thermal               # step 1: melt-pool calibration
uv run python -m src.ex1_step2_grain                 # step 2: grain mean-AGI calibration (full-scale, ~75 min)
uv run python -m src.ex1_step2_grain figure          # step 2: slide-15 grid + data/vtk/case{0-4}_calibrated.vtk
uv run python -m src.ex1_step3_todo compare-baseline # step 3: initial vs step-2 calibrated vs real grain.jpg
uv run python -m src.ex1_step3_todo calibrate-dist   # step 3: calibrate to grain-size distribution (~45 min)
uv run python -m src.ex1_step3_todo compare-dist     # step 3: same comparison with distribution params
uv run python -m src.ex1_step3_todo soft-boundary    # step 4: soft-boundary map and gradient diagnostics

# Example 2  (full run is 300x100x50 = 1.5M cells; EX2_ITERS=N sets iterations)
uv run python -m src.ex2_design                      # NN P(t) design at full resolution → data/figures/ex2_*.png
uv run python -m src.ex2_design forward              # full-mesh forward under the ground-truth P_gt(t)
uv run python -m src.ex2_design design reduced       # quick coarse-mesh sanity run

# Quick soft-boundary smoke test
uv run python -m src.ex1_step3_todo soft-boundary --n-steps 1 --overwrite
```
The step-3 comparisons read the calibrated parameters written by `ex1_step2_grain`
(`data/numpy/grain_params.npy`) and `calibrate-dist` (`data/numpy/grain_real_lineal_params.npy`), so run
those first.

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
