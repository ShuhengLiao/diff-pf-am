# Repository Guidelines

## Canonical Hard-Morphology Boundary Figure Loop

Unless the user explicitly requests a different diagnostic, use the following fixed pipeline for
SS316L hard-morphology image plates. This is the canonical display contract; do not silently replace
it with a physical `solid-solid` boundary mask.

### 1. Retain forward states before plotting

- A completed hard-forward workflow must persist the morphology-bearing forward fields before or
  together with the final figure. At minimum retain full-domain `eta` and `maximum_temperature` for
  every displayed state, plus labels, process values, `shape_zyx`, spacing, center `xz_index`,
  liquidus temperature, orientation colors, schema version, and original dtypes.
- Store them in a compressed NPZ under the result collection's `numpy/` directory. Load with
  `allow_pickle=False`; validate schema, labels, shapes, dtypes, and process-array dimensions.
- If a valid retained NPZ exists, all redraws, crop/layout changes, and boundary-style corrections
  must use that NPZ locally. Do not rerun the phase-field forward merely to redraw a figure. Rerun a
  forward only when the required state is absent or corrupt and the user authorizes recomputation.
- The Stage V2-4X writer is `_save_cross_init_forward_states`; the canonical offline entrypoint is
  `python -m src.pf.tasks.stochastic_gradient.render_cross_init_morphology_forward_states --input
  INPUT.npz --output OUTPUT.png`.

### 2. Fixed pixel semantics

- Use the full center-XZ section with no morphology crop, no rotation, and no z remapping. For the
  current 5 µm V2 domain this is `x=0–520 µm`, `z=0–100 µm`, and `y_index=20`.
- Compute `dominant_xz = argmax(eta_xz, axis=-1)` over the entire XZ domain, independent of phase.
- Define the per-state colored melt region by
  `melted_xz = maximum_temperature_xz >= liquidus_temperature`. This display mask is not the fixed
  VGG-loss ROI and must not inherit its crop or padding.
- Start the RGB image as pure white. Inside `melted_xz`, assign the IPF color of `dominant_xz`
  without testing `final_solid`; outside `melted_xz`, keep pure white without gray/white solid-liquid
  shading.
- Draw black interfaces wherever adjacent full-domain `dominant_xz` IDs differ. Boundary eligibility
  is all `True`: do not gate the display outline by `solid`, `melted`, ROI, `phi`, or temperature.
  Use the established edge-centered renderer so every argmax region is outlined both inside and
  outside the colored melt region.
- These black lines are **argmax segmentation outlines for visualization**, not the physical
  `solid-solid` grain-boundary monitor. Keep `boundary_hat`, soft-boundary losses, and physical
  boundary diagnostics separate; never reuse their masks to suppress morphology-plate outlines.

### 3. Layout and output

- Reuse the established horizontal morphology-plate layout: white background, hard IPF colors,
  black outlines, full dark frame, inward ticks, no grid, short English labels, and identical physical
  extent across panels.
- For the V2-4X comparison, keep exactly `Initial A | Best | Target B` unless the user requests a
  different panel set. Do not add explanatory small text inside the figure.
- Preserve the task's requested export scope. The current V2-4X artifact is PNG-only; broader figure
  tasks follow the repository-wide SVG/PDF/high-resolution-PNG rules above.

### 4. Closed-loop verification

1. Unit-test that a melted but non-solid cell with a different argmax ID still produces a black
   interface; also test an outside-melt non-solid cell. This catches accidental reintroduction of
   `solid-solid` or ROI masking.
2. Unit-test NPZ round-trip shape/dtype preservation and render directly from the retained archive
   while forbidding any hard-forward call.
3. Run the targeted tests, `py_compile`, `git diff --check`, and the figure-source preflight on the
   underlying plotting implementation. For the explicitly PNG-only V2-4X artifact, record and accept
   only vector/editable-text/TIFF findings caused by the format override; do not create extra formats
   merely to clear them.
4. Render from the retained NPZ, inspect the PNG at intended physical size, and explicitly check the
   Initial panel's left/right edge regions for missing outlines before delivery.
5. If an outline appears missing, compare the rendered alpha map against the all-domain
   `hard_orientation_boundary(dominant_xz, ones_like(dominant_xz, bool))` result. Fix the renderer or
   overlay alignment; do not alter physics, rerun optimization, or invent a phase mask.

## Default Phase-Field Model

Unless the user explicitly requests an ablation, legacy reproduction, or a different physical model,
run the current `src.pf` model with all three components enabled:

1. Allen–Cahn phase-field evolution
2. grain-boundary anisotropy
3. hard-forward/soft-backward nucleation

Changing the image observation or loss (for example soft boundary versus image ST) does not change
this default physical-model combination.

### Current Scientific Baseline

- Scientific baseline commit: `becb056cba404da41e64ff011cc980887362a4d8`.
- The authoritative experimental implementation is corrected continuous-time hard nucleation:
  rejected crossing attempts probe hard eligibility but do not commit their temporary PF `eta/time`,
  while only events that actually fire commit continuous-time PF advancement and full hard
  implantation.
- The authoritative objective is `roi_soft_boundary(beta=100)` plus the full VGG loss, melt-mask
  loss, and overflow penalty. Legacy integer-time nucleation and legacy rejected-attempt
  segmentation are diagnostic/benchmark paths only and must not become the default.
- Performance-only changes must preserve the baseline forward, hard-event trajectory, loss, and
  gradient. A performance-equivalent implementation is authoritative only after those gates pass.

## Default SS316L Design Domain

For the current SS316L ROI-VGG/Design workflow, use `520 × 200 × 100 µm`
(`260 × 100 × 50`, 1.30M cells at 2 µm spacing) as the default optimization domain. Keep
`Y=200 µm` and `Z=100 µm`; the validated melt pool already spans 172 µm in Y and 92 µm in Z, so
neither direction has enough demonstrated margin for further reduction. Use the former
`600 × 200 × 100 µm` domain only for Full-domain reference/regression runs or when the user
explicitly requests it.

This default is based on the completed GPU screen in
`data/local_results/20260809_112215_ss316l_design_x_domain_screen/`: Full and X=520 both produced a
`482 × 172 × 92 µm` melt pool, identical hard melt/ROI masks and orientation IDs in the common
domain, zero baseline ROI/Design loss drift, and a Full-vs-reduced gradient cosine of effectively
1.0 at `190 W / 400 mm/s`, with matching `dL/dP` and `dL/dv` signs. The reduction changes cells from
1.50M to 1.30M; measured full-forward peak memory fell 24.3% and runtime fell 7.6%. Construct the
reduced problem only by cropping the Full domain's X tail while preserving 2 µm resolution,
absolute coordinates, initial grains, and the common Gaussian bank. Do not infer that X=500 µm is
safe: the padded ROI reaches 500 µm, so 520 µm is the smallest validated default.

### JAX dtype 与 checkpoint 长期规则

- 每个进入 `jax.lax.scan`、`jax.lax.while_loop`、`jax.lax.cond` 或 rematerialized scan 的
  状态字段都必须有明确的 dtype 契约。不同字段可以有意使用不同精度（例如 `eta=float32`、
  温度状态为 `float64`），但同一字段在循环输入、每一步输出和 checkpoint 恢复后必须保持
  完全相同的 shape 和 dtype；不得依赖 Python、NumPy 或 JAX 的隐式类型提升。
- `JAX_ENABLE_X64` 必须在导入 JAX 和项目模块之前设置。不得通过关闭 float64 来掩盖
  dtype 错误；启用或关闭 x64 后，程序都应在进入循环前显式构造符合当前运行契约的状态。
- 保存 NPZ/checkpoint 时默认保留运行时数组的原始 dtype。除非文件格式契约明确规定并有
  恢复测试，否则不得为了省空间而无条件写成 `float32`。机器可读元数据必须记录每个状态
  字段的名称、shape、dtype 和 checkpoint schema/version。
- 从 checkpoint 恢复时，不能直接相信文件中的 dtype。进入 JAX 循环前，必须根据当前模型
  生成的参考量或明确的 dtype 配置，对每个恢复字段逐项校验并在边界处显式转换；转换后再次
  断言 shape/dtype。不要把整个状态树粗暴地统一转换成 `eta.dtype`。
- 任何修改状态、时间积分、checkpoint 或恢复逻辑的工作，都必须同时测试 fresh run 和
  checkpoint resume。至少包含：保存前后字段的 shape/dtype 对照、恢复后的第一步，以及一个
  reduced short scan；严格测试使用 `JAX_ENABLE_X64=1`，并在项目支持 x64 关闭运行时补充
  `JAX_ENABLE_X64=0` smoke。
- 远端长作业提交前，先用与正式作业完全相同的 x64 和 checkpoint 设置运行恢复 smoke。
  `scan body function carry input and carry output must have equal types` 属于状态数据契约失败，
  不是 OOM、NaN 或 GPU 故障；应先定位发生变化的具体字段，不得用宽泛的强制类型转换绕过。

### Stage V2 5 µm TESR launch contract

All Stage V2 5 µm stochastic-gradient runners that call
`build_poc_problem(tesr_path)` have two distinct TESR inputs. Do not interchange them:

- Run from the deployed `code/` repository root. The internal 2 µm reference is the
  repo-relative `data/neper/ex2_full/raster.tesr` with grid `300 × 100 × 50`; it is
  used to construct the full grain/orientation reference and is not the CLI input.
- Pass `data/neper/ex2_full_5um/raster.tesr` to `--tesr`. Its required grid is
  `120 × 40 × 20`.
- Before launching JAX or a GPU job, record the code-root working directory, absolute
  CLI TESR path, and parsed TESR grid in the log. A `300 × 100 × 50` CLI grid means
  the internal 2 µm reference was passed by mistake.

## GPU memory settings

For the full AM-Bench VGG soft-boundary calibration (`100^3` cells, `30` orientations,
`7500` steps), submit with the following memory settings before Python starts:

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false
XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
TF_GPU_ALLOCATOR=cuda_malloc_async
```

The calibration may place VGG on the same GPU as JAX (`--vgg-device cuda`) only when all
three settings are present. The previous full-chain OOM occurred because the job omitted
`XLA_PYTHON_CLIENT_MEM_FRACTION=0.95` and did not use the async allocator.

SS316L full-grid reverse-mode 的短时间快速验证配置如下。短期梯度、
小迭代优化或不超过约 100 iter 的验证，默认优先使用单张 RTX 5090，并采用三级
checkpoint `inner=32, block=2048`
（即 `remat_inner_steps=32, remat_chunks_per_block=64`）。该配置已有完整 31,667 步
warm `value_and_grad` 约 `33.05 s/iter`、真实峰值约 `31,562 MiB` 的记录。短跑可以接受它
超过旧的 `30,000 MiB` 性能验证线；不得因此宣称旧验证门通过，也不得覆盖或放宽用户当前
明确指定的正式显存门。启动前仍必须设置并记录
`XLA_PYTHON_CLIENT_PREALLOCATE=false`、`XLA_PYTHON_CLIENT_MEM_FRACTION=0.95` 和
`TF_GPU_ALLOCATOR=cuda_malloc_async`，确认 GPU 空闲，并用一次 warm smoke 复核当前代码与环境。
RTX 5090 实际总显存约 `32,607 MiB`，因此该配置只剩约 `1,045 MiB` 余量：可以作为默认，
但不是宽松余量；VGG 保持 CPU、不得在同卡增加其他显存消费者。若出现 OOM 或实测明显漂移，
停止并报告，不要静默切换到极慢的省显存 checkpoint。
