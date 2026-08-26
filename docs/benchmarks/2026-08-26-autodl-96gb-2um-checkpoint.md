# AutoDL 96 GB GPU 2 µm checkpoint benchmark

## Conclusion

The 96 GB GPU runs the existing `two_level/236` checkpoint configuration without OOM. On the same GPU and fixed state, it reduces steady backward time from **709.081 s** to **565.970 s**: **143.111 s saved per backward**, a **1.2529× speedup** (20.183% less wall time). Peak GPU memory rises from **34,525 MiB** to **67,285 MiB**, leaving **30,602 MiB** free relative to the reported 97,887 MiB capacity.

The loss, hard-event counts, and physical gradients are consistent. The next 2 µm production run should therefore use **RTX PRO 6000 96 GB + `two_level/236`**. This benchmark did not launch an optimization.

## Provenance and fixed contract

- Date: 2026-08-26 (Asia/Shanghai)
- GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition, GPU 0, 97,887 MiB
- Driver / reported CUDA: 580.95.05 / 13.0
- Source: `198d16d30b166f2819b12985c5b93668049f8c77`
- PF backward: pullback-reuse custom VJP, `time_only`
- Fixed state: previous acceleration benchmark `u0001.npz`, `q=[-0.03,-0.03]`
- Physical process: `P=184.3846588 W`, `v=679.3118896 mm/s`
- Grid / steps: `(50,100,260)`, 2 µm, 14,167 steps
- Nucleation: hard-V2 continuous-time, Gaussian-bank seed 0
- Loss: VGG morphology, `0.5*style/S0 + 1.5*content/C0`; boundary is monitor-only
- Precision / allocator: `JAX_ENABLE_X64=1`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`, `XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`, `TF_GPU_ALLOCATOR=cuda_malloc_async`
- A/B variable only: `three_level/32×64` versus existing `two_level/236`

Each mode ran in a separate process, in the order three-level then two-level. Peak memory was sampled with `nvidia-smi` at one-second intervals.

## Timing and memory

| Mode | Forward steady | Backward steady | Peak VRAM | Result |
| --- | ---: | ---: | ---: | --- |
| 96 GB + three-level/32×64 | 32.505 s | 709.081 s | 34,525 MiB | complete |
| 96 GB + two-level/236 | 33.996 s | 565.970 s | 67,285 MiB | complete |

The same-GPU checkpoint comparison is:

- backward speedup: `709.080995 / 565.969560 = 1.252861×`
- wall time saved: `143.111436 s` per backward
- wall-time reduction: `20.1827%`
- additional peak memory: `32,760 MiB`
- two-level remaining memory: `30,602 MiB`

Compilation and first execution were kept separate:

| Mode | Forward compile | Forward first execution | Forward compile + first | Backward compile | Backward first execution | Backward compile + first |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| three-level/32×64 | 6.194 s | 33.191 s | 39.384 s | 43.818 s | 711.071 s | 754.888 s |
| two-level/236 | 6.413 s | 34.913 s | 41.326 s | 30.387 s | 568.630 s | 599.017 s |

## Scientific-result consistency

The steady calls produced:

| Quantity | three-level/32×64 | two-level/236 | two minus three |
| --- | ---: | ---: | ---: |
| loss | 2.007411241531372 | 2.007411241531372 | 0 |
| dL/dqP | -100.8733978271 | -100.8734588623 | -6.1035e-5 |
| dL/dqv | 155.9210205078 | 155.9209747314 | -4.5776e-5 |
| dL/dP | -0.5470812945 | -0.5470816255 | -3.3102e-7 |
| dL/dv | 0.2295278839 | 0.2295278165 | -6.7386e-8 |
| fired | 215 | 215 | 0 |
| blocked | 471 | 471 | 0 |

These differences are consistent with floating-point ordering from different rematerialization layouts; there is no visible scientific-result change.

## Historical 32 GB background

At the same source commit, the historical RTX 5090 32 GB `three_level/32×64` reference was approximately **672.525 s** steady backward with **31,216 MiB** peak memory. The new 96 GB three-level result is 709.081 s, so the RTX PRO 6000 is not intrinsically faster for this workload. The 96 GB two-level result is 106.555 s faster than the historical reference, but this is a cross-GPU comparison and is not attributed solely to checkpointing.

## Code impact

No public API or formal scientific source was changed. The benchmark used a transient patch and one-off driver in the ignored result collection to feed the fixed `q` through the production path and capture timing/memory. Those files are evidence only and are not part of the production code commit.
