# AutoDL 96 GB 2 µm two-level chunk benchmark

## Conclusion

`two_level/320` is the fastest measured configuration. It reduces steady backward from **565.970 s** to **558.916 s**, saving **7.053 s** per backward for a **1.0126× speedup** (1.246% less wall time). The benefit is small, but peak VRAM remained effectively unchanged at **67,287 MiB**, leaving **30,600 MiB** free. The next 2 µm production run should use `two_level/320`.

Increasing the chunk again to 336 was slower than 320. The planned one-adjustment limit was reached, so no further chunk, one-level, or remat configurations were tested. No optimization was launched.

## Fixed setup

- GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition, GPU 0, 97,887 MiB, driver 580.95.05
- Benchmark base: `9241b8cb05804bbff65567ba522baedb6591169d`
- Scientific implementation: pullback-reuse custom-VJP from `198d16d30b166f2819b12985c5b93668049f8c77`
- Fixed state: `q=[-0.03,-0.03]`, approximately 184.3847 W / 679.3119 mm/s
- Grid and trajectory: `(50,100,260)`, 2 µm, 14,167 steps, hard-V2 seed 0
- Backward and loss: `time_only`, VGG morphology loss, x64
- Only the two-level chunk size changed.

## Results

| Mode | Forward steady | Backward steady | Peak VRAM | Remaining VRAM | vs 236 |
| --- | ---: | ---: | ---: | ---: | ---: |
| two_level/236 | 33.996 s | 565.970 s | 67,285 MiB | 30,602 MiB | baseline |
| two_level/320 | 33.212 s | 558.916 s | 67,287 MiB | 30,600 MiB | 7.053 s saved; 1.0126× |
| two_level/336 | 32.313 s | 563.000 s | 67,287 MiB | 30,600 MiB | 2.969 s saved; 1.0053× |

The first backward calls were 568.630 s for the historical 236 baseline, 558.090 s for 320, and 563.210 s for 336. First and steady calls therefore give the same ordering: 320, 336, 236.

Contrary to the initial estimate, increasing the chunk from 236 to 320 or 336 did not consume an additional 20–25 GB on this workload. The measured peak changed by only 2 MiB. No additional profiling was added to explain the allocator/checkpoint memory composition.

## Numerical check

All modes produced loss `2.007411241531372` and fired/blocked counts `215/471`.

| Mode | dL/dqP | dL/dqv | Difference from 236 |
| --- | ---: | ---: | ---: |
| two_level/236 | -100.8734588623 | 155.9209747314 | baseline |
| two_level/320 | -100.8733520508 | 155.9207458496 | +1.0681e-4, -2.2888e-4 |
| two_level/336 | -100.8733444214 | 155.9209442139 | +1.1444e-4, -3.0518e-5 |

These are small rematerialization-order floating-point differences; the loss and hard-event trajectory are unchanged.

## Code impact

No formal scientific source, public API, or production default was changed. The selectable chunk argument existed only in the ignored one-off benchmark driver. The local commit contains this benchmark record only.
