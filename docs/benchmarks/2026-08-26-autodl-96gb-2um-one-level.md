# AutoDL 96 GB 2 µm one-level checkpoint benchmark

## Conclusion

`one_level/320` does not run on the RTX PRO 6000 96 GB. The first complete loss-and-backward execution failed with `RESOURCE_EXHAUSTED`: XLA attempted a 1,178,082,529,184-byte allocation (about 1.07 TiB). The next 2 µm production run should therefore remain on `two_level/320`.

No alternative chunk, checkpoint, offload, allocator, or one-level configuration was tested, and no optimization was launched.

## Fixed setup

- GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition, GPU 0, 97,887 MiB, driver 580.95.05
- Benchmark base: `326742356e2969ace1dd2fb7a2260de33e8bbdd4`
- Fixed state: `q=[-0.03,-0.03]`, approximately 184.3847 W / 679.3119 mm/s
- Grid and trajectory: `(50,100,260)`, 2 µm, 14,167 steps, hard-V2 seed 0
- Backward and loss: pullback-reuse custom-VJP, `time_only`, VGG morphology loss, x64
- Allocator: `XLA_PYTHON_CLIENT_PREALLOCATE=false`, memory fraction 0.95, `cuda_malloc_async`
- Only the step-level checkpoint was disabled. The chunk-level checkpoint and chunk size 320 were retained.

## Result

| Mode | Forward steady | Backward steady | Peak VRAM | Result |
| --- | ---: | ---: | ---: | --- |
| two_level/320 | 33.212 s | 558.916 s | 67,287 MiB | production baseline |
| one_level/320 | unavailable | unavailable | not measurable | OOM on first full backward |

The external one-second sampler observed at most 1,733 MiB before failure. This is not a runnable one-level peak: XLA rejected the roughly 1.07 TiB allocation before it could be made. The log also reports that compiler rematerialization reduced its estimate only from 1.07 TiB to 1.07 TiB, far above the 97,887 MiB device capacity. Exit status was 1, and GPU 0 returned to 0 MiB after the process ended.

Because the full backward never completed, there is no one-level steady time, full-grid loss, gradient, or fired/blocked result to compare. Consequently, no speedup or per-backward saving can be claimed.

## Numerical check

A focused scan with a non-divisible remainder passed primal and gradient parity for one-, two-, and three-level rematerialization both locally and directly on AutoDL GPU 0. This validates selector semantics, but it does not replace the missing full-grid scientific comparison after OOM. The existing `two_level/320` baseline remains loss `2.007411241531372`, gradients `(-100.8733520508, 155.9207458496)`, and fired/blocked `215/471`.

## Code impact

The hard-V2 rematerialized scan now accepts `one_level`, implemented by disabling its nested step checkpoint while retaining the chunk checkpoint. The production benchmark selector also accepts this mode. The scientific model, calculation order, custom-VJP, loss, and production default (`two_level`) are unchanged.
