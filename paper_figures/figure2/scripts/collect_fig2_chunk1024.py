"""Measure only the missing 32 x 32 full-production checkpoint configuration."""
import json
import numpy as np
from fig2_production import (SETTINGS, build_experiment, compare_states, evaluate,
                            gpu_info, load_production, parser, write_json)


def main():
    cli = parser(__doc__)
    cli.add_argument("--reference-state", type=__import__("pathlib").Path, required=True)
    args = cli.parse_args()
    for key in ("frozen", "observation_module", "output_dir", "reference_state"):
        setattr(args, key, getattr(args, key).resolve())
    args.output_dir.mkdir(parents=True, exist_ok=False)
    gpu = gpu_info(args.gpu)
    SETTINGS["chunk1024"] = dict(remat_mode="three_level", remat_inner_steps=32, remat_chunks_per_block=32)
    loaded = load_production(args)
    experiment = build_experiment(args, loaded, "chunk1024")
    with np.load(args.reference_state, allow_pickle=False) as z:
        reference = {k:z[k] for k in z.files}
    samples, comparisons = [], []
    for index in range(4):
        state, seconds, peak = evaluate(experiment, reference["q"], gradient=True, gpu=args.gpu)
        comparisons.append(compare_states(reference, state))
        samples.append(dict(warmup=index == 0, seconds=seconds, peak_memory_gb=peak))
        write_json(args.output_dir / "progress.json", dict(samples=samples, comparisons=comparisons))
    write_json(args.output_dir / "fig2c_1024_result.json", dict(
        chunk_size=1024, inner_steps=32, chunks_per_block=32, level=3,
        peak_memory_gb=max(r["peak_memory_gb"] for r in samples),
        runtime_s=float(np.median([r["seconds"] for r in samples[1:]])),
        samples=samples, comparisons=comparisons, gpu=gpu, production=loaded[-1], complete=True))
    print(json.dumps(dict(event="chunk1024_complete", samples=samples)), flush=True)


if __name__ == "__main__":
    main()
