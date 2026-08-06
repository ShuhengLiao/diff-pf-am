"""Run one shard of seed and no-nucleation endpoint controls."""
import argparse
import json
import os

import jax

from src.pf.ss316l_design.grid_selection import run_robustness_shard


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, default=2)
    args = parser.parse_args()
    print(
        "runtime_environment="
        + json.dumps(
            {
                "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "XLA_PYTHON_CLIENT_PREALLOCATE": os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE"),
                "XLA_PYTHON_CLIENT_MEM_FRACTION": os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION"),
                "TF_GPU_ALLOCATOR": os.environ.get("TF_GPU_ALLOCATOR"),
                "jax_devices": [str(device) for device in jax.devices()],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    rows = run_robustness_shard(args.output_dir, args.shard_index, args.shard_count)
    print(f"shard_index={args.shard_index}")
    print(f"case_count={len(rows)}")
    print("status=complete")


if __name__ == "__main__":
    main()
