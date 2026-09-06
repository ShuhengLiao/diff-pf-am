"""Compare the retained DISTS lr=0.01 continuation and fresh lr=0.1 runs."""
import argparse
import json
import os
from pathlib import Path

from src.pf.tasks.stochastic_gradient import analyze_bspline_dists_region_vgg_2um as shared

RUNS = {"DISTS lr=0.01": "01_cuhk100_dists_continue_lr001",
        "DISTS lr=0.1": "02_cuhk100_dists_fresh_lr01"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ab-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target-archive", type=Path, required=True)
    parser.add_argument("--geometry-root", type=Path)
    args = parser.parse_args()
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["JAX_ENABLE_X64"] = "0"
    cfg = json.loads((args.ab_root / "runs/01_gpu0_rectangular/reports/run_config.json").read_text())
    target, target_boundary = shared.old.load_target(args, cfg)
    shared.final(args, cfg, target, target_boundary, runs=RUNS)


if __name__ == "__main__":
    main()
