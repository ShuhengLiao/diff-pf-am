"""Compare forward-only startup artifacts from the two MLP runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.pf.tasks.stochastic_gradient.run_hard_v2_mlp_time_control_50step_2um import (
    compare_startup_artifacts,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--time-only", required=True, type=Path)
    parser.add_argument("--joint-st", required=True, type=Path)
    arguments = parser.parse_args()
    report = compare_startup_artifacts(arguments.time_only, arguments.joint_st)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    if not report["passed"]:
        raise RuntimeError("cross-host MLP startup parity failed")


if __name__ == "__main__":
    main()
