"""Run the compact-sphere operator gate and write a machine-readable report."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import jax


def run(out_dir):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    reports = out_dir / "reports"
    logs = out_dir / "logs"
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "unittest",
        "src.pf.gaussian_nucleation.tests.test_compact_sphere",
        "-v",
    ]
    started = time.perf_counter()
    completed = subprocess.run(
        command,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    elapsed = time.perf_counter() - started
    (logs / "stage_a_tests.log").write_text(
        completed.stdout, encoding="utf-8"
    )
    report = {
        "stage": "A",
        "model": "Gaussian compact-sphere nucleation",
        "pass": completed.returncode == 0,
        "return_code": int(completed.returncode),
        "test_module": (
            "src.pf.gaussian_nucleation.tests.test_compact_sphere"
        ),
        "elapsed_seconds": elapsed,
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
        "command": command,
    }
    (reports / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)
    if not report["pass"]:
        raise SystemExit(completed.returncode)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    run(parser.parse_args().out_dir)


if __name__ == "__main__":
    main()
