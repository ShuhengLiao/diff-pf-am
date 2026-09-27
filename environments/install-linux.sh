#!/usr/bin/env bash
# Run with an activated Python 3.10 environment and a working NVIDIA driver.
# Native TAO installation follows build-petsc.sh; thermal calibration does not need it.
set -euo pipefail
release_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python -m pip install -r "$release_dir/environments/thermal-linux.txt" -c "$release_dir/environments/cuda-constraints.txt"
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cu128 \
    torch==2.11.0+cu128 torchvision==0.26.0+cu128
python -m pip install -e "$release_dir[visual,test]" -c "$release_dir/environments/cuda-constraints.txt"
