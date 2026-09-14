#!/usr/bin/env bash
# Reuse the frozen run's target, q22 and WD0 with a fresh native BQNLS history.
set -euo pipefail
root=$1
source_run=$2
python_bin=$3
commit=$4
petsc_python=$5
runtime=$6
torch_home=$7
gpu=${8:-0}
target="$source_run/target/reachable_sandwich_target.npz"
state="$source_run/output/numpy/u22.npz"
normalization="$source_run/output/normalization.json"
for input in "$target" "$state" "$normalization"; do test -f "$input"; done
test ! -e "$root/output"
exec bash "$root/code/launch_full_domain_tao.sh" "$root" "$root/baseline" \
    "$python_bin" "$commit" sandwich "$petsc_python" "$runtime" "$torch_home" \
    "$gpu" 50 '' "$target" "$state" "$normalization"
