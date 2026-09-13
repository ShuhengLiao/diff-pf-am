#!/usr/bin/env bash
# Stage the existing TAO helpers into root/code before invoking this launcher.
set -euo pipefail
root=$1
baseline=$2
python_bin=$3
commit=$4
petsc_python=$5
blas_dir=$6
torch_home=$7
target=$8
gpu=${9:-0}
runtime=${10:-}
test -f "$target"
test ! -e "$root/output"
export LD_LIBRARY_PATH="$blas_dir:${LD_LIBRARY_PATH:-}"
exec bash "$root/code/launch_full_domain_tao.sh" "$root" "$baseline" "$python_bin" \
    "$commit" sandwich "$petsc_python" "$runtime" "$torch_home" "$gpu" 50 '' "$target"
