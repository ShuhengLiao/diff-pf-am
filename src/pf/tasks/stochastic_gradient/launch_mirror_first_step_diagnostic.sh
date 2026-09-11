#!/usr/bin/env bash
set -o pipefail
root=$1
source_run=$2
plateau=$3
python_bin=$4
petsc_python=$5
gpu=$6
next_state=$7
commit=$8
torch_home=$9
blas=${10}
set -u
export CUDA_VISIBLE_DEVICES="$gpu" JAX_ENABLE_X64=0 JAX_PLATFORMS=cuda,cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 TF_GPU_ALLOCATOR=cuda_malloc_async
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export PYTHONPATH="$petsc_python:$root/code:$source_run/production"
export LD_LIBRARY_PATH="$blas:${LD_LIBRARY_PATH:-}"
export TORCH_HOME="$torch_home" PYTHONUNBUFFERED=1 MPLBACKEND=Agg
mkdir -p "$root/logs"
trap 'rc=$?; printf "%s\n" "$rc" > "$root/logs/run.exit"' EXIT
cd "$source_run/production" || exit 2
nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits > "$root/logs/gpu_before.txt" || exit 3
if test -s "$root/logs/gpu_before.txt"; then
    echo 'STOP: assigned GPU occupied'
    exit 3
fi
"$python_bin" "$root/code/run_mirror_first_step_diagnostic.py" --source-run "$source_run" --plateau-state "$plateau" --output-dir "$root/output" --next-state "$next_state" --experiment-commit "$commit" 2>&1 | tee "$root/logs/run.log"
run_exit_code=${PIPESTATUS[0]}
exit "$run_exit_code"
