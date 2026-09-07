#!/usr/bin/env bash
set -o pipefail
run_root=$1
python_bin=$2
stage=$3
input_dir=$4
source150=$5
source300=$6
set -u
mkdir -p "$run_root/logs"
code_root="$run_root/code"
export CUDA_VISIBLE_DEVICES=1
export JAX_ENABLE_X64=0 JAX_PLATFORMS=cuda,cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 TF_GPU_ALLOCATOR=cuda_malloc_async
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export PYTHONPATH="$code_root" PYTHONUNBUFFERED=1
cd "$code_root" || exit 2
"$python_bin" -u scripts/audit_pf_custom_vjp.py --stage "$stage" \
    --input-dir "$input_dir" --output-dir "$run_root/output" \
    --source150 "$source150" --source300 "$source300" 2>&1 | tee "$run_root/logs/$stage.log"
run_exit_code=${PIPESTATUS[0]}
printf '%s\n' "$run_exit_code" > "$run_root/logs/$stage.exit"
exit "$run_exit_code"
