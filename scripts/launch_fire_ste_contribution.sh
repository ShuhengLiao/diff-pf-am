#!/usr/bin/env bash
set -o pipefail
run_root=$1
python_bin=$2
case_name=$3
stage=${4:-gradient}
set -u
export CUDA_VISIBLE_DEVICES=1 JAX_ENABLE_X64=0 JAX_PLATFORMS=cuda,cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 TF_GPU_ALLOCATOR=cuda_malloc_async
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export PYTHONPATH="$run_root/code" PYTHONUNBUFFERED=1
cd "$run_root/code" || exit 2
mkdir -p "$run_root/logs"
"$python_bin" -u scripts/diagnose_fire_ste_contribution.py --case "$run_root/$case_name.json" \
    --output "$run_root/output" --stage "$stage" 2>&1 | tee "$run_root/logs/${case_name}_${stage}.log"
run_exit_code=${PIPESTATUS[0]}
printf '%s\n' "$run_exit_code" > "$run_root/logs/${case_name}_${stage}.exit"
exit "$run_exit_code"
