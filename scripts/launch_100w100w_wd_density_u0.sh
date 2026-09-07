#!/usr/bin/env bash
set -o pipefail
run_root=$1
python_bin=$2
input_dir=$3
comparison_dir=$4
reference50_dir=$5
reference150_dir=$6
source_commit=$7
set -u
mkdir -p "$run_root/logs"
code_root=$(realpath "$run_root/../code")
export CUDA_VISIBLE_DEVICES=1
export JAX_ENABLE_X64=0 JAX_PLATFORMS=cuda,cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 TF_GPU_ALLOCATOR=cuda_malloc_async
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export PYTHONPATH="$code_root" PYTHONUNBUFFERED=1
cd "$code_root" || exit 2
"$python_bin" -u -m src.pf.tasks.stochastic_gradient.diagnose_100w100w_wd_density_u0_2um \
    --input-dir "$input_dir" --output-dir "$run_root/output" --comparison-dir "$comparison_dir" \
    --reference50-dir "$reference50_dir" --reference150-dir "$reference150_dir" --source-commit "$source_commit" 2>&1 | tee "$run_root/logs/run.log"
run_exit_code=${PIPESTATUS[0]}
printf '%s\n' "$run_exit_code" > "$run_root/logs/run.exit"
exit "$run_exit_code"
