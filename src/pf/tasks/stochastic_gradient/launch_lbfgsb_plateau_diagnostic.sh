#!/usr/bin/env bash
set -o pipefail
root=$1
plateau=$2
python_bin=$3
commit=$4
jaxopt_commit=$5
task=$6
torch_home=$7
set -u
export CUDA_VISIBLE_DEVICES=0 JAX_ENABLE_X64=0 JAX_PLATFORMS=cuda,cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 TF_GPU_ALLOCATOR=cuda_malloc_async
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export PYTHONPATH="$root/jaxopt-local:$plateau/production"
export TORCH_HOME="$torch_home" MPLBACKEND=Agg MPLCONFIGDIR="$root/cache/mpl" PYTHONUNBUFFERED=1
mkdir -p "$root/logs" "$root/cache/mpl"
cd "$plateau/production" || exit 2
"$python_bin" "$root/run_lbfgsb_plateau_diagnostic.py" --plateau-run "$plateau" \
 --output-dir "$root/output" --jaxopt-source "$root/jaxopt-local" --task "$task" \
 --experiment-commit "$commit" --jaxopt-commit "$jaxopt_commit" --physical-gpu 0 2>&1 | tee "$root/logs/run.log"
run_exit_code=${PIPESTATUS[0]}
printf '%s\n' "$run_exit_code" > "$root/logs/run.exit"
exit "$run_exit_code"
