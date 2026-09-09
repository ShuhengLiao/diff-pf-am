#!/usr/bin/env bash
set -o pipefail
root=$1
python_bin=$2
commit=$3
jaxopt_source=$4
jaxopt_commit=$5
optax_reference_commit=$6
physical_gpu=${7:-0}
set -u
export CUDA_VISIBLE_DEVICES="$physical_gpu" JAX_ENABLE_X64=0 JAX_PLATFORMS=cuda,cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 TF_GPU_ALLOCATOR=cuda_malloc_async
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export TORCH_HOME="$root/cache/torch" MPLBACKEND=Agg MPLCONFIGDIR="$root/cache/mpl" PYTHONUNBUFFERED=1
mkdir -p "$root/logs" "$root/cache/mpl"
cd "$root/production" || exit 2
"$python_bin" "$root/run_sandwich_lbfgsb_2um.py" --production-code "$root/production" \
 --source-dir "$root/source" --input-dir "$root/inputs" --target-archive "$root/source/winner_target.npz" \
 --output-dir "$root/output" --physical-gpu "$physical_gpu" --source-commit "$commit" \
 --jaxopt-source "$jaxopt_source" --jaxopt-commit "$jaxopt_commit" \
 --optax-reference-commit "$optax_reference_commit" 2>&1 | tee "$root/logs/run.log"
run_exit_code=${PIPESTATUS[0]}
printf '%s\n' "$run_exit_code" > "$root/logs/run.exit"
exit "$run_exit_code"
