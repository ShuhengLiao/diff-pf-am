#!/usr/bin/env bash
set -o pipefail
root=$1
source_run=$2
d1_run=$3
python_bin=$4
commit=$5
torch_home=$6
set -u
export CUDA_VISIBLE_DEVICES=0 JAX_ENABLE_X64=0 JAX_PLATFORMS=cuda,cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 TF_GPU_ALLOCATOR=cuda_malloc_async
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export PYTHONPATH="$root/deps/python:$root/code:$source_run/production"
export TORCH_HOME="$torch_home" MPLBACKEND=Agg MPLCONFIGDIR="$root/cache/mpl" PYTHONUNBUFFERED=1
mkdir -p "$root/cache/mpl" "$root/logs"
cd "$source_run/production" || exit 2
for solver in tao mma; do
    nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits > "$root/logs/${solver}_gpu_before.txt" || exit 3
    if test -s "$root/logs/${solver}_gpu_before.txt"; then
        echo "STOP: GPU0 occupied before $solver"
        exit 3
    fi
    mkdir -p "$root/$solver/logs"
    "$python_bin" "$root/code/run_mirror_${solver}_diagnostic.py" \
        --source-run "$source_run" --d1-run "$d1_run" --output-dir "$root/$solver/output" \
        --experiment-commit "$commit" 2>&1 | tee "$root/$solver/logs/run.log"
    run_exit_code=${PIPESTATUS[0]}
    printf '%s\n' "$run_exit_code" > "$root/$solver/logs/run.exit"
    if test "$run_exit_code" -ne 0; then
        exit "$run_exit_code"
    fi
done
"$python_bin" "$root/code/plot_mirror_optimizer_ab.py" --root "$root" 2>&1 | tee "$root/logs/plot.log"
run_exit_code=${PIPESTATUS[0]}
exit "$run_exit_code"
