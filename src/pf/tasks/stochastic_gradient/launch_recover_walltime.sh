#!/usr/bin/env bash
set -o pipefail
root=$1
python_bin=$2
method=$3
gpu=$4
torch_home=$5
commit=$6
petsc_deps=${7:-}
set -u
export CUDA_VISIBLE_DEVICES="$gpu" JAX_ENABLE_X64=0 JAX_PLATFORMS=cuda,cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 TF_GPU_ALLOCATOR=cuda_malloc_async
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export PYTHONPATH="$root/code:$root/baseline/production"
if test -n "$petsc_deps"; then
    export PYTHONPATH="$PYTHONPATH:$petsc_deps/python"
    export LD_LIBRARY_PATH="$petsc_deps/blas:${LD_LIBRARY_PATH:-}"
fi
export TORCH_HOME="$torch_home" MPLBACKEND=Agg MPLCONFIGDIR="$root/cache/mpl" PYTHONUNBUFFERED=1
mkdir -p "$root/logs" "$root/cache/mpl"
cd "$root/baseline/production" || exit 2
nvidia-smi -i "$gpu" --query-gpu=index,uuid,name --format=csv > "$root/logs/gpu.csv" || exit 3
nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits > "$root/logs/gpu_before.txt" || exit 3
if test -s "$root/logs/gpu_before.txt"; then
    echo "STOP: GPU$gpu occupied"
    exit 3
fi
if ! test -f "$root/logs/run.started"; then date +%s > "$root/logs/run.started"; fi
export RECOVER_STARTED_EPOCH
RECOVER_STARTED_EPOCH=$(cat "$root/logs/run.started")
"$python_bin" "$root/code/run_recover_${method}_walltime.py" \
    --baseline-run "$root/baseline" --target-archive "$root/baseline/recover_target.npz" \
    --output-dir "$root/output" --experiment-commit "$commit" 2>&1 | tee "$root/logs/run.log"
run_exit_code=${PIPESTATUS[0]}
printf '%s\n' "$run_exit_code" > "$root/logs/run.exit"
if test -f "$root/output/evaluations.csv"; then
    "$python_bin" "$root/code/plot_recover_walltime.py" --run "$root/output" \
        --target "$root/baseline/recover_target.npz" --output "$root/output/figures" \
        2>&1 | tee "$root/logs/plot.log"
    plot_exit_code=${PIPESTATUS[0]}
    printf '%s\n' "$plot_exit_code" > "$root/logs/plot.exit"
    if test "$run_exit_code" -eq 0 && test "$plot_exit_code" -ne 0; then exit "$plot_exit_code"; fi
fi
exit "$run_exit_code"
