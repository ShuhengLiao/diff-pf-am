#!/usr/bin/env bash
set -o pipefail
root=$1
baseline=$2
python_bin=$3
commit=$4
task=$5
petsc_python=$6
runtime=$7
torch_home=$8
gpu=${9:-0}
max_updates=${10:-50}
q0_checkpoint=${11:-}
target_archive=${12:-}
restart_state=${13:-}
restart_normalization=${14:-}
set -u
export CUDA_VISIBLE_DEVICES="$gpu" JAX_ENABLE_X64=0 JAX_PLATFORMS=cuda,cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 TF_GPU_ALLOCATOR=cuda_malloc_async
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export PYTHONPATH="$petsc_python:$root/code:$baseline/production"
if test -d "$root/deps/blas"; then
    export LD_LIBRARY_PATH="$root/deps/blas:${LD_LIBRARY_PATH:-}"
fi
if test -n "$runtime"; then
    export PYTHONPATH="$runtime:$PYTHONPATH"
    export LD_LIBRARY_PATH="$runtime/nvidia/nccl/lib:$runtime/nvidia/cudnn/lib:$runtime/nvidia/nvshmem/lib:${LD_LIBRARY_PATH:-}"
fi
export TORCH_HOME="$torch_home" MPLBACKEND=Agg MPLCONFIGDIR="$root/cache/mpl" PYTHONUNBUFFERED=1
mkdir -p "$root/logs" "$root/cache/mpl"
trap 'run_exit_code=$?; printf "%s\n" "$run_exit_code" > "$root/logs/run.exit"' EXIT
cd "$baseline/production" || exit 2
nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits > "$root/logs/gpu_before.txt" || exit 3
if test -s "$root/logs/gpu_before.txt"; then
    echo "STOP: GPU$gpu occupied"
    exit 3
fi
extra_args=()
if test -n "$q0_checkpoint"; then extra_args+=(--q0-checkpoint "$q0_checkpoint"); fi
if test -n "$target_archive"; then extra_args+=(--target-archive "$target_archive"); fi
if test -n "$restart_state"; then extra_args+=(--restart-state "$restart_state"); fi
if test -n "$restart_normalization"; then extra_args+=(--restart-normalization "$restart_normalization"); fi
"$python_bin" "$root/code/run_full_domain_tao.py" --task "$task" --baseline-run "$baseline" --output-dir "$root/output" --experiment-commit "$commit" --max-updates "$max_updates" "${extra_args[@]}" 2>&1 | tee "$root/logs/run.log"
run_exit_code=${PIPESTATUS[0]}
printf '%s\n' "$run_exit_code" > "$root/logs/run.exit"
exit "$run_exit_code"
