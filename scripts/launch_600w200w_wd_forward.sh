#!/usr/bin/env bash
set -o pipefail
run_root=$1
python_bin=$2
old_wd_root=$3
source_commit=$4
set -u
mkdir -p "$run_root/logs" "$run_root/cache/mpl"
export CUDA_VISIBLE_DEVICES=0
export JAX_ENABLE_X64=0
export JAX_PLATFORMS=cuda,cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export TF_GPU_ALLOCATOR=cuda_malloc_async
export TORCH_HOME="$old_wd_root/cache/torch"
export MPLBACKEND=Agg
export MPLCONFIGDIR="$run_root/cache/mpl"
export PYTHONPATH="$run_root/code"
export PYTHONUNBUFFERED=1
cd "$run_root/code" || exit 2
for stage in forward collect; do
    if [[ "$stage" == collect ]]; then export JAX_PLATFORMS=cpu; fi
    "$python_bin" -u -m src.pf.tasks.stochastic_gradient.diagnose_600w200w_wd_forward_2um \
        --stage "$stage" --old-wd-root "$old_wd_root" --output-dir "$run_root/output" \
        --source-commit "$source_commit" 2>&1 | tee "$run_root/logs/$stage.log"
    run_exit_code=${PIPESTATUS[0]}
    printf '%s\n' "$run_exit_code" > "$run_root/logs/$stage.exit"
    if [[ "$run_exit_code" -ne 0 ]]; then exit "$run_exit_code"; fi
done
