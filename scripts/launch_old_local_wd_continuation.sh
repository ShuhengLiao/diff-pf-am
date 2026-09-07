#!/usr/bin/env bash
set -o pipefail
experiment_root=$1
python_bin=$2
source_commit=$3
set -u
mkdir -p "${experiment_root}/logs" "${experiment_root}/cache/mpl"
export CUDA_VISIBLE_DEVICES=0
export JAX_ENABLE_X64=0
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export TF_GPU_ALLOCATOR=cuda_malloc_async
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export MPLBACKEND=Agg
export MPLCONFIGDIR=${experiment_root}/cache/mpl
export PYTHONPATH=${experiment_root}/code
export PYTHONUNBUFFERED=1
cd "${experiment_root}/code" || exit 2
"$python_bin" -u -m src.pf.tasks.stochastic_gradient.resume_old_local_wd_density_2um \
    --input-dir "${experiment_root}/inputs" --output-dir "${experiment_root}/output" \
    --history-dir "${experiment_root}/history" --initial-full-archive "${experiment_root}/initial_full.npz" \
    --source-commit "$source_commit" 2>&1 | tee "${experiment_root}/logs/run.log"
run_exit_code=${PIPESTATUS[0]}
printf '%s\n' "$run_exit_code" > "${experiment_root}/logs/run.exit"
if [[ "$run_exit_code" -ne 0 ]]; then exit "$run_exit_code"; fi
export JAX_PLATFORMS=cpu
"$python_bin" -u -m src.pf.tasks.stochastic_gradient.analyze_old_local_wd_continuation_2um \
    --output-dir "${experiment_root}/output" 2>&1 | tee "${experiment_root}/logs/postprocess.log"
run_exit_code=${PIPESTATUS[0]}
printf '%s\n' "$run_exit_code" > "${experiment_root}/logs/postprocess.exit"
exit "$run_exit_code"
