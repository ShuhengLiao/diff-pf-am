#!/usr/bin/env bash
set -o pipefail
physical_gpu=$1
ab_root=$2
prior_root=$3
experiment_root=$4
code_root=$5
python_bin=$6
source_commit=$7
set -u
case "$physical_gpu" in
    0) run_name=01_cuhk100_dists_continue_lr001; resume_args=(--resume-run "${prior_root}/01_cuhk100_dists_190w") ;;
    1) run_name=02_cuhk100_dists_fresh_lr01; resume_args=() ;;
    *) exit 2 ;;
esac
output_root=${experiment_root}/${run_name}
if [[ -e "$output_root" ]]; then
    echo "Refusing existing output $output_root" >&2
    exit 2
fi
mkdir -p "${output_root}/logs" "${experiment_root}/cache/mpl-${physical_gpu}"
export CUDA_VISIBLE_DEVICES=$physical_gpu
export JAX_ENABLE_X64=0
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export TF_GPU_ALLOCATOR=cuda_malloc_async
export MPLBACKEND=Agg
export MPLCONFIGDIR=${experiment_root}/cache/mpl-${physical_gpu}
export PYTHONPATH=$code_root
cd "$code_root" || exit 2
"$python_bin" -u -m src.pf.tasks.stochastic_gradient.run_bspline_dists_50step_2um \
    --ab-root "$ab_root" \
    --diagnostic-root "${ab_root}/diagnostics/20260905_145138_u0_direction_probe" \
    --preflight-scores "${prior_root}/shared/preflight_scores.json" \
    --output-dir "$output_root" --source-commit "$source_commit" "${resume_args[@]}" \
    2>&1 | tee "${output_root}/logs/run.log"
run_exit_code=${PIPESTATUS[0]}
printf '%s\n' "$run_exit_code" > "${output_root}/logs/exit_code.txt"
exit "$run_exit_code"
