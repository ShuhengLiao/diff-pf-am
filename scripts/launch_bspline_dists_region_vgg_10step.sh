#!/usr/bin/env bash
# Frozen single-variant launch. Paths and the actual source commit are arguments.
set -o pipefail

physical_gpu=$1
variant=$2
ab_root=$3
experiment_root=$4
code_root=$5
python_bin=$6
source_commit=$7
set -u
case "${physical_gpu}:${variant}" in
    0:dists) run_name=01_cuhk100_dists_190w ;;
    1:region_vgg) run_name=02_cuhk100_region_vgg_190w ;;
    *) echo "GPU/variant binding mismatch" >&2; exit 2 ;;
esac
output_root=${experiment_root}/${run_name}
# Refuse a reused output before tee can truncate any prior log.
if [[ -e "${output_root}" ]]; then
    echo "Refusing existing output ${output_root}" >&2
    exit 2
fi
mpl_config=${experiment_root}/cache/mpl-${variant}
mkdir -p "${output_root}/logs" "${mpl_config}"
export CUDA_VISIBLE_DEVICES=${physical_gpu}
export JAX_ENABLE_X64=0
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export TF_GPU_ALLOCATOR=cuda_malloc_async
export MPLBACKEND=Agg
export MPLCONFIGDIR=${mpl_config}
export PYTHONPATH=${code_root}
cd "${code_root}" || exit 2

"${python_bin}" -u -m src.pf.tasks.stochastic_gradient.run_bspline_dists_region_vgg_10step_2um \
    --ab-root "${ab_root}" \
    --diagnostic-root "${ab_root}/diagnostics/20260905_145138_u0_direction_probe" \
    --preflight-scores "${experiment_root}/shared/preflight_scores.json" \
    --output-dir "${output_root}" \
    --variant "${variant}" \
    --source-commit "${source_commit}" \
    2>&1 | tee "${output_root}/logs/run.log"
run_exit_code=${PIPESTATUS[0]}
printf '%s\n' "${run_exit_code}" > "${output_root}/logs/exit_code.txt"
exit "${run_exit_code}"
