#!/usr/bin/env bash
set -o pipefail
run_root=$1
python_bin=$2
input_dir=$3
target_dir=$4
physical_gpu=$5
source_commit=$6
torch_home=$7
reference_config=$8
set -u
mkdir -p "$run_root/logs" "$run_root/cache/mpl"
code_root=$(realpath "$run_root/../code")
export CUDA_VISIBLE_DEVICES="$physical_gpu"
export JAX_ENABLE_X64=0
export JAX_PLATFORMS=cuda,cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export TF_GPU_ALLOCATOR=cuda_malloc_async
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export TORCH_HOME="$torch_home"
export MPLBACKEND=Agg
export MPLCONFIGDIR="$run_root/cache/mpl"
export PYTHONPATH="$code_root"
export PYTHONUNBUFFERED=1
cd "$code_root" || exit 2
{
printf 'commit=%s gpu=%s JAX_ENABLE_X64=%s XLA_PYTHON_CLIENT_PREALLOCATE=%s XLA_PYTHON_CLIENT_MEM_FRACTION=%s TF_GPU_ALLOCATOR=%s\n' \
    "$source_commit" "$physical_gpu" "$JAX_ENABLE_X64" "$XLA_PYTHON_CLIENT_PREALLOCATE" \
    "$XLA_PYTHON_CLIENT_MEM_FRACTION" "$TF_GPU_ALLOCATOR"
"$python_bin" -u -m src.pf.tasks.stochastic_gradient.run_mirror_100d_50step_2um \
    --input-dir "$input_dir" --target-dir "$target_dir" --output-dir "$run_root/output" \
    --physical-gpu "$physical_gpu" --source-commit "$source_commit" --reference-config "$reference_config"
} 2>&1 | tee "$run_root/logs/run.log"
run_exit_code=${PIPESTATUS[0]}
printf '%s\n' "$run_exit_code" > "$run_root/logs/run.exit"
if [[ "$run_exit_code" -ne 0 ]]; then exit "$run_exit_code"; fi
export JAX_PLATFORMS=cpu
"$python_bin" -u -m src.pf.tasks.stochastic_gradient.analyze_mirror_morphology_design_2um \
    --run-dir "$run_root/output" --target-dir "$target_dir" \
    2>&1 | tee "$run_root/logs/postprocess.log"
run_exit_code=${PIPESTATUS[0]}
printf '%s\n' "$run_exit_code" > "$run_root/logs/postprocess.exit"
exit "$run_exit_code"
