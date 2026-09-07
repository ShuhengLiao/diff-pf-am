#!/usr/bin/env bash
set -o pipefail
run_root=$1
python_bin=$2
input_dir=$3
target_archive=$4
reference_u0=$5
source_commit=$6
torch_home=$7
physical_gpu=${8:-1}
set -u
mkdir -p "$run_root/logs" "$run_root/cache/mpl"
code_root=$(realpath "$run_root/../code")
export CUDA_VISIBLE_DEVICES="$physical_gpu"
export JAX_ENABLE_X64=0 JAX_PLATFORMS=cuda,cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export TF_GPU_ALLOCATOR=cuda_malloc_async
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export TORCH_HOME="$torch_home"
export MPLBACKEND=Agg MPLCONFIGDIR="$run_root/cache/mpl"
export PYTHONPATH="$code_root" PYTHONUNBUFFERED=1
cd "$code_root" || exit 2
"$python_bin" -u -m src.pf.tasks.stochastic_gradient.run_sandwich_100d_10step_2um \
    --input-dir "$input_dir" --target-archive "$target_archive" --reference-u0 "$reference_u0" \
    --output-dir "$run_root/output" --source-commit "$source_commit" --physical-gpu "$physical_gpu" \
    2>&1 | tee "$run_root/logs/run.log"
run_exit_code=${PIPESTATUS[0]}
printf '%s\n' "$run_exit_code" > "$run_root/logs/run.exit"
if [[ "$run_exit_code" -ne 0 ]]; then exit "$run_exit_code"; fi
export JAX_PLATFORMS=cpu
"$python_bin" -u -m src.pf.tasks.stochastic_gradient.analyze_sandwich_100d_2um \
    --run-dir "$run_root/output" --target-archive "$target_archive" \
    2>&1 | tee "$run_root/logs/postprocess.log"
run_exit_code=${PIPESTATUS[0]}
printf '%s\n' "$run_exit_code" > "$run_root/logs/postprocess.exit"
exit "$run_exit_code"
