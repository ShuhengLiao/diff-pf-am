#!/usr/bin/env bash
set -o pipefail
run_root=$1
python_bin=$2
input_dir=$3
physical_gpu=$4
beta1=$5
peer_root=$6
source_commit=$7
torch_home=$8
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
"$python_bin" -u -m src.pf.tasks.stochastic_gradient.run_300w300w_wd_50step_2um \
    --input-dir "$input_dir" --output-dir "$run_root/output" --peer-output-dir "$peer_root/output" \
    --physical-gpu "$physical_gpu" --beta1 "$beta1" --source-commit "$source_commit" \
    2>&1 | tee "$run_root/logs/run.log"
run_exit_code=${PIPESTATUS[0]}
printf '%s\n' "$run_exit_code" > "$run_root/logs/run.exit"
if [[ "$run_exit_code" -ne 0 ]]; then exit "$run_exit_code"; fi
export JAX_PLATFORMS=cpu
"$python_bin" -u -m src.pf.tasks.stochastic_gradient.analyze_300w300w_wd_50step_2um \
    --input-dir "$input_dir" --run-dirs "$run_root/output" \
    2>&1 | tee "$run_root/logs/postprocess.log"
run_exit_code=${PIPESTATUS[0]}
printf '%s\n' "$run_exit_code" > "$run_root/logs/postprocess.exit"
exit "$run_exit_code"
