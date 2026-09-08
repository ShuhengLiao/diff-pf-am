#!/usr/bin/env bash
set -o pipefail
run_root=$1
python_bin=$2
input_dir=$3
target_png=$4
physical_gpu=$5
source_commit=$6
torch_home=$7
set -u
mkdir -p "$run_root/logs" "$run_root/cache/mpl"
code_root=$(realpath "$run_root/code")
export CUDA_VISIBLE_DEVICES="$physical_gpu"
export JAX_ENABLE_X64=0 JAX_PLATFORMS=cuda,cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export TF_GPU_ALLOCATOR=cuda_malloc_async
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export TORCH_HOME="$torch_home" MPLBACKEND=Agg MPLCONFIGDIR="$run_root/cache/mpl"
export PYTHONPATH="$code_root" PYTHONUNBUFFERED=1
cd "$code_root" || exit 2
{
    printf 'source_commit=%s production_base=0eae814db3faeea490a4376ce3c4ad75a6bd2715 physical_gpu=%s\n' "$source_commit" "$physical_gpu"
    nvidia-smi --query-gpu=index,uuid,name,memory.used --format=csv
    "$python_bin" -u -m src.pf.tasks.stochastic_gradient.run_mirror_morphology_design_2um \
        --input-dir "$input_dir" --sketch-target "$target_png" --num-coefficients 100 \
        --output-dir "$run_root/output" --physical-gpu "$physical_gpu" --source-commit "$source_commit"
} 2>&1 | tee "$run_root/logs/run.log"
run_exit_code=${PIPESTATUS[0]}
printf '%s\n' "$run_exit_code" > "$run_root/logs/run.exit"
if [[ "$run_exit_code" -ne 0 ]]; then exit "$run_exit_code"; fi
export JAX_PLATFORMS=cpu
"$python_bin" -u -m src.pf.tasks.stochastic_gradient.plot_sketch_design_2um \
    --run-dir "$run_root/output" 2>&1 | tee "$run_root/logs/postprocess.log"
run_exit_code=${PIPESTATUS[0]}
printf '%s\n' "$run_exit_code" > "$run_root/logs/postprocess.exit"
exit "$run_exit_code"
