#!/usr/bin/env bash
# Launch exactly the two approved jobs. Inputs/host paths are explicit arguments.
set -euo pipefail
while (($#)); do
    case "$1" in
        --python) python_bin=$2 ;;
        --comparison-root) comparison_root=$2 ;;
        --target-boundary) target_boundary=$2 ;;
        --target-archive) target_archive=$2 ;;
        --initial-tesr) initial_tesr=$2 ;;
        --physical-gpu-uuid) gpu_uuid=$2 ;;
        --source-commit) source_commit=$2 ;;
        --output-root) output_root=$2 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
    shift 2
done
: "${python_bin:?}" "${comparison_root:?}" "${target_boundary:?}" "${target_archive:?}"
: "${initial_tesr:?}" "${gpu_uuid:?}" "${source_commit:?}" "${output_root:?}"
code="$output_root/code"
command -v tmux >/dev/null
command -v taskset >/dev/null
command -v nvidia-smi >/dev/null
test -x "$python_bin"
test -r "$code/data/neper/ex2_full/raster.tesr"
test -r "$target_boundary"
test -r "$target_archive"
test -r "$initial_tesr"
for name in 01_compute_dists_state_decomposition 02_compute_fixedsum_forward; do
    if test -e "$output_root/$name"; then
        echo "STOP: output already exists: $output_root/$name" >&2
        exit 1
    fi
done
# Existing immutable model sources are checked before private caches are made.
"$python_bin" - "$comparison_root" <<'PY'
import importlib.metadata
from pathlib import Path
import sys
import torch
from torchvision.models import VGG16_Weights
r = Path(sys.argv[1])
for relative in ('02_compute_dists_fresh_lr01/numpy/u00.npz',
                 '02_compute_dists_fresh_lr01/numpy/u45.npz',
                 'fit_reference/fit_xz.npz'):
    if not (r / relative).is_file():
        raise FileNotFoundError(r / relative)
dist = importlib.metadata.distribution('dists-pytorch')
weights = [Path(sys.prefix) / 'weights.pt']
weights += [Path(dist.locate_file(f)) for f in dist.files if Path(str(f)).name == 'weights.pt']
if not any(p.is_file() for p in weights):
    raise FileNotFoundError('DISTS weights')
backbone = Path(torch.hub.get_dir()) / 'checkpoints' / VGG16_Weights.IMAGENET1K_V1.url.rsplit('/', 1)[-1]
if not backbone.is_file():
    raise FileNotFoundError(backbone)
PY
# This check is immediately before creating the two sessions; do not switch GPU.
"$python_bin" - "$gpu_uuid" <<'PY'
import subprocess
import sys
uuid = sys.argv[1]
index = subprocess.check_output(['nvidia-smi', f'--id={uuid}', '--query-gpu=index', '--format=csv,noheader'], text=True).strip()
if index != '0':
    raise RuntimeError('STOP: the specified UUID is not physical GPU 0')
processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], text=True)
if any(line.split(',')[0].strip() == uuid for line in processes.splitlines()):
    raise RuntimeError('STOP: physical GPU 0 is occupied')
PY
mapfile -t cpu_sets < <("$python_bin" - <<'PY'
import os
cpus = sorted(os.sched_getaffinity(0))
if len(cpus) < 16:
    raise RuntimeError('fewer than 16 CPUs available for the approved budgets')
print(','.join(map(str, cpus[:4])))
print(','.join(map(str, cpus[4:20])))
PY
)
test "${#cpu_sets[@]}" -eq 2
prefix="dists_struct_$(basename "$output_root" | cut -c1-15)"
write_job() {
    local out=$1 module=$2 mode=$3 cpus=$4 visible=$5 platform=$6 session=$7
    mkdir -p "$out/logs" "$out/cache/matplotlib" "$out/cache/jax"
    local command=("$python_bin" -u -m "$module" --comparison-root "$comparison_root" --target-boundary "$target_boundary"
                   --target-archive "$target_archive" --output-dir "$out" --source-commit "$source_commit")
    if test "$mode" = sweep; then
        command+=(--initial-tesr "$initial_tesr" --physical-gpu-uuid "$gpu_uuid")
    fi
    {
        printf '#!/usr/bin/env bash\nset -o pipefail\n'
        printf 'cd %q\n' "$code"
        printf 'export CUDA_VISIBLE_DEVICES=%q JAX_PLATFORMS=%q JAX_ENABLE_X64=0\n' "$visible" "$platform"
        printf 'export PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 TF_GPU_ALLOCATOR=cuda_malloc_async\n'
        printf 'export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 NUMEXPR_NUM_THREADS=16\n'
        printf 'export MPLCONFIGDIR=%q JAX_COMPILATION_CACHE_DIR=%q\n' "$out/cache/matplotlib" "$out/cache/jax"
        printf 'taskset -c %q ' "$cpus"
        printf '%q ' "${command[@]}"
        printf '2>&1 | tee %q\n' "$out/logs/run.log"
        printf 'run_exit_code=${PIPESTATUS[0]}\n'
        printf 'printf "%%s\\n" "$run_exit_code" > %q\n' "$out/logs/compute_exit_code.txt"
        printf 'if test "$run_exit_code" -eq 0; then\n'
        printf '  taskset -c %q %q -u -m src.pf.tasks.stochastic_gradient.plot_dists_structure_texture --output-dir %q --experiment %q 2>&1 | tee %q\n' "$cpus" "$python_bin" "$out" "$mode" "$out/logs/plot.log"
        printf '  run_exit_code=${PIPESTATUS[0]}\nfi\n'
        printf 'printf "%%s\\n" "$run_exit_code" > %q\n' "$out/logs/exit_code.txt"
        printf 'exit "$run_exit_code"\n'
    } > "$out/logs/run.sh"
    bash -n "$out/logs/run.sh"
    tmux new-session -d -s "$session" "bash $(printf '%q' "$out/logs/run.sh")"
    printf '%s\n' "$session"
}
write_job "$output_root/01_compute_dists_state_decomposition" src.pf.tasks.stochastic_gradient.analyze_dists_structure_texture_states states "${cpu_sets[0]}" "" cpu "${prefix}_cpu"
write_job "$output_root/02_compute_fixedsum_forward" src.pf.tasks.stochastic_gradient.run_dists_fixed_sum_forward_2um sweep "${cpu_sets[1]}" "$gpu_uuid" cuda "${prefix}_gpu0"
