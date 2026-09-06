#!/usr/bin/env bash
# Common CPU -> two component pullbacks -> independent B/C -> one postprocessor.
set -euo pipefail
while (($#)); do
    case "$1" in
        --python) python_bin=$2 ;;
        --ab-root) ab_root=$2 ;;
        --a-run) a_run=$2 ;;
        --fit-archive) fit_archive=$2 ;;
        --target-boundary) target_boundary=$2 ;;
        --output-root) output_root=$2 ;;
        --source-commit) source_commit=$2 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
    shift 2
done
: "${python_bin:?}" "${ab_root:?}" "${a_run:?}" "${fit_archive:?}" "${target_boundary:?}" "${output_root:?}" "${source_commit:?}"
code="$output_root/code"
test -x "$python_bin"
test -r "$code/data/neper/ex2_full/raster.tesr"
test -r "$a_run/numpy/update_00.npz"
test -r "$a_run/numpy/morphology_forward_states.npz"
test -r "$fit_archive"
test -r "$target_boundary"
command -v tmux >/dev/null
command -v nvidia-smi >/dev/null
for name in 00_common 01_compute_A_historical 02_compute_B_structure2 03_compute_C_structure3 reports numpy; do
    if test -e "$output_root/$name"; then
        echo "STOP: output already exists: $output_root/$name" >&2
        exit 1
    fi
done
cpu="$output_root/00_common/cpu"
common_gpu="$output_root/00_common/gpu"
branch_b="$output_root/02_compute_B_structure2"
branch_c="$output_root/03_compute_C_structure3"
gpu0=GPU-REDACTED-0
gpu1=GPU-REDACTED-1
prefix="dists_abc_$(basename "$output_root" | cut -c1-15)"
common_args=(--ab-root "$ab_root" --a-run "$a_run" --fit-archive "$fit_archive" --target-boundary "$target_boundary" --source-commit "$source_commit")

check_free() {
    "$python_bin" - "$@" <<'PY'
import subprocess
import sys
expected = {'GPU-REDACTED-0': '0', 'GPU-REDACTED-1': '1'}
processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], text=True)
for uuid in sys.argv[1:]:
    index = subprocess.check_output(['nvidia-smi', f'--id={uuid}', '--query-gpu=index', '--format=csv,noheader'], text=True).strip()
    if index != expected[uuid]:
        raise RuntimeError('STOP: GPU index/UUID association changed')
    if any(line.split(',')[0].strip() == uuid for line in processes.splitlines()):
        raise RuntimeError(f'STOP: physical GPU {index} is occupied')
PY
}

write_job() {
    local out=$1 visible=$2 platform=$3 threads=$4 module=$5
    shift 5
    mkdir -p "$out/logs" "$out/cache/matplotlib" "$out/cache/jax"
    {
        printf '#!/usr/bin/env bash\nset -o pipefail\n'
        printf 'cd %q\n' "$code"
        printf 'export CUDA_VISIBLE_DEVICES=%q JAX_PLATFORMS=%q JAX_ENABLE_X64=0\n' "$visible" "$platform"
        printf 'export PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 TF_GPU_ALLOCATOR=cuda_malloc_async\n'
        printf 'export OMP_NUM_THREADS=%q MKL_NUM_THREADS=%q OPENBLAS_NUM_THREADS=%q NUMEXPR_NUM_THREADS=%q\n' "$threads" "$threads" "$threads" "$threads"
        printf 'export MPLCONFIGDIR=%q JAX_COMPILATION_CACHE_DIR=%q\n' "$out/cache/matplotlib" "$out/cache/jax"
        printf '%q -u -m %q ' "$python_bin" "$module"
        printf '%q ' "${common_args[@]}" "$@"
        printf '2>&1 | tee %q\n' "$out/logs/run.log"
        printf 'run_exit_code=${PIPESTATUS[0]}\n'
        printf 'printf "%%s\\n" "$run_exit_code" > %q\n' "$out/logs/compute_exit_code.txt"
        printf 'exit "$run_exit_code"\n'
    } > "$out/logs/run.sh"
    bash -n "$out/logs/run.sh"
}

write_job "$cpu" "" cpu 4 src.pf.tasks.stochastic_gradient.diagnose_dists_abc_u0_2um --phase cpu --output-dir "$cpu"
bash "$cpu/logs/run.sh"
check_free "$gpu0"
write_job "$common_gpu" "$gpu0" cuda,cpu 4 src.pf.tasks.stochastic_gradient.diagnose_dists_abc_u0_2um --phase gpu --cpu-dir "$cpu" --output-dir "$common_gpu"
bash "$common_gpu/logs/run.sh"
# The common process has exited here. No graph is retained in the launcher.
check_free "$gpu0" "$gpu1"
write_job "$branch_b" "$gpu0" cuda,cpu 2 src.pf.tasks.stochastic_gradient.run_dists_structure_10step_2um --multiplier 2 --common-dir "$common_gpu" --peer-dir "$branch_c" --output-dir "$branch_b"
write_job "$branch_c" "$gpu1" cuda,cpu 2 src.pf.tasks.stochastic_gradient.run_dists_structure_10step_2um --multiplier 3 --common-dir "$common_gpu" --peer-dir "$branch_b" --output-dir "$branch_c"
tmux new-session -d -s "${prefix}_B" "bash $(printf '%q' "$branch_b/logs/run.sh")"
if ! tmux new-session -d -s "${prefix}_C" "bash $(printf '%q' "$branch_c/logs/run.sh")"; then
    # Release B if C could not even start; do not retry or alter the peer's data.
    printf '1\n' > "$branch_c/logs/compute_exit_code.txt"
fi
printf 'B session: %s\nC session: %s\n' "${prefix}_B" "${prefix}_C"
while ! test -f "$branch_b/logs/compute_exit_code.txt" || ! test -f "$branch_c/logs/compute_exit_code.txt"; do
    sleep 5
done
# A single process owns all merged reports and NPZ files.
post="$output_root/postprocess"
write_job "$post" "" cpu 4 src.pf.tasks.stochastic_gradient.analyze_dists_abc_10step_2um --output-root "$output_root"
bash "$post/logs/run.sh"
read -r code_b < "$branch_b/logs/compute_exit_code.txt"
read -r code_c < "$branch_c/logs/compute_exit_code.txt"
if test "$code_b" -ne 0 || test "$code_c" -ne 0; then
    echo "One or both formal branches stopped; available results were postprocessed."
    exit 1
fi
echo 'A/B/C comparison complete; no extra PF evaluations.'
