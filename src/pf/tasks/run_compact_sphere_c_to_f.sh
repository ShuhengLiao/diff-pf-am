#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "usage: $0 OUTPUT_ROOT" >&2
    exit 2
fi

output_root=$1
if [[ -e "$output_root" ]]; then
    echo "refusing to overwrite existing output root: $output_root" >&2
    exit 2
fi

mkdir -p "$output_root/logs" "$output_root/metadata"
export JAX_ENABLE_X64=true
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export TF_GPU_ALLOCATOR=cuda_malloc_async

python_bin=.venv/bin/python
width_um=4.0
radius_um=5.0

printf '%q ' "$0" "$@" > "$output_root/metadata/command.txt"
printf '\n' >> "$output_root/metadata/command.txt"
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git rev-parse HEAD > "$output_root/metadata/git_commit.txt"
    git status --short > "$output_root/metadata/git_status.txt"
else
    printf '%s\n' "remote staging tree has no .git directory" \
        > "$output_root/metadata/git_commit.txt"
    printf '%s\n' "see source_sha256.txt and synced local_git_* metadata" \
        > "$output_root/metadata/git_status.txt"
fi
if [[ -n "${SOURCE_GIT_COMMIT:-}" ]]; then
    printf '%s\n' "$SOURCE_GIT_COMMIT" \
        > "$output_root/metadata/local_git_commit.txt"
fi
if [[ -n "${SOURCE_GIT_STATUS_BASE64:-}" ]]; then
    printf '%s' "$SOURCE_GIT_STATUS_BASE64" | base64 --decode \
        > "$output_root/metadata/local_git_status.txt"
fi
date --iso-8601=seconds > "$output_root/metadata/started_at.txt"

sha256sum \
    src/pf/gaussian_nucleation/compact_sphere/*.py \
    src/pf/tasks/run_compact_sphere_stage_{c,d,e,f}.py \
    > "$output_root/metadata/source_sha256.txt"

"$python_bin" - <<'PY' > "$output_root/metadata/environment.json"
import json
import jax
print(json.dumps({
    "jax_version": jax.__version__,
    "devices": [str(device) for device in jax.devices()],
    "jax_enable_x64": bool(jax.config.jax_enable_x64),
}, indent=2))
PY

"$python_bin" -m src.pf.tasks.run_compact_sphere_stage_c \
    --out-dir "$output_root/03_stage_c" \
    --interface-width-um "$width_um" \
    --radius-um "$radius_um" \
    2>&1 | tee "$output_root/logs/stage_c.log"

read -r kinetic_scale ac_substeps < <(
    "$python_bin" - "$output_root/03_stage_c/reports/report.json" <<'PY'
import json
import sys
with open(sys.argv[1], encoding="utf-8") as stream:
    report = json.load(stream)
print(report["selected_kinetic_scale"], report["selected_ac_substeps"])
PY
)

"$python_bin" -m src.pf.tasks.run_compact_sphere_stage_d \
    --out-dir "$output_root/04_stage_d" \
    --interface-width-um "$width_um" \
    --radius-um "$radius_um" \
    --ac-substeps "$ac_substeps" \
    2>&1 | tee "$output_root/logs/stage_d.log"

"$python_bin" -m src.pf.tasks.run_compact_sphere_stage_e \
    --out-dir "$output_root/05_stage_e" \
    --interface-width-um "$width_um" \
    --radius-um "$radius_um" \
    --kinetic-scale "$kinetic_scale" \
    --ac-substeps "$ac_substeps" \
    2>&1 | tee "$output_root/logs/stage_e.log"

density=$(
    "$python_bin" - "$output_root/05_stage_e/reports/report.json" <<'PY'
import json
import sys
with open(sys.argv[1], encoding="utf-8") as stream:
    report = json.load(stream)
print(report["selected"]["proposal_density_m3"])
PY
)

"$python_bin" -m src.pf.tasks.run_compact_sphere_stage_f \
    --out-dir "$output_root/06_stage_f" \
    --interface-width-um "$width_um" \
    --radius-um "$radius_um" \
    --kinetic-scale "$kinetic_scale" \
    --ac-substeps "$ac_substeps" \
    --density-m3 "$density" \
    2>&1 | tee "$output_root/logs/stage_f.log"

date --iso-8601=seconds > "$output_root/metadata/completed_at.txt"
touch "$output_root/COMPLETED"
