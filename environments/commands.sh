#!/usr/bin/env bash
# Copy the command for the experiment to run. Execute after installing diffpf.
# These are four independent entrypoints. No case selector is used.
set -euo pipefail
release_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
result_dir="${DIFFPF_RESULTS_DIR:-$(dirname "$release_dir")/diff-pf-am-results}"
weights="$release_dir/data/weights/vgg16-397923af.pth"
python -m diffpf.common.prepare_weights --output-dir "$release_dir/data/weights"
bash "$release_dir/environments/gpu.sh" python -m diffpf.tasks.thermal_calibration.run --input-dir "$release_dir/data/ambench/thermal" --output-dir "$result_dir/thermal"
bash "$release_dir/environments/gpu.sh" python -m diffpf.tasks.phasefield_calibration.run --input-dir "$release_dir/data/ambench/phasefield" --weights "$weights" --output-dir "$result_dir/phasefield"
bash "$release_dir/environments/gpu.sh" python -m diffpf.tasks.power_design.run_recover --input-dir "$release_dir/data/design" --weights "$weights" --output-dir "$result_dir/recover"
bash "$release_dir/environments/gpu.sh" python -m diffpf.tasks.power_design.run_sandwich --input-dir "$release_dir/data/design" --weights "$weights" --output-dir "$result_dir/sandwich"
