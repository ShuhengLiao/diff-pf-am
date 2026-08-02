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

mkdir -p "$output_root"
for radius_um in 8 10 14 18; do
    .venv/bin/python \
        -m src.pf.tasks.run_compact_sphere_stage_d_gauss_temperature_probe \
        --out-dir "$output_root/radius_${radius_um}_um" \
        --gauss-order 32 \
        --kinetic-scale 4.0 \
        --radius-um "$radius_um" \
        --interface-width-um 4.0 \
        --ac-substeps 4 \
        --site-linear-index 414910 \
        --site-orientation 0
done
touch "$output_root/COMPLETED"
