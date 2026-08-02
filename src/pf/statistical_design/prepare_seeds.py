"""Prepare and hash reduced Neper tessellations for seeds 3--12."""

import argparse
from pathlib import Path

from src.pf.shsh_design import config
from src.pf.statistical_design.optimization import write_json
from src.pf.statistical_design.problem import configure_arguments, tesr_sha256


def prepare(*, seeds=range(3, 13), manifest_path=None):
    from src.neper_mesh import generate_tesr

    configure_arguments()
    records = {}
    for seed in seeds:
        case = f"shsh_design_seed{int(seed)}"
        path = Path("data/neper") / case / "raster.tesr"
        if not path.exists():
            generate_tesr(
                case,
                config.NUM_GRAINS,
                config.DOMAIN_LENGTH,
                config.DOMAIN_WIDTH,
                config.DOMAIN_HEIGHT,
                config.NX,
                config.NY,
                config.NZ,
                seed=int(seed),
            )
        records[str(seed)] = {
            "neper_seed": int(seed),
            "shape": [config.NZ, config.NY, config.NX],
            "tesr": str(path),
            "sha256": tesr_sha256(seed),
        }
    if manifest_path is not None:
        write_json(manifest_path, records)
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/local_results/statistical_design_seed_manifest.json"),
    )
    arguments = parser.parse_args()
    prepare(manifest_path=arguments.manifest)
    print(f"Seed manifest: {arguments.manifest}")


if __name__ == "__main__":
    main()
