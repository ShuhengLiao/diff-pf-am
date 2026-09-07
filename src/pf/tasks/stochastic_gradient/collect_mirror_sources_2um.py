"""Compare retained real PF morphology sources without running PF."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.pf.tasks.stochastic_gradient import mirror_morphology_2um as mirror


def collect(specs, output_dir):
    import matplotlib.pyplot as plt
    from src.pf.tasks.stochastic_gradient.analyze_300w300w_wd_50step_2um import style, save_figure
    from src.pf.tasks.stochastic_gradient.run_local_wd_density_10step_2um import base

    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "figures").mkdir()
    (output_dir / "reports").mkdir()
    style()
    rows, skipped = [], []
    for page, start in enumerate(range(0, len(specs), 12), 1):
        batch = specs[start:start + 12]
        fig, axes = plt.subplots((len(batch) + 1) // 2, 2, figsize=(12., 1.65 * ((len(batch) + 1) // 2)), squeeze=False)
        used = []
        for ax, spec in zip(axes.flat, batch):
            try:
                state = mirror.load_source(spec)
            except (FileNotFoundError, ValueError) as error:
                skipped.append(dict(source=spec, reason=str(error)))
                ax.set_visible(False)
                continue
            mirror.draw_morphology(ax, state, spec["label"])
            rows.append(mirror.source_provenance(spec, state))
            used.append(ax)
            del state
        for ax in list(axes.flat)[len(batch):]:
            ax.set_visible(False)
        if used:
            save_figure(fig, used, output_dir / f"figures/source_candidates_{page:02d}.png")
        else:
            plt.close(fig)
    base._atomic_json(output_dir / "reports/candidates.json", dict(candidates=rows, skipped=skipped,
                       criterion="visible columnar/equiaxed spatial contrast within melted material; not melt depth alone",
                       pf_calls=0))
    print(json.dumps(dict(candidates=len(rows), skipped=len(skipped), output=str(output_dir))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    collect(json.loads(args.sources_json.read_text()), args.output_dir)


if __name__ == "__main__":
    main()
