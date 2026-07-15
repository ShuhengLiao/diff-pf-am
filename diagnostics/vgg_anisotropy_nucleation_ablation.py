"""Run a 2x2 anisotropy/nucleation ablation at the best VGG parameters."""
import argparse
import json
import time
from pathlib import Path

import jax
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.pf.config import ModelParameters


DEFAULT_CALIBRATION = Path(
    "data/local_results/pf/vgg_soft_experimental_noclip_lr0p01_iter300/"
    "reports/calibration.json"
)
DEFAULT_OUT_DIR = Path(
    "data/local_results/pf/vgg_soft_experimental_noclip_lr0p01_iter300"
)
CASE_DEFINITIONS = (
    ("baseline", "baseline", 0.0, False),
    ("baseline_anisotropy", "baseline + anisotropy", 1.0, False),
    ("baseline_nucleation", "baseline + nucleation", 0.0, True),
    ("full", "full", 1.0, True),
)


def _run_case(problem, simulate, summarize_case, name, parameters):
    start = time.time()
    output = simulate(parameters)
    jax.block_until_ready(output)
    return summarize_case(name, output, problem, time.time() - start)


def _render(path, arrays, summaries, problem):
    colors = np.asarray(problem["poly"].unique_oris_rgb)[2]
    if colors.max() > 1.0:
        colors = colors / 255.0
    fig, axes = plt.subplots(1, 4, figsize=(14.8, 4.1))
    for axis, (key, title, _, _) in zip(axes, CASE_DEFINITIONS):
        values = arrays[key]
        image = np.rot90(colors[values["orientation_ids"]], 2)
        melted = np.rot90(values["melted_slice"], 2)
        axis.imshow(image)
        axis.contour(melted, levels=[0.5], colors="cyan", linewidths=0.8)
        axis.set_title(
            f"{title}\n"
            f"seeds={summaries[key]['seed_centers_3d']}, "
            f"components={summaries[key]['orientation_components']}",
            fontsize=11,
        )
        axis.set_xticks([])
        axis.set_yticks([])
    fig.tight_layout(w_pad=0.8)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run(calibration_path, out_dir, seed, overwrite=False):
    from diagnostics.vgg_best_fragmentation_diagnostic import (
        _make_forward,
        _summarize_case,
    )
    from src.pf.calibration.ambbench_case0 import build_case0_problem

    figure_path = out_dir / "figures" / "anisotropy_nucleation_ablation.png"
    report_path = out_dir / "reports" / "anisotropy_nucleation_ablation.json"
    numpy_path = out_dir / "numpy" / "anisotropy_nucleation_ablation.npz"
    existing = [
        path for path in (figure_path, report_path, numpy_path) if path.exists()
    ]
    if existing and not overwrite:
        raise FileExistsError(
            "refusing to overwrite: " + ", ".join(str(path) for path in existing)
        )

    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    best = min(calibration["history"], key=lambda row: row["soft_vgg_loss"])
    full_parameters = ModelParameters(
        m_g=best["m_g"],
        kappa_g=best["kappa_g"],
        rate_scale=best["rate_scale"],
    )
    no_nucleation_parameters = full_parameters._replace(rate_scale=1e-30)
    config_data = calibration["config"]
    base_problem = build_case0_problem(
        config_data["n_steps"], config_data["chunk"]
    )

    summaries = {}
    arrays = {}
    problems = {}
    for epsilon in (0.0, 1.0):
        problem = dict(base_problem)
        problem["config"] = base_problem["config"]._replace(
            anisotropy_epsilon=epsilon
        )
        simulate = _make_forward(problem, seed)
        problems[epsilon] = problem
        for key, _, case_epsilon, nucleation_enabled in CASE_DEFINITIONS:
            if case_epsilon != epsilon:
                continue
            parameters = (
                full_parameters
                if nucleation_enabled
                else no_nucleation_parameters
            )
            summary, case_arrays = _run_case(
                problem, simulate, _summarize_case, key, parameters
            )
            summaries[key] = summary
            arrays[key] = case_arrays
            print(
                f"{key}: seeds={summary['seed_centers_3d']} "
                f"components={summary['orientation_components']} "
                f"boundary_density={summary['hard_boundary_density_in_melted_slice']:.6f}",
                flush=True,
            )

    config = base_problem["config"]
    liquidus = config.nucleation.liquidus_temperature
    report = {
        "source_calibration": str(calibration_path),
        "best_iteration": int(best["iteration"]),
        "seed": int(seed),
        "parameters": full_parameters._asdict(),
        "phase_field_temperature_K": float(config.material.melting_temperature),
        "cnt_liquidus_temperature_K": float(
            config.material.melting_temperature if liquidus is None else liquidus
        ),
        "cases": {
            key: {
                "title": title,
                "anisotropy_epsilon": epsilon,
                "nucleation_enabled": nucleation_enabled,
                **summaries[key],
            }
            for key, title, epsilon, nucleation_enabled in CASE_DEFINITIONS
        },
    }

    for path in (figure_path, report_path, numpy_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    _render(figure_path, arrays, summaries, problems[1.0])
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    np.savez_compressed(
        numpy_path,
        **{
            f"{case}_{name}": value
            for case, case_arrays in arrays.items()
            for name, value in case_arrays.items()
        },
    )
    print(f"saved {figure_path}", flush=True)
    print(f"saved {report_path}", flush=True)
    print(f"saved {numpy_path}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    namespace = parse_args()
    run(
        namespace.calibration,
        namespace.out_dir,
        namespace.seed,
        overwrite=namespace.overwrite,
    )
