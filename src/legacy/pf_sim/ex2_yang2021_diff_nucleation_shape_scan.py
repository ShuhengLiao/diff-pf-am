"""Scan Yang2021 cubical and rounded finite nuclei over four rate scales."""
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import itertools
import json
from pathlib import Path

import jax
import jax.numpy as np
import numpy as onp

from src.legacy.pf_sim import ex2_forward as ex2
from src.legacy.pf_sim.ex2_yang2021_diff_nucleation_kernel7 import run_forward
from src.legacy.pf_sim.ex2_yang2021_diff_nucleation_repro import _build_ex2


DEFAULT_OUT_DIR = Path(
    "data/local_results/yang2021_diff_nucleation_shape_scan"
)
CUBE27_OFFSETS = tuple(itertools.product((-1, 0, 1), repeat=3))
ROUND19_OFFSETS = tuple(
    offset
    for offset in itertools.product((-1, 0, 1), repeat=3)
    if sum(component**2 for component in offset) <= 2
)


def make_conflict_offsets(kernel_offsets):
    return tuple(sorted({
        tuple(left[axis] - right[axis] for axis in range(3))
        for left in kernel_offsets
        for right in kernel_offsets
    }))


CUBE27_CONFLICT_OFFSETS = make_conflict_offsets(CUBE27_OFFSETS)
ROUND19_CONFLICT_OFFSETS = make_conflict_offsets(ROUND19_OFFSETS)
KERNEL_CASES = (
    (
        "cube27",
        "3x3x3 cube (27-cell)",
        "yang2021_cube27",
        CUBE27_OFFSETS,
        CUBE27_CONFLICT_OFFSETS,
    ),
    (
        "round19",
        "rounded radius-sqrt(2) (19-cell)",
        "yang2021_round19",
        ROUND19_OFFSETS,
        ROUND19_CONFLICT_OFFSETS,
    ),
)


def _rate_tag(rate_scale):
    return f"{float(rate_scale):g}".replace(".", "p").replace("-", "m")


def _run_no_nucleation(scale, n_steps):
    poly, _, y0, get_T_step, rhs_with_T, _, grid_shape = _build_ex2(
        scale, n_steps
    )
    power = ex2.P_ground_truth(np.arange(n_steps + 1) * ex2.DT)
    T0 = np.reshape(get_T_step(0, power), (-1,))

    def step(state, step_id):
        eta, T_prev = state
        T_crt = np.reshape(get_T_step(step_id + 1, power), (-1,))
        eta_next = eta + ex2.DT * rhs_with_T(
            eta, T_prev[:, None], power
        )
        return (eta_next, T_crt), None

    @jax.jit
    def simulate():
        return jax.lax.scan(
            step,
            (y0, T0),
            np.arange(n_steps, dtype=np.int32),
        )[0][0]

    eta = simulate()
    eta.block_until_ready()
    return (
        poly,
        onp.asarray(np.argmax(eta, axis=1), dtype=onp.int16),
        grid_shape,
    )


def _render_comparison(
    groups, baseline_ids, colors, grid_shape, out_path, title
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nz, ny, nx = grid_shape
    ycut = 47 if ny > 47 else ny // 2
    panels = [
        (label, ids.reshape(nz, ny, nx)[:, ycut, :])
        for label, ids in groups
    ]
    panels.append(("no nucleation", baseline_ids.reshape(nz, ny, nx)[:, ycut, :]))
    fig, axes = plt.subplots(
        1, len(panels), figsize=(4.2 * len(panels), 4.4),
        sharey=True, constrained_layout=True,
    )
    for ax, (label, ids) in zip(axes, panels):
        ax.imshow(
            colors[ids], origin="lower", interpolation="nearest", aspect="auto",
            extent=(0.0, ex2.L, 0.0, ex2.H),
        )
        ax.set_title(label)
        ax.set_xlabel("x (mm)")
        ax.grid(alpha=0.35)
    axes[0].set_ylabel("z (mm)")
    fig.suptitle(
        f"{title} at y-index {ycut} "
        f"(y={(ycut + 0.5) * ex2.W / ny:.3f} mm)",
        fontsize=15,
    )
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _render_combined(
    results, baseline_ids, colors, grid_shape, out_path
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nz, ny, nx = grid_shape
    ycut = 47 if ny > 47 else ny // 2
    column_labels = [label for label, _ in results["cube27"]] + ["no nucleation"]
    fig, axes = plt.subplots(
        2, len(column_labels), figsize=(21.0, 8.2),
        sharex=True, sharey=True, constrained_layout=True,
    )
    for row, (case, row_label) in enumerate((
        ("cube27", "3x3x3 cube (27-cell)"),
        ("round19", "rounded radius-sqrt(2) (19-cell)"),
    )):
        row_ids = [ids for _, ids in results[case]] + [baseline_ids]
        for column, ids in enumerate(row_ids):
            section = ids.reshape(nz, ny, nx)[:, ycut, :]
            axes[row, column].imshow(
                colors[section], origin="lower", interpolation="nearest",
                aspect="auto", extent=(0.0, ex2.L, 0.0, ex2.H),
            )
            axes[row, column].grid(alpha=0.35)
            axes[row, column].set_xlabel("x (mm)")
            if row == 0:
                axes[row, column].set_title(column_labels[column])
        axes[row, 0].set_ylabel(f"{row_label}\nz (mm)")
    fig.suptitle(
        f"Yang2021 finite-nucleus final IPF-z comparison at y-index {ycut} "
        f"(y={(ycut + 0.5) * ex2.W / ny:.3f} mm)",
        fontsize=15,
    )
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_scan(
    scale="full",
    n_steps=ex2.N_STEPS,
    seed=0,
    rate_scales=(1.0, 0.1, 0.01, 0.001),
    stage_steps=None,
    out_dir=DEFAULT_OUT_DIR,
    overwrite=False,
):
    out_dir = Path(out_dir)
    figure_dir = out_dir / "figures"
    report_dir = out_dir / "reports"
    figure_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    comparison_paths = {
        "cube27": figure_dir / "yang2021_cube27_rate_scale_final_ipf_comparison.png",
        "round19": figure_dir / "yang2021_round19_rate_scale_final_ipf_comparison.png",
        "combined": figure_dir / "yang2021_cube27_round19_rate_scale_final_ipf_comparison.png",
        "report": report_dir / "yang2021_shape_rate_scan_report.json",
    }
    if not overwrite:
        existing = [str(path) for path in comparison_paths.values() if path.exists()]
        if existing:
            raise FileExistsError("refusing to overwrite: " + ", ".join(existing))

    results = {"cube27": [], "round19": []}
    group_reports = {}
    for case, kernel_name, prefix, offsets, conflict_offsets in KERNEL_CASES:
        group_reports[case] = {}
        for rate_scale in rate_scales:
            label = f"rate scale={float(rate_scale):g}"
            group_dir = out_dir / case / f"rate_scale_{_rate_tag(rate_scale)}"
            report = run_forward(
                scale=scale,
                n_steps=n_steps,
                seed=seed,
                rate_scale=rate_scale,
                stage_steps=stage_steps,
                out_dir=group_dir,
                overwrite=overwrite,
                kernel_offsets=offsets,
                conflict_offsets=conflict_offsets,
                kernel_name=kernel_name,
                output_prefix=prefix,
            )
            import matplotlib.pyplot as plt
            plt.close("all")
            numpy_path = group_dir / "numpy" / f"{prefix}_forward.npz"
            with onp.load(numpy_path) as data:
                final_orientation = data["final_orientation"].copy()
            results[case].append((label, final_orientation))
            group_reports[case][label] = report

    poly, baseline_ids, grid_shape = _run_no_nucleation(scale, n_steps)
    baseline_dir = out_dir / "no_nucleation"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    onp.save(baseline_dir / "final_orientation.npy", baseline_ids)
    colors = onp.clip(onp.asarray(poly.unique_oris_rgb[2]), 0.0, 1.0)
    _render_comparison(
        results["cube27"], baseline_ids, colors, grid_shape,
        comparison_paths["cube27"],
        "Yang2021 3x3x3 cube final microstructure IPF-z comparison",
    )
    _render_comparison(
        results["round19"], baseline_ids, colors, grid_shape,
        comparison_paths["round19"],
        "Yang2021 rounded 19-cell final microstructure IPF-z comparison",
    )
    _render_combined(
        results, baseline_ids, colors, grid_shape, comparison_paths["combined"]
    )
    summary = {
        "scale": scale,
        "n_steps": int(n_steps),
        "seed": int(seed),
        "rate_scales": [float(value) for value in rate_scales],
        "kernels": {
            "cube27": {"cell_count": len(CUBE27_OFFSETS)},
            "round19": {"cell_count": len(ROUND19_OFFSETS)},
        },
        "groups": group_reports,
        "outputs": {key: str(path) for key, path in comparison_paths.items()},
    }
    comparison_paths["report"].write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"saved comparison figures in {figure_dir}", flush=True)
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=tuple(ex2.SCALES), default="full")
    parser.add_argument("--n-steps", type=int, default=ex2.N_STEPS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--rate-scales", type=float, nargs=4,
        default=(1.0, 0.1, 0.01, 0.001),
    )
    parser.add_argument("--stage-steps", type=int, nargs=4, default=None)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--overwrite", action="store_true")
    ns = parser.parse_args()
    if ns.n_steps < 4:
        parser.error("--n-steps must be at least four")
    if any(value <= 0.0 for value in ns.rate_scales):
        parser.error("all --rate-scales must be positive")
    return ns


def main():
    ns = parse_args()
    run_scan(
        scale=ns.scale,
        n_steps=ns.n_steps,
        seed=ns.seed,
        rate_scales=ns.rate_scales,
        stage_steps=ns.stage_steps,
        out_dir=ns.out_dir,
        overwrite=ns.overwrite,
    )


if __name__ == "__main__":
    main()
