"""Scan the production hard-forward loss around the SS316L G0 iter-13 best."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.ss316l_design.roi_vgg_design import configure_vgg_target
from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import (
    POC_N_STEPS,
    POC_REMAT_CHUNK_STEPS,
    POC_REMAT_CHUNKS_PER_BLOCK,
    POC_REMAT_INNER_STEPS,
    POC_REMAT_LEVELS,
    build_poc_problem,
    make_poc_objective,
    prepare_target,
)


BASE_ITERATION = 13
TARGET_PROCESS = np.asarray((250.0, 300.0), dtype=np.float64)
EXPECTED_GRID_SHAPE_ZYX = (20, 40, 104)
EXPECTED_BOUNDARY_SHAPE = (39, 199)
EXPECTED_Q13 = np.asarray(
    (-0.2391008734703064, 0.25448721647262573), dtype=np.float64
)
EXPECTED_DELTA_Q = np.asarray(
    (-0.00046902894973754883, 0.0014889538288116455), dtype=np.float64
)
EXPECTED_CENTER = {
    "P_W": 196.8338623046875,
    "v_mm_per_s": 386.94000244140625,
    "L_ref": 1.5752023458480835,
    "vgg_roi_loss_raw": 3.068190097808838,
}
EXPECTED_FOLLOWING_PROCESS = np.asarray(
    (196.74156188964844, 387.5165710449219), dtype=np.float64
)
OVERFLOW_WEIGHT = 10.0

CSV_FIELDS = (
    "point_id",
    "stage",
    "source",
    "i",
    "j",
    "P_W",
    "v_mm_per_s",
    "q0",
    "q1",
    "delta_q0",
    "delta_q1",
    "L_ref",
    "delta_L_ref",
    "D",
    "delta_D",
    "vgg_roi_loss_normalized",
    "mask_loss_normalized",
    "overflow_loss",
)


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _load_history(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    expected_fields = (
        "iteration",
        "P",
        "v",
        "total_loss",
        "vgg_roi_loss_raw",
        "dL_dP",
        "dL_dv",
    )
    if tuple(reader.fieldnames or ()) != expected_fields or len(rows) != 101:
        raise RuntimeError("Recover history does not match the frozen contract")
    parsed = []
    for expected_iteration, row in enumerate(rows):
        values = {
            "iteration": int(row["iteration"]),
            **{
                name: float(row[name])
                for name in expected_fields
                if name != "iteration"
            },
        }
        if values["iteration"] != expected_iteration:
            raise RuntimeError("Recover history iterations are not contiguous")
        if not np.all(np.isfinite(tuple(values.values()))):
            raise FloatingPointError(
                f"non-finite Recover history row {expected_iteration}"
            )
        parsed.append(values)
    return parsed


def _distance(power, velocity):
    process = np.asarray((power, velocity), dtype=np.float64)
    return float(np.linalg.norm((process - TARGET_PROCESS) / TARGET_PROCESS))


def _validate_inputs(problem, target, normalization, metadata, recover, history):
    if tuple(problem["shape_zyx"]) != EXPECTED_GRID_SHAPE_ZYX:
        raise RuntimeError("Reduced Recover grid changed")
    if int(normalization["n_steps"]) != POC_N_STEPS:
        raise RuntimeError("normalization does not use 14,167 steps")
    if int(metadata["n_steps"]) != POC_N_STEPS:
        raise RuntimeError("target metadata does not use 14,167 steps")
    if int(recover["n_steps"]) != POC_N_STEPS:
        raise RuntimeError("Recover report does not use 14,167 steps")
    if tuple(metadata["scale_audit"]["grid_shape_zyx"]) != tuple(
        problem["shape_zyx"]
    ):
        raise RuntimeError("target metadata grid differs from rebuilt problem")
    if tuple(metadata["boundary_shape"]) != EXPECTED_BOUNDARY_SHAPE:
        raise RuntimeError("target boundary shape changed")
    if not metadata.get("same_grid_recover_target", False):
        raise RuntimeError("target is not the same-grid Recover target")
    if problem["bank_sha256"] != metadata["gaussian_bank_sha256"]:
        raise RuntimeError("rebuilt Gaussian bank differs from the target")
    if not np.array_equal(
        np.asarray(
            [metadata["target_power_W"], metadata["target_velocity_mm_per_s"]],
            dtype=np.float64,
        ),
        TARGET_PROCESS,
    ):
        raise RuntimeError("target process point changed")
    for name in ("vgg", "mask"):
        if float(normalization[name]) != float(recover["normalization"][name]):
            raise RuntimeError(f"{name} normalization differs from Recover")
    boundary = np.asarray(target["frozen"]["boundary_soft_roi"])
    if boundary.shape != EXPECTED_BOUNDARY_SHAPE or not np.all(
        np.isfinite(boundary)
    ):
        raise RuntimeError("frozen target boundary is invalid")

    center = history[BASE_ITERATION]
    following = history[BASE_ITERATION + 1]
    for name, actual, expected in (
        ("P13", center["P"], EXPECTED_CENTER["P_W"]),
        ("v13", center["v"], EXPECTED_CENTER["v_mm_per_s"]),
        ("L13", center["total_loss"], EXPECTED_CENTER["L_ref"]),
        (
            "VGG13",
            center["vgg_roi_loss_raw"],
            EXPECTED_CENTER["vgg_roi_loss_raw"],
        ),
        ("P14", following["P"], EXPECTED_FOLLOWING_PROCESS[0]),
        ("v14", following["v"], EXPECTED_FOLLOWING_PROCESS[1]),
    ):
        if actual != expected:
            raise RuntimeError(f"locked {name} changed: {actual} != {expected}")
    if not np.all(np.isfinite(EXPECTED_Q13)) or not np.all(
        np.isfinite(EXPECTED_DELTA_Q)
    ):
        raise RuntimeError("locked q13 or iter13-to-14 delta_q is non-finite")
    if float(np.linalg.norm(EXPECTED_DELTA_Q)) != 0.001561080286220016:
        raise RuntimeError("locked iter13-to-14 radius changed")


def _center_row(history, normalization):
    center = history[BASE_ITERATION]
    vgg_normalized = center["vgg_roi_loss_raw"] / float(normalization["vgg"])
    overflow = 0.0
    mask_normalized = (
        center["total_loss"] - vgg_normalized - OVERFLOW_WEIGHT * overflow
    )
    distance = _distance(center["P"], center["v"])
    return {
        "point_id": "center",
        "stage": "3x3",
        "source": "history",
        "i": 0,
        "j": 0,
        "P_W": center["P"],
        "v_mm_per_s": center["v"],
        "q0": float(EXPECTED_Q13[0]),
        "q1": float(EXPECTED_Q13[1]),
        "delta_q0": 0.0,
        "delta_q1": 0.0,
        "L_ref": center["total_loss"],
        "delta_L_ref": 0.0,
        "D": distance,
        "delta_D": 0.0,
        "vgg_roi_loss_normalized": vgg_normalized,
        "mask_loss_normalized": mask_normalized,
        "overflow_loss": overflow,
    }


def _evaluate_point(compiled, point_id, stage, q, center, i=None, j=None):
    total, auxiliary = compiled(jnp.asarray(q, dtype=jnp.float32))
    jax.block_until_ready(total)
    host = jax.device_get(auxiliary)
    process = np.asarray(host["process"], dtype=np.float64)
    values = {
        "L_ref": float(np.asarray(jax.device_get(total))),
        "vgg_roi_loss_normalized": float(
            np.asarray(host["vgg_roi_loss_normalized"])
        ),
        "mask_loss_normalized": float(
            np.asarray(host["mask_loss_normalized"])
        ),
        "overflow_loss": float(np.asarray(host["overflow_loss"])),
    }
    reconstructed = (
        values["vgg_roi_loss_normalized"]
        + values["mask_loss_normalized"]
        + OVERFLOW_WEIGHT * values["overflow_loss"]
    )
    if not np.all(np.isfinite([*process, *values.values(), reconstructed])):
        raise FloatingPointError(f"non-finite hard-forward result at {point_id}")
    if not np.isclose(
        reconstructed, values["L_ref"], rtol=2.0e-6, atol=2.0e-7
    ):
        raise RuntimeError(f"loss components do not reconstruct L_ref at {point_id}")
    distance = _distance(*process)
    row = {
        "point_id": point_id,
        "stage": stage,
        "source": "new_hard_forward",
        "i": "" if i is None else int(i),
        "j": "" if j is None else int(j),
        "P_W": float(process[0]),
        "v_mm_per_s": float(process[1]),
        "q0": float(q[0]),
        "q1": float(q[1]),
        "delta_q0": float(q[0] - EXPECTED_Q13[0]),
        "delta_q1": float(q[1] - EXPECTED_Q13[1]),
        **values,
        "delta_L_ref": values["L_ref"] - center["L_ref"],
        "D": distance,
        "delta_D": distance - center["D"],
    }
    print(json.dumps({"event": "hard_forward", **row}), flush=True)
    return row


def _write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _opposite_pair_differences(rows):
    grid = {
        (int(row["i"]), int(row["j"])): float(row["delta_L_ref"])
        for row in rows
        if row["stage"] == "3x3"
    }
    pairs = (((-1, -1), (1, 1)), ((-1, 0), (1, 0)), ((-1, 1), (1, -1)), ((0, -1), (0, 1)))
    return {
        f"{left}_vs_{right}": grid[left] - grid[right]
        for left, right in pairs
    }


def _plot_landscape(rows, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import FancyArrowPatch, Rectangle

    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.fallback": "stix",
            "font.size": 8.0,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "axes.grid": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )
    grid_rows = [row for row in rows if row["stage"] == "3x3"]
    matrix = np.full((3, 3), np.nan, dtype=np.float64)
    for row in grid_rows:
        matrix[int(row["j"]) + 1, int(row["i"]) + 1] = row["delta_L_ref"]
    limit = max(float(np.nanmax(np.abs(matrix))), np.finfo(np.float64).eps)
    figure, axis = plt.subplots(figsize=(85.0 / 25.4, 72.0 / 25.4))
    image = axis.imshow(
        matrix,
        origin="lower",
        extent=(-1.5, 1.5, -1.5, 1.5),
        cmap="RdBu_r",
        norm=TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit),
        interpolation="nearest",
        aspect="equal",
    )
    for row in grid_rows:
        i = int(row["i"])
        j = int(row["j"])
        value = float(row["delta_L_ref"])
        color = "white" if abs(value) > 0.58 * limit else "#111111"
        axis.text(i, j, f"{value:+.4f}", ha="center", va="center", color=color, fontsize=7.2)

    center = next(row for row in grid_rows if row["point_id"] == "center")
    best = min(grid_rows, key=lambda row: row["L_ref"])
    axis.add_patch(Rectangle((-0.5, -0.5), 1.0, 1.0, fill=False, edgecolor="#202020", linewidth=1.8))
    if best["point_id"] != center["point_id"]:
        axis.add_patch(Rectangle((int(best["i"]) - 0.5, int(best["j"]) - 0.5), 1.0, 1.0, fill=False, edgecolor="#F2B701", linewidth=2.2))

    target_direction = -EXPECTED_Q13 / np.linalg.norm(EXPECTED_Q13)
    endpoint = 0.66 * np.sign(target_direction)
    axis.add_patch(FancyArrowPatch((0.16, -0.16), tuple(endpoint), arrowstyle="-|>", mutation_scale=12, linewidth=1.4, color="#222222", zorder=5))
    axis.text(
        0.98,
        1.025,
        "Arrow: target / best (4r)",
        transform=axis.transAxes,
        ha="right",
        va="bottom",
        color="#222222",
        fontsize=6.8,
        zorder=6,
    )

    axis.set_xticks((-1, 0, 1))
    axis.set_yticks((-1, 0, 1))
    axis.set_xlabel(r"$\Delta q_P / dP_q$")
    axis.set_ylabel(r"$\Delta q_v / dv_q$")
    axis.tick_params(direction="in", top=False, right=False)
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("#202020")
        spine.set_linewidth(0.88)
    colorbar = figure.colorbar(image, ax=axis, fraction=0.052, pad=0.06)
    colorbar.set_label(r"$\Delta L_{ref}$")
    colorbar.ax.tick_params(direction="in")
    colorbar.outline.set_edgecolor("#202020")
    colorbar.outline.set_linewidth(0.88)
    figure.subplots_adjust(left=0.20, right=0.88, bottom=0.18, top=0.92)
    figure.savefig(path, dpi=600, facecolor="white")
    plt.close(figure)


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}")
    reports = output / "reports"
    figures = output / "figures"
    reports.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    history = _load_history(arguments.history)
    recover = _load_json(arguments.recover_final)
    normalization = _load_json(arguments.normalization)
    metadata = _load_json(arguments.target_metadata)
    problem = build_poc_problem(arguments.tesr)
    target = prepare_target(arguments.target)
    _validate_inputs(problem, target, normalization, metadata, recover, history)

    scales = {
        "vgg": float(normalization["vgg"]),
        "mask": float(normalization["mask"]),
    }
    configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")
    objective = make_poc_objective(
        problem,
        target,
        scales,
        POC_N_STEPS,
        remat_levels=POC_REMAT_LEVELS,
        remat_inner_steps=POC_REMAT_INNER_STEPS,
        remat_chunks_per_block=POC_REMAT_CHUNKS_PER_BLOCK,
        remat_chunk_steps=POC_REMAT_CHUNK_STEPS,
    )
    first_q = EXPECTED_Q13 + np.abs(EXPECTED_DELTA_Q) * np.asarray((-1, -1))
    compiled = jax.jit(objective).lower(jnp.asarray(first_q, dtype=jnp.float32)).compile()

    center = _center_row(history, normalization)
    rows = []
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            if i == 0 and j == 0:
                rows.append(center)
                continue
            q = EXPECTED_Q13 + np.asarray(
                (i * abs(EXPECTED_DELTA_Q[0]), j * abs(EXPECTED_DELTA_Q[1])),
                dtype=np.float64,
            )
            rows.append(
                _evaluate_point(
                    compiled,
                    f"grid_i{i:+d}_j{j:+d}",
                    "3x3",
                    q,
                    center,
                    i=i,
                    j=j,
                )
            )

    neighbors = [row for row in rows if row["source"] == "new_hard_forward"]
    strict_descent_3x3 = any(
        row["L_ref"] < EXPECTED_CENTER["L_ref"] for row in neighbors
    )
    target_ray = {"4r": None, "8r": None}
    if not strict_descent_3x3:
        radius = float(np.linalg.norm(EXPECTED_DELTA_Q))
        unit_target = -EXPECTED_Q13 / np.linalg.norm(EXPECTED_Q13)
        for multiplier in (4, 8):
            q = EXPECTED_Q13 + multiplier * radius * unit_target
            row = _evaluate_point(
                compiled,
                f"target_ray_{multiplier}r",
                "target_ray",
                q,
                center,
            )
            rows.append(row)
            target_ray[f"{multiplier}r"] = row

    best = min(rows, key=lambda row: row["L_ref"])
    ray_descent = any(
        row is not None and row["L_ref"] < EXPECTED_CENTER["L_ref"]
        for row in target_ray.values()
    )
    if strict_descent_3x3:
        final_class = "A"
        interpretation = "3x3_contains_hard_descent_channel"
    elif ray_descent:
        final_class = "B"
        interpretation = "local_barrier_with_farther_target_ray_descent"
    else:
        final_class = "C"
        interpretation = "no_descent_in_3x3_or_target_ray"

    pair_differences = _opposite_pair_differences(rows)
    local_classification = (
        "descent_channel"
        if strict_descent_3x3
        else (
            "asymmetric_sampled_local_minimum"
            if any(value != 0.0 for value in pair_differences.values())
            else "symmetric_sampled_local_minimum"
        )
    )
    summary = {
        "complete": True,
        "strict_descent_in_3x3": strict_descent_3x3,
        "best_sampled_point": best,
        "best_displacement_from_q13": {
            "delta_q0": best["delta_q0"],
            "delta_q1": best["delta_q1"],
        },
        "local_3x3_classification": local_classification,
        "opposite_pair_delta_L_differences": pair_differences,
        "target_ray_executed": not strict_descent_3x3,
        "target_ray": target_ray,
        "final_class": final_class,
        "interpretation": interpretation,
        "new_hard_forward_count": len(rows) - 1,
    }
    _write_csv(reports / "landscape.csv", rows)
    _write_json(reports / "summary.json", summary)
    _plot_landscape(rows, figures / "landscape.png")
    print(json.dumps({"event": "complete", **summary}), flush=True)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tesr", type=Path, default=Path("data/neper/ex2_full_5um/raster.tesr")
    )
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--recover-final", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, required=True)
    parser.add_argument("--target-metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
