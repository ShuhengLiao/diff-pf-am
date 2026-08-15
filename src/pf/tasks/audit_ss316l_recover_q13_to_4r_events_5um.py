"""Audit hard nucleation events between the SS316L Recover q13 and 4r points."""

from __future__ import annotations

import argparse
import csv
import json
from math import prod
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.solver import (
    make_compact_sphere_stepper,
)
from src.pf.ss316l_design.roi_vgg_design import (
    OVERFLOW_WEIGHT,
    _two_level_remat_scan,
    configure_vgg_target,
    melt_soft_mask,
    overflow_relu_loss,
    roi_soft_boundary,
    soft_dice_loss,
    xz_center_slice,
)
from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import (
    POC_N_STEPS,
    POC_REMAT_CHUNK_STEPS,
    build_poc_problem,
    prepare_target,
)
from src.pf.vgg_design import vgg_bridge


EXPECTED_GRID_SHAPE_ZYX = (20, 40, 104)
EXPECTED_BOUNDARY_SHAPE = (39, 199)
EXPECTED_ACCEPTED_SITES = 4155
DT_S = 2.0e-7
EXPECTED_POINTS = {
    "q13": {
        "P_W": 196.8338623046875,
        "v_mm_per_s": 386.94000244140625,
        "q": (-0.2391008734703064, 0.25448721647262573),
        "L_ref": 1.5752023458480835,
    },
    "4r": {
        "P_W": 197.67727661132812,
        "v_mm_per_s": 385.1831359863281,
        "q": (-0.23482518735644506, 0.24993638634877693),
        "L_ref": 1.5232982635498047,
    },
}
LOSS_ATOL = 1.0e-6
LOSS_RTOL = 1.0e-6

CSV_FIELDS = (
    "site_id",
    "orientation_id",
    "q13_status",
    "r4_status",
    "status_transition",
    "identity_or_status_change",
    "q13_firing_step",
    "r4_firing_step",
    "q13_firing_time_us",
    "r4_firing_time_us",
    "delta_firing_step",
    "delta_firing_time_us",
    "q13_common_firing_rank",
    "r4_common_firing_rank",
    "delta_common_firing_rank",
)


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _load_landscape(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    by_id = {row["point_id"]: row for row in rows}
    if "center" not in by_id or "target_ray_4r" not in by_id:
        raise RuntimeError("landscape must contain center and target_ray_4r")
    return {"q13": by_id["center"], "4r": by_id["target_ray_4r"]}


def _validate_inputs(problem, target, normalization, metadata, recover, landscape):
    if tuple(problem["shape_zyx"]) != EXPECTED_GRID_SHAPE_ZYX:
        raise RuntimeError("Reduced Recover grid changed")
    if int(problem["bank"].accepted_count) != EXPECTED_ACCEPTED_SITES:
        raise RuntimeError("accepted Gaussian-bank site count changed")
    if problem["bank_sha256"] != metadata["gaussian_bank_sha256"]:
        raise RuntimeError("rebuilt Gaussian bank differs from the target")
    if tuple(metadata["boundary_shape"]) != EXPECTED_BOUNDARY_SHAPE:
        raise RuntimeError("target boundary shape changed")
    if not metadata.get("same_grid_recover_target", False):
        raise RuntimeError("target is not the frozen same-grid Recover target")
    for source_name, source in (
        ("normalization", normalization),
        ("target metadata", metadata),
        ("Recover result", recover),
    ):
        if int(source["n_steps"]) != POC_N_STEPS:
            raise RuntimeError(f"{source_name} does not use 14,167 steps")
    for scale in ("vgg", "mask"):
        if float(normalization[scale]) != float(recover["normalization"][scale]):
            raise RuntimeError(f"{scale} normalization differs from Recover")
    boundary = np.asarray(target["frozen"]["boundary_soft_roi"])
    if boundary.shape != EXPECTED_BOUNDARY_SHAPE or not np.all(np.isfinite(boundary)):
        raise RuntimeError("frozen target boundary is invalid")
    for name, expected in EXPECTED_POINTS.items():
        row = landscape[name]
        actual = np.asarray(
            [
                float(row["P_W"]),
                float(row["v_mm_per_s"]),
                float(row["q0"]),
                float(row["q1"]),
                float(row["L_ref"]),
            ],
            dtype=np.float64,
        )
        wanted = np.asarray(
            [expected["P_W"], expected["v_mm_per_s"], *expected["q"], expected["L_ref"]],
            dtype=np.float64,
        )
        if not np.allclose(actual, wanted, rtol=0.0, atol=1.0e-12):
            raise RuntimeError(f"landscape {name} point differs from the locked point")


def _make_event_forward(problem, target, scales):
    shape = tuple(int(value) for value in problem["shape_zyx"])
    if int(prod(shape)) != int(problem["initial_eta"].shape[0]):
        raise ValueError("problem shape does not match initial_eta")
    accepted = int(problem["bank"].accepted_count)
    initialize, phase_step = make_compact_sphere_stepper(
        problem["config"],
        problem["bank"],
        problem["sphere_config"],
        fused_scatter=False,
    )
    temperature_at_step = problem["temperature_for_process"]
    boundary_indices = problem["artificial_boundary_indices"]
    parameters = problem["parameters"]
    initial_eta = jnp.asarray(problem["initial_eta"])
    fixed_roi = jnp.asarray(target["roi_mask_xz"], dtype=jnp.float32)
    bounding_box = tuple(int(value) for value in target["roi_bounding_box"])
    target_melt = jnp.asarray(
        target["frozen"]["melt_mask_soft_xz"], dtype=jnp.float32
    )
    vgg_scale = jnp.asarray(scales["vgg"], dtype=jnp.float32)
    mask_scale = jnp.asarray(scales["mask"], dtype=jnp.float32)

    def forward(process):
        process = jnp.asarray(process, dtype=jnp.float32)
        initial_temperature = temperature_at_step(0, process)
        state = initialize(initial_eta, initial_temperature)
        initial_flat = jnp.reshape(initial_temperature, (-1,))
        carry = (
            state,
            xz_center_slice(initial_flat, shape),
            initial_flat[boundary_indices],
            jnp.full((accepted,), -1, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
        )

        def one_step(value, step_id):
            state_value, maximum_xz, maximum_boundary, first_fire, mismatch_count = value
            temperature = temperature_at_step(step_id + 1, process)
            state_next, diagnostics = phase_step(state_value, temperature, parameters)
            transition = (~state_value.hard.fired) & state_next.hard.fired
            event_hard = diagnostics.threshold.event_hard
            mismatch_count = mismatch_count + jnp.sum(
                transition != event_hard, dtype=jnp.int32
            )
            transition_accepted = transition[:accepted]
            step_number = step_id.astype(jnp.int32) + 1
            first_fire = jnp.where(
                transition_accepted & (first_fire < 0), step_number, first_fire
            )
            flat = jnp.reshape(temperature, (-1,))
            return (
                state_next,
                jnp.maximum(maximum_xz, xz_center_slice(flat, shape)),
                jnp.maximum(maximum_boundary, flat[boundary_indices]),
                first_fire,
                mismatch_count,
            )

        final = _two_level_remat_scan(
            one_step,
            carry,
            POC_N_STEPS,
            chunk_steps=POC_REMAT_CHUNK_STEPS,
            prevent_cse=True,
            offload_outer_state=False,
        )
        final_state, maximum_xz, maximum_boundary, first_fire, mismatch_count = final
        eta_xz = xz_center_slice(final_state.eta, shape)
        boundary = roi_soft_boundary(eta_xz, fixed_roi, bounding_box)
        vgg_raw, _ = vgg_bridge.vgg_loss_with_aux(boundary[None, ...])
        mask_raw = soft_dice_loss(melt_soft_mask(maximum_xz), target_melt)
        vgg_normalized = vgg_raw / vgg_scale
        mask_normalized = mask_raw / mask_scale
        overflow_loss = overflow_relu_loss(maximum_boundary)
        total = vgg_normalized + mask_normalized + OVERFLOW_WEIGHT * overflow_loss
        return {
            "process": process,
            "L_ref": total,
            "vgg_roi_loss_normalized": vgg_normalized,
            "mask_loss_normalized": mask_normalized,
            "overflow_loss": overflow_loss,
            "first_fire_step": first_fire,
            "hard_fired": final_state.hard.fired[:accepted],
            "hard_captured": final_state.hard.captured[:accepted],
            "event_transition_mismatch_count": mismatch_count,
        }

    return forward


def _host_result(device_result):
    host = jax.device_get(device_result)
    return {
        "process": np.asarray(host["process"], dtype=np.float64),
        "L_ref": float(np.asarray(host["L_ref"])),
        "vgg_roi_loss_normalized": float(
            np.asarray(host["vgg_roi_loss_normalized"])
        ),
        "mask_loss_normalized": float(np.asarray(host["mask_loss_normalized"])),
        "overflow_loss": float(np.asarray(host["overflow_loss"])),
        "first_fire_step": np.asarray(host["first_fire_step"], dtype=np.int32),
        "hard_fired": np.asarray(host["hard_fired"], dtype=bool),
        "hard_captured": np.asarray(host["hard_captured"], dtype=bool),
        "event_transition_mismatch_count": int(
            np.asarray(host["event_transition_mismatch_count"])
        ),
    }


def _validate_result(name, result):
    expected = EXPECTED_POINTS[name]
    if not np.allclose(
        result["process"],
        (expected["P_W"], expected["v_mm_per_s"]),
        rtol=0.0,
        atol=0.0,
    ):
        raise RuntimeError(f"{name} process drifted")
    components = np.asarray(
        [
            result["L_ref"],
            result["vgg_roi_loss_normalized"],
            result["mask_loss_normalized"],
            result["overflow_loss"],
        ]
    )
    if not np.all(np.isfinite(components)):
        raise FloatingPointError(f"{name} objective is non-finite")
    reconstructed = (
        result["vgg_roi_loss_normalized"]
        + result["mask_loss_normalized"]
        + OVERFLOW_WEIGHT * result["overflow_loss"]
    )
    if not np.isclose(result["L_ref"], reconstructed, rtol=LOSS_RTOL, atol=LOSS_ATOL):
        raise RuntimeError(f"{name} objective components do not reconstruct L_ref")
    if not np.isclose(
        result["L_ref"], expected["L_ref"], rtol=LOSS_RTOL, atol=LOSS_ATOL
    ):
        raise RuntimeError(
            f"{name} L_ref drifted: {result['L_ref']} vs {expected['L_ref']}"
        )
    if result["event_transition_mismatch_count"] != 0:
        raise RuntimeError(f"{name} event_hard differs from hard.fired transition")
    fired = result["hard_fired"]
    captured = result["hard_captured"]
    first = result["first_fire_step"]
    if fired.shape != (EXPECTED_ACCEPTED_SITES,) or captured.shape != fired.shape:
        raise RuntimeError(f"{name} lifecycle shape changed")
    if np.any(fired & captured):
        raise RuntimeError(f"{name} has sites both fired and captured")
    if not np.array_equal(fired, first >= 0):
        raise RuntimeError(f"{name} firing steps disagree with final fired state")
    if np.any((first[fired] < 1) | (first[fired] > POC_N_STEPS)):
        raise RuntimeError(f"{name} firing steps are outside the simulation")


def _status(result):
    return np.where(result["hard_fired"], "fired", np.where(result["hard_captured"], "captured", "inactive"))


def _dense_step_rank(steps, selected):
    ranks = np.full(steps.shape, -1, dtype=np.int32)
    unique_steps = np.unique(steps[selected])
    for rank, step in enumerate(unique_steps, start=1):
        ranks[selected & (steps == step)] = rank
    return ranks


def _ids(mask):
    return [int(value) for value in np.flatnonzero(mask)]


def _timing_summary(delta_steps, common_ids):
    values = delta_steps[common_ids].astype(np.float64)
    if values.size == 0:
        return {
            "common_count": 0,
            "earlier_count": 0,
            "unchanged_count": 0,
            "later_count": 0,
            "delta_step_statistics": None,
            "major_absolute_shifts": [],
        }
    order = sorted(common_ids, key=lambda index: (-abs(int(delta_steps[index])), index))
    return {
        "common_count": int(values.size),
        "earlier_count": int(np.count_nonzero(values < 0)),
        "unchanged_count": int(np.count_nonzero(values == 0)),
        "later_count": int(np.count_nonzero(values > 0)),
        "delta_step_statistics": {
            "min": int(np.min(values)),
            "q25": float(np.quantile(values, 0.25)),
            "median": float(np.median(values)),
            "mean": float(np.mean(values)),
            "q75": float(np.quantile(values, 0.75)),
            "max": int(np.max(values)),
        },
        "major_absolute_shifts": [
            {
                "site_id": int(index),
                "delta_step": int(delta_steps[index]),
                "delta_time_us": float(delta_steps[index] * DT_S * 1.0e6),
            }
            for index in order[:10]
            if delta_steps[index] != 0
        ],
    }


def _build_comparison(q13, r4, orientations):
    q13_status = _status(q13)
    r4_status = _status(r4)
    common = q13["hard_fired"] & r4["hard_fired"]
    q13_rank = _dense_step_rank(q13["first_fire_step"], common)
    r4_rank = _dense_step_rank(r4["first_fire_step"], common)
    delta_steps = np.where(
        common, r4["first_fire_step"] - q13["first_fire_step"], 0
    ).astype(np.int32)
    delta_rank = np.where(common, r4_rank - q13_rank, 0).astype(np.int32)
    rows = []
    for site_id in range(EXPECTED_ACCEPTED_SITES):
        common_site = bool(common[site_id])
        q13_step = int(q13["first_fire_step"][site_id])
        r4_step = int(r4["first_fire_step"][site_id])
        rows.append(
            {
                "site_id": site_id,
                "orientation_id": int(orientations[site_id]),
                "q13_status": str(q13_status[site_id]),
                "r4_status": str(r4_status[site_id]),
                "status_transition": f"{q13_status[site_id]}->{r4_status[site_id]}",
                "identity_or_status_change": bool(q13_status[site_id] != r4_status[site_id]),
                "q13_firing_step": q13_step if q13_step >= 0 else "",
                "r4_firing_step": r4_step if r4_step >= 0 else "",
                "q13_firing_time_us": q13_step * DT_S * 1.0e6 if q13_step >= 0 else "",
                "r4_firing_time_us": r4_step * DT_S * 1.0e6 if r4_step >= 0 else "",
                "delta_firing_step": int(delta_steps[site_id]) if common_site else "",
                "delta_firing_time_us": float(delta_steps[site_id] * DT_S * 1.0e6) if common_site else "",
                "q13_common_firing_rank": int(q13_rank[site_id]) if common_site else "",
                "r4_common_firing_rank": int(r4_rank[site_id]) if common_site else "",
                "delta_common_firing_rank": int(delta_rank[site_id]) if common_site else "",
            }
        )
    transitions = {}
    for source, destination in (
        ("fired", "captured"),
        ("captured", "fired"),
        ("inactive", "fired"),
        ("fired", "inactive"),
    ):
        mask = (q13_status == source) & (r4_status == destination)
        transitions[f"{source}_to_{destination}"] = {
            "count": int(np.count_nonzero(mask)),
            "site_ids": _ids(mask),
        }
    changed_rank_ids = np.flatnonzero(common & (delta_rank != 0))
    major_rank_ids = sorted(
        changed_rank_ids,
        key=lambda index: (-abs(int(delta_rank[index])), int(index)),
    )[:10]
    added = (~q13["hard_fired"]) & r4["hard_fired"]
    removed = q13["hard_fired"] & (~r4["hard_fired"])
    summary = {
        "site_count": EXPECTED_ACCEPTED_SITES,
        "counts": {
            "q13": {
                "fired": int(np.count_nonzero(q13["hard_fired"])),
                "captured": int(np.count_nonzero(q13["hard_captured"])),
                "inactive": int(np.count_nonzero(q13_status == "inactive")),
            },
            "4r": {
                "fired": int(np.count_nonzero(r4["hard_fired"])),
                "captured": int(np.count_nonzero(r4["hard_captured"])),
                "inactive": int(np.count_nonzero(r4_status == "inactive")),
            },
        },
        "fired_sets": {
            "common_count": int(np.count_nonzero(common)),
            "added_count": int(np.count_nonzero(added)),
            "added_site_ids": _ids(added),
            "removed_count": int(np.count_nonzero(removed)),
            "removed_site_ids": _ids(removed),
        },
        "status_switches": transitions,
        "firing_time_shift": _timing_summary(delta_steps, _ids(common)),
        "event_order_auxiliary": {
            "common_sites_with_changed_dense_step_rank": int(changed_rank_ids.size),
            "major_rank_changes": [
                {
                    "site_id": int(index),
                    "q13_rank": int(q13_rank[index]),
                    "4r_rank": int(r4_rank[index]),
                    "delta_rank": int(delta_rank[index]),
                    "q13_firing_step": int(q13["first_fire_step"][index]),
                    "4r_firing_step": int(r4["first_fire_step"][index]),
                }
                for index in major_rank_ids
            ],
        },
    }
    return rows, summary


def _point_summary(name, result):
    expected = EXPECTED_POINTS[name]
    return {
        "P_W": float(result["process"][0]),
        "v_mm_per_s": float(result["process"][1]),
        "q": [float(value) for value in expected["q"]],
        "L_ref": result["L_ref"],
        "expected_landscape_L_ref": expected["L_ref"],
        "delta_L_ref_from_landscape": result["L_ref"] - expected["L_ref"],
        "vgg_roi_loss_normalized": result["vgg_roi_loss_normalized"],
        "mask_loss_normalized": result["mask_loss_normalized"],
        "overflow_loss": result["overflow_loss"],
        "event_hard_transition_mismatch_count": result[
            "event_transition_mismatch_count"
        ],
    }


def _write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)

    landscape = _load_landscape(arguments.landscape)
    normalization = _load_json(arguments.normalization)
    metadata = _load_json(arguments.target_metadata)
    recover = _load_json(arguments.recover_final)
    problem = build_poc_problem(arguments.tesr)
    target = prepare_target(arguments.target)
    _validate_inputs(problem, target, normalization, metadata, recover, landscape)

    configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")
    forward = _make_event_forward(
        problem,
        target,
        {"vgg": float(normalization["vgg"]), "mask": float(normalization["mask"])},
    )
    first_process = jnp.asarray(
        (EXPECTED_POINTS["q13"]["P_W"], EXPECTED_POINTS["q13"]["v_mm_per_s"]),
        dtype=jnp.float32,
    )
    compiled = jax.jit(forward).lower(first_process).compile()

    results = {}
    for name in ("q13", "4r"):
        expected = EXPECTED_POINTS[name]
        process = jnp.asarray(
            (expected["P_W"], expected["v_mm_per_s"]), dtype=jnp.float32
        )
        result = _host_result(compiled(process))
        print(
            json.dumps(
                {
                    "event": "hard_forward_complete",
                    "point": name,
                    "P_W": float(result["process"][0]),
                    "v_mm_per_s": float(result["process"][1]),
                    "L_ref": result["L_ref"],
                    "expected_L_ref": expected["L_ref"],
                    "event_transition_mismatch_count": result[
                        "event_transition_mismatch_count"
                    ],
                }
            ),
            flush=True,
        )
        _validate_result(name, result)
        results[name] = result

    if not results["4r"]["L_ref"] < results["q13"]["L_ref"]:
        raise RuntimeError("4r no longer has lower L_ref than q13")

    orientations = np.asarray(problem["bank"].orientations, dtype=np.int32)
    rows, comparison = _build_comparison(
        results["q13"], results["4r"], orientations
    )
    if len(rows) != EXPECTED_ACCEPTED_SITES:
        raise RuntimeError("event comparison row count is invalid")
    summary = {
        "complete": True,
        "points": {
            "q13": _point_summary("q13", results["q13"]),
            "4r": _point_summary("4r", results["4r"]),
        },
        "event_hard_strictly_equivalent_to_fired_transition": True,
        **comparison,
        "final_classification": None,
        "classification_basis": None,
    }
    _write_csv(reports / "event_comparison.csv", rows)
    _write_json(reports / "summary.json", summary)
    print(json.dumps({"event": "audit_complete", **summary}), flush=True)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tesr", type=Path, default=Path("data/neper/ex2_full_5um/raster.tesr")
    )
    parser.add_argument("--landscape", type=Path, required=True)
    parser.add_argument("--recover-final", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, required=True)
    parser.add_argument("--target-metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
