"""Attribute the corrected Adam jump between final PF state and objective."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    build_compact_sphere_stencil,
)
from src.pf.ss316l_design.roi_vgg_design import configure_vgg_target
from src.pf.tasks.audit_ss316l_recover_q13_to_4r_events_5um import (
    LOSS_ATOL,
    LOSS_RTOL,
)
from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import (
    build_poc_problem,
    prepare_target,
)
from src.pf.tasks.stochastic_gradient.continuous_time_hard_forward_5um import (
    make_continuous_hard_forward,
)
from src.pf.tasks.stochastic_gradient.probe_continuous_boundary_pf_integration_5um import (
    CAPACITY,
)
from src.pf.tasks.stochastic_gradient.probe_corrected_fired_boundary_integration_5um import (
    DESTINATION_ALPHA,
    EXPECTED_EVENT_BOUNDARIES,
    SOURCE_ALPHA,
    _default_contract,
    _load_json,
    _validate_input,
)
from src.pf.tasks.stochastic_gradient.probe_corrected_fired_write_mask_boundary_5um import (
    EXPECTED_FIRED_COUNT,
    _mask_record,
)
from src.pf.tasks.validate_ss316l_event_time_e2e_backward_q13_5um import (
    _make_loss_snapshot,
)


COMPONENT_KEYS = (
    "vgg_roi_loss_normalized",
    "mask_loss_normalized",
    "overflow_weighted_contribution",
)


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _validate_write_mask_report(report, source_loss, destination_loss):
    if not report["attribution_valid"]:
        raise RuntimeError("write-mask attribution input was invalid")
    if int(report["write_mask_changes"]["changed_event_count"]) != 0:
        raise RuntimeError("write-mask input no longer excludes mask changes")
    if int(report["write_mask_changes"]["changed_boundary_event_count"]) != 0:
        raise RuntimeError("boundary-event write masks changed")
    for key, expected in (("A", source_loss), ("B", destination_loss)):
        if not np.isclose(
            float(report["losses"][key]),
            expected,
            rtol=LOSS_RTOL,
            atol=LOSS_ATOL,
        ):
            raise RuntimeError(f"write-mask input loss {key} changed")


def _difference_metrics(left, right):
    difference = np.asarray(right, dtype=np.float64) - np.asarray(
        left, dtype=np.float64
    )
    return {
        "max_abs": float(np.max(np.abs(difference))),
        "l2": float(np.linalg.norm(difference.ravel())),
        "rms": float(np.sqrt(np.mean(difference**2))),
    }


def _state_change_metrics(before, after):
    return _difference_metrics(before, after)


def _attach_final_fields(device_result, record, snapshot_steps, accepted):
    _, aux = jax.device_get(device_result)
    diagnostics = {key: np.asarray(value) for key, value in aux[-1].items()}
    if not np.all(diagnostics["snapshot_written"]):
        missing = np.asarray(snapshot_steps)[
            ~diagnostics["snapshot_written"].astype(bool)
        ]
        raise RuntimeError(f"missing snapshot steps: {missing.tolist()}")
    if diagnostics["final_eta_xz"].ndim != 3:
        raise RuntimeError("final eta_xz has the wrong rank")
    if diagnostics["final_q_xz"].shape != diagnostics["final_eta_xz"].shape[:2]:
        raise RuntimeError("final q_xz shape disagrees with eta_xz")
    if diagnostics["eta_xz_snapshots"].shape[0] != len(snapshot_steps):
        raise RuntimeError("eta_xz snapshot count changed")
    if diagnostics["event_stencil_snapshots"].shape[:2] != (
        len(snapshot_steps),
        len(EXPECTED_EVENT_BOUNDARIES),
    ):
        raise RuntimeError("event-stencil snapshot shape changed")
    if record["fired"].shape != (accepted,):
        raise RuntimeError("fired mask shape changed")
    record["final_fields"] = {
        key: diagnostics[key]
        for key in (
            "final_eta_xz",
            "final_q_xz",
            "maximum_temperature_xz",
            "melt_mask_soft_xz",
            "melt_mask_hard_xz",
            "boundary_soft_roi",
            "eta_xz_snapshots",
            "event_stencil_snapshots",
        )
    }
    record["loss_components"] = {
        key: float(np.asarray(diagnostics[key])) for key in COMPONENT_KEYS
    }
    record["overflow_loss"] = float(np.asarray(diagnostics["overflow_loss"]))
    return record


def _validate_pair(source, destination):
    if source["fired_ids"].size != EXPECTED_FIRED_COUNT:
        raise RuntimeError("source fired count changed")
    if destination["fired_ids"].size != EXPECTED_FIRED_COUNT:
        raise RuntimeError("destination fired count changed")
    for key in ("fired", "written", "captured", "sequence", "write_masks"):
        if not np.array_equal(source[key], destination[key]):
            raise RuntimeError(f"baseline {key} changed")
    source_valid = source["attempt_valid"]
    destination_valid = destination["attempt_valid"]
    source_attempt_ids = source["attempt_event_ids"][source_valid]
    destination_attempt_ids = destination["attempt_event_ids"][destination_valid]
    return {
        "source_attempt_count": int(source_attempt_ids.size),
        "destination_attempt_count": int(destination_attempt_ids.size),
        "attempt_event_id_multiset_identical": bool(
            np.array_equal(
                np.sort(source_attempt_ids), np.sort(destination_attempt_ids)
            )
        ),
        "complete_attempt_event_id_order_identical": bool(
            np.array_equal(source_attempt_ids, destination_attempt_ids)
        ),
        "rejected_attempts_do_not_commit_pf_or_time": True,
    }


def _component_report(source, destination):
    source_components = source["loss_components"]
    destination_components = destination["loss_components"]
    deltas = {
        key: destination_components[key] - source_components[key]
        for key in COMPONENT_KEYS
    }
    total_delta = destination["loss"] - source["loss"]
    component_sum = float(sum(deltas.values()))
    closure_error = component_sum - total_delta
    if not np.isclose(
        component_sum, total_delta, rtol=LOSS_RTOL, atol=LOSS_ATOL
    ):
        raise RuntimeError("objective component deltas do not close")
    dominant = max(COMPONENT_KEYS, key=lambda key: abs(deltas[key]))
    return {
        "source": source_components,
        "destination": destination_components,
        "deltas": deltas,
        "component_delta_sum": component_sum,
        "total_loss_delta": total_delta,
        "closure_error": closure_error,
        "dominant_absolute_delta_component": dominant,
    }


def _final_field_report(source, destination):
    left = source["final_fields"]
    right = destination["final_fields"]
    source_orientation = np.argmax(left["final_eta_xz"], axis=-1)
    destination_orientation = np.argmax(right["final_eta_xz"], axis=-1)
    return {
        "eta_xz_difference": _difference_metrics(
            left["final_eta_xz"], right["final_eta_xz"]
        ),
        "q_xz_difference": _difference_metrics(
            left["final_q_xz"], right["final_q_xz"]
        ),
        "orientation_argmax_changed_cell_count": int(
            np.count_nonzero(source_orientation != destination_orientation)
        ),
        "boundary_soft_roi_difference": _difference_metrics(
            left["boundary_soft_roi"], right["boundary_soft_roi"]
        ),
        "maximum_temperature_xz_difference": _difference_metrics(
            left["maximum_temperature_xz"],
            right["maximum_temperature_xz"],
        ),
        "melt_mask_soft_xz_difference": _difference_metrics(
            left["melt_mask_soft_xz"], right["melt_mask_soft_xz"]
        ),
        "melt_mask_hard_changed_cell_count": int(
            np.count_nonzero(
                left["melt_mask_hard_xz"] != right["melt_mask_hard_xz"]
            )
        ),
    }


def _boundary_snapshot_report(
    source,
    destination,
    snapshot_steps,
    target_ids,
    target_valid,
):
    index_by_step = {step: index for index, step in enumerate(snapshot_steps)}
    source_xz = source["final_fields"]["eta_xz_snapshots"]
    destination_xz = destination["final_fields"]["eta_xz_snapshots"]
    source_stencil = source["final_fields"]["event_stencil_snapshots"]
    destination_stencil = destination["final_fields"]["event_stencil_snapshots"]
    rows = []
    for event_index, event_id in enumerate(target_ids):
        boundary = int(EXPECTED_EVENT_BOUNDARIES[int(event_id)])
        step_indices = [index_by_step[boundary + offset] for offset in (-1, 0, 1)]
        valid = target_valid[event_index]
        local_source = source_stencil[step_indices, event_index][:, valid]
        local_destination = destination_stencil[step_indices, event_index][:, valid]
        rows.append(
            {
                "event_id": int(event_id),
                "integer_boundary": boundary,
                "pair_difference": {
                    str(boundary + offset): {
                        "eta_xz": _difference_metrics(
                            source_xz[step_index], destination_xz[step_index]
                        ),
                        "event_stencil": _difference_metrics(
                            local_source[position], local_destination[position]
                        ),
                    }
                    for position, (offset, step_index) in enumerate(
                        zip((-1, 0, 1), step_indices, strict=True)
                    )
                },
                "source_state_change": {
                    f"{boundary - 1}_to_{boundary}": {
                        "eta_xz": _state_change_metrics(
                            source_xz[step_indices[0]], source_xz[step_indices[1]]
                        ),
                        "event_stencil": _state_change_metrics(
                            local_source[0], local_source[1]
                        ),
                    },
                    f"{boundary}_to_{boundary + 1}": {
                        "eta_xz": _state_change_metrics(
                            source_xz[step_indices[1]], source_xz[step_indices[2]]
                        ),
                        "event_stencil": _state_change_metrics(
                            local_source[1], local_source[2]
                        ),
                    },
                },
                "destination_state_change": {
                    f"{boundary - 1}_to_{boundary}": {
                        "eta_xz": _state_change_metrics(
                            destination_xz[step_indices[0]],
                            destination_xz[step_indices[1]],
                        ),
                        "event_stencil": _state_change_metrics(
                            local_destination[0], local_destination[1]
                        ),
                    },
                    f"{boundary}_to_{boundary + 1}": {
                        "eta_xz": _state_change_metrics(
                            destination_xz[step_indices[1]],
                            destination_xz[step_indices[2]],
                        ),
                        "event_stencil": _state_change_metrics(
                            local_destination[1], local_destination[2]
                        ),
                    },
                },
            }
        )
    return rows


def _postprocessing_interpolation(source, destination, target, scales):
    source_fields = source["final_fields"]
    destination_fields = destination["final_fields"]
    fixed_melt = jnp.asarray(source_fields["melt_mask_soft_xz"])
    fixed_overflow = jnp.asarray(source["overflow_loss"], dtype=jnp.float32)

    def evaluate(eta_xz):
        snapshot = _make_loss_snapshot(
            {
                "eta_xz": eta_xz,
                "melt_mask_soft_xz": fixed_melt,
                "overflow_loss": fixed_overflow,
            },
            target,
            scales,
        )
        return (
            snapshot["vgg_roi_loss_normalized"],
            snapshot["boundary_soft_roi"],
        )

    source_eta = jnp.asarray(source_fields["final_eta_xz"])
    destination_eta = jnp.asarray(destination_fields["final_eta_xz"])
    compiled = jax.jit(evaluate).lower(source_eta).compile()
    source_boundary = np.asarray(source_fields["boundary_soft_roi"])
    rows = []
    for beta in np.linspace(0.0, 1.0, 9):
        eta = source_eta + jnp.asarray(beta, source_eta.dtype) * (
            destination_eta - source_eta
        )
        loss_device, boundary_device = compiled(eta)
        loss_device.block_until_ready()
        loss, boundary = jax.device_get((loss_device, boundary_device))
        rows.append(
            {
                "beta": float(beta),
                "vgg_roi_loss_normalized": float(np.asarray(loss)),
                "boundary_difference_from_source": _difference_metrics(
                    source_boundary, np.asarray(boundary)
                ),
            }
        )
    return {
        "ran": True,
        "scope": (
            "post-processing interpolation between two final eta_xz fields; "
            "not a PF trajectory or process-parameter path"
        ),
        "points": rows,
    }


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    first_jump = _load_json(arguments.corrected_first_jump)
    source_point, destination_point = _validate_input(first_jump)
    source_loss = float(source_point["corrected_continuous_loss"])
    destination_loss = float(destination_point["corrected_continuous_loss"])
    _validate_write_mask_report(
        _load_json(arguments.write_mask_audit), source_loss, destination_loss
    )
    source_q = np.asarray(source_point["q"], dtype=np.float32)
    destination_q = np.asarray(destination_point["q"], dtype=np.float32)
    target_ids = np.asarray(sorted(EXPECTED_EVENT_BOUNDARIES), dtype=np.int32)
    snapshot_steps = tuple(
        sorted(
            {
                int(boundary) + offset
                for boundary in EXPECTED_EVENT_BOUNDARIES.values()
                for offset in (-1, 0, 1)
            }
        )
    )

    problem = build_poc_problem(arguments.tesr)
    target = prepare_target(arguments.target)
    normalization = _load_json(arguments.normalization)
    scales = {
        "vgg": float(normalization["vgg"]),
        "mask": float(normalization["mask"]),
    }
    configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")
    accepted = int(problem["bank"].accepted_count)
    stencil = build_compact_sphere_stencil(
        problem["config"], problem["bank"], problem["sphere_config"]
    )
    target_valid = np.asarray(stencil.target_valid[target_ids], dtype=bool)

    diagnostic_forward = make_continuous_hard_forward(
        problem,
        target,
        scales,
        CAPACITY,
        return_event_diagnostics=True,
        return_attempt_stream=True,
        return_write_masks=True,
        return_final_fields=True,
        snapshot_steps=snapshot_steps,
        snapshot_event_ids=tuple(target_ids.tolist()),
    )
    default_forward = make_continuous_hard_forward(
        problem, target, scales, CAPACITY
    )
    q_sample = jnp.asarray(source_q, dtype=jnp.float32)
    diagnostic_compiled = jax.jit(diagnostic_forward).lower(q_sample).compile()
    default_compiled = jax.jit(default_forward).lower(q_sample).compile()

    records = []
    for name, q, expected_loss in (
        ("alpha_0.625", source_q, source_loss),
        ("alpha_0.75", destination_q, destination_loss),
    ):
        device_result = diagnostic_compiled(jnp.asarray(q, dtype=jnp.float32))
        record = _mask_record(
            device_result,
            q,
            name,
            accepted,
            stencil.num_offsets,
        )
        record = _attach_final_fields(
            device_result, record, snapshot_steps, accepted
        )
        if not np.isclose(
            record["loss"], expected_loss, rtol=LOSS_RTOL, atol=LOSS_ATOL
        ):
            raise RuntimeError(f"{name} loss changed")
        records.append(record)
    source, destination = records
    _default_contract(default_compiled(q_sample), source, accepted)
    attempt_comparison = _validate_pair(source, destination)

    components = _component_report(source, destination)
    final_fields = _final_field_report(source, destination)
    boundary_snapshots = _boundary_snapshot_report(
        source,
        destination,
        snapshot_steps,
        target_ids,
        target_valid,
    )
    if components["dominant_absolute_delta_component"] == (
        "vgg_roi_loss_normalized"
    ):
        interpolation = _postprocessing_interpolation(
            source, destination, target, scales
        )
    else:
        interpolation = {
            "ran": False,
            "reason": "VGG was not the largest absolute objective-component delta",
        }

    report = {
        "scope": "corrected_alpha_0.625_to_0.75_final_pf_and_loss_attribution",
        "source_audit": {
            "additional_boundary_eta_mutation": False,
            "eta_mutation_operations": ["integrate_current"],
            "step_end_lifecycle_changes_eta": False,
            "eta_end_enters_next_interval_unchanged": True,
            "maximum_temperature_trackers_do_not_feed_back_into_eta": True,
        },
        "points": {
            "alpha_0.625": {
                "q": source["q"].tolist(),
                "P_W": float(source["process"][0]),
                "v_mm_per_s": float(source["process"][1]),
                "loss": source["loss"],
                "loss_components": source["loss_components"],
                "overflow_loss": source["overflow_loss"],
            },
            "alpha_0.75": {
                "q": destination["q"].tolist(),
                "P_W": float(destination["process"][0]),
                "v_mm_per_s": float(destination["process"][1]),
                "loss": destination["loss"],
                "loss_components": destination["loss_components"],
                "overflow_loss": destination["overflow_loss"],
            },
        },
        "event_validation": {
            "fired_count": EXPECTED_FIRED_COUNT,
            "fired_written_order_captured_and_write_masks_match": True,
            "attempt_comparison": attempt_comparison,
        },
        "objective_component_attribution": components,
        "final_field_comparison": final_fields,
        "snapshot_steps": list(snapshot_steps),
        "boundary_snapshot_comparison": boundary_snapshots,
        "renderer_vgg_interpolation": interpolation,
        "attribution_valid": True,
        "interpretation": "manual_pf_vs_objective_attribution_required",
        "default_forward_contract_unchanged": True,
        "no_gradient_optimizer_or_forward_physics_change": True,
    }
    _write_json(
        reports / "corrected_final_eta_loss_attribution.json", report
    )
    print(
        json.dumps(
            {
                "event": "complete",
                "source_loss": source["loss"],
                "destination_loss": destination["loss"],
                "total_delta": components["total_loss_delta"],
                "component_deltas": components["deltas"],
                "dominant_component": components[
                    "dominant_absolute_delta_component"
                ],
                "eta_xz_difference": final_fields["eta_xz_difference"],
                "orientation_argmax_changed_cell_count": final_fields[
                    "orientation_argmax_changed_cell_count"
                ],
                "renderer_vgg_interpolation_ran": interpolation["ran"],
                "attribution_valid": True,
            }
        ),
        flush=True,
    )


def parser():
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument(
        "--tesr",
        type=Path,
        default=Path("data/neper/ex2_full_5um/raster.tesr"),
    )
    value.add_argument("--target", type=Path, required=True)
    value.add_argument("--normalization", type=Path, required=True)
    value.add_argument("--corrected-first-jump", type=Path, required=True)
    value.add_argument("--write-mask-audit", type=Path, required=True)
    value.add_argument("--output-dir", type=Path, required=True)
    return value


if __name__ == "__main__":
    run(parser().parse_args())
