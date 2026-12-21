"""Run the shared TAO callbacks and save accepted states for either PF task."""
import json
from pathlib import Path
import time

import numpy as np

from core.evaluator import Evaluator
from utils.io import read_npz, save_npz, write_json, json_value
from utils.runtime import runtime_metadata
from core.tao import solve_tao


def check_replayed_gradient(actual, expected):
    """Use the production relative-L2 gradient contract for restart checks."""
    actual, expected = np.asarray(actual, np.float64), np.asarray(expected, np.float64)
    error = actual - expected
    reference_norm = np.linalg.norm(expected)
    if reference_norm > 1e-7:
        passed = np.linalg.norm(error) / reference_norm <= 1e-4
    else:
        passed = np.max(np.abs(error)) <= 2e-7
    if not passed:
        raise ValueError("Replayed gradient differs beyond the production L2 tolerance")


def read_restart(path, experiment):
    saved = read_npz(path)
    if "experiment_json" not in saved:
        raise ValueError("Use final.npz, best.npz or an accepted state saved by this package")
    if int(saved["schema_version"]) != 1:
        raise ValueError("Unsupported restart schema")
    previous = json.loads(str(saved["experiment_json"]))
    current = json_value(experiment)
    # The per-run update limit does not change the calibration problem.
    if current["name"] == "phasefield_calibration":
        for record in (previous, current):
            record.get("settings", {}).pop("MAX_UPDATES", None)
    if previous != current:
        raise ValueError("Restart inputs or scientific settings differ")
    for name in ("q", "gradient"):
        if saved[name].dtype != np.float32 or not np.isfinite(saved[name]).all():
            raise ValueError(f"Invalid restart {name}")
    if saved["q"].shape != saved["gradient"].shape or np.any((saved["q"] < 0) | (saved["q"] > 1)):
        raise ValueError("Invalid bounded restart coordinates")
    return saved


def run_tao(forward, value_and_grad, q0, normalization, output, experiment,
            state_fields, *, max_updates, restart=None, initial_line_search_step=None):
    """Callbacks return the normalized objective and task-specific array fields.

    Restart recomputes the saved point from the original initial microstructure.
    TAO starts a fresh LMVM history, matching the paper warm-restart procedure.
    """
    import jax

    saved = read_restart(restart, experiment) if restart else None
    offset = int(saved["update"]) if saved else 0
    q0 = saved["q"] if saved else np.asarray(q0, np.float32)
    if saved and float(saved["normalization"]) != float(normalization):
        raise ValueError("Restart normalization differs")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "states").mkdir()
    payloads = {}
    evaluation_times = []

    def evaluate(q, gradient):
        tick = time.monotonic()
        result = jax.device_get(jax.block_until_ready(
            (value_and_grad if gradient else forward)(q)))
        elapsed = time.monotonic() - tick
        (value, aux), grad = result if gradient else (result, None)
        if not bool(aux["finite"]) or any(np.any(aux[name] != 0) for name in
                ("overflow_count", "invalid_time_count", "ordering_error_count")):
            raise RuntimeError("Phase-field event or finite-state check failed")
        if not np.isfinite(value) or (gradient and not np.isfinite(grad).all()):
            raise FloatingPointError("Nonfinite objective or gradient")
        if gradient:
            payloads[np.asarray(q, np.float32).tobytes()] = aux
        evaluation_times.append(dict(kind="G" if gradient else "F", seconds=elapsed))
        raw = float(aux["wd_raw"]) if "wd_raw" in aux else float(value) * normalization
        print(json.dumps(dict(stage="evaluation", kind="G" if gradient else "F",
                              value=float(value), raw_wd=raw, seconds=elapsed)), flush=True)
        return (float(value), raw, np.asarray(grad, np.float32)) if gradient else (float(value), raw)

    started = time.monotonic()
    print(json.dumps(dict(stage="initial_evaluation_started", experiment=experiment["name"],
                          starting_update=offset, includes_compilation=True)), flush=True)
    value0, raw0, gradient0 = evaluate(q0, True)
    if saved:
        np.testing.assert_allclose(value0, saved["value"], rtol=1e-6, atol=1e-7)
        check_replayed_gradient(gradient0, saved["gradient"])
    evaluator = Evaluator(lambda q: evaluate(q, False), lambda q: evaluate(q, True),
                          q0, value0, raw0, gradient0, output=output, max_f=None, max_g=None)
    evaluator.points[0].update(gradient_value=value0, gradient_raw_wd=raw0)
    evaluator.metadata.update(experiment=json_value(experiment), normalization=normalization,
        initial_F_plus_G=1, initialization_seconds=time.monotonic()-started,
        starting_update=offset, optimizer_history_restored=False,
        restart_source=str(restart) if restart else None,
        runtime=runtime_metadata(("jax", "jaxlib", "numpy", "scipy", "torch", "torchvision", "petsc4py")))
    write_json(output / "config.json", evaluator.metadata)
    best_value = float("inf")
    accepted = []

    def on_model(e, row):
        nonlocal best_value
        point = e.points[row["point_id"]]
        q = point["q"]
        aux = payloads[q.tobytes()]
        update = offset + row["model_update"]
        arrays = dict(schema_version=np.int32(1), q=q, gradient=point["gradient"],
            value=np.float32(point["value"]), raw_wd=np.float32(point["raw_wd"]),
            normalization=np.float64(normalization), update=np.int32(update),
            experiment_json=np.array(json.dumps(json_value(experiment), sort_keys=True)),
            **state_fields(q, aux))
        for name in ("fired", "resolved", "blocked", "eligible"):
            if name in aux:
                arrays[name] = aux[name]
                row[name] = int(np.count_nonzero(aux[name]))
        row["update"] = update
        row.update({f"q_{i:03d}": float(v) for i, v in enumerate(q)})
        save_npz(output / "states" / f"accepted_{update:03d}.npz", **arrays)
        save_npz(output / "final.npz", **arrays)
        if len(accepted) == 0:
            save_npz(output / "initial.npz", **arrays)
        if point["value"] < best_value:
            best_value = point["value"]
            save_npz(output / "best.npz", **arrays)
        accepted.append(update)
        write_json(output / "progress.json", dict(accepted_update=update, best_value=best_value,
                   F=e.f_count, G=e.g_count, initialization_G=1))

    if max_updates == 0:
        row = dict(model_update=0, native_iteration=0, **evaluator.describe(q0))
        on_model(evaluator, row)
        summary = evaluator.finish([row], "initial_evaluation_only", {})
    else:
        summary, _ = solve_tao(evaluator, max_updates=max_updates, on_model=on_model,
                               initial_line_search_step=initial_line_search_step)
    summary["evaluation_times"] = evaluation_times
    summary["final_update"] = accepted[-1] if accepted else offset
    write_json(output / "summary.json", summary)
    return summary
