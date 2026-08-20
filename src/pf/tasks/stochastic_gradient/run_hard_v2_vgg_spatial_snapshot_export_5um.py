"""Export only the hard XZ fields needed to recover V2-4H figures."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.hard_v2.solver import make_hard_v2_forward
from src.pf.tasks.stochastic_gradient.run_hard_v2_backward_comparison_5um import (
    MEAN_UNDERCOOLING_K,
    POC_N_STEPS,
    Q_OCC_MAX,
    STD_UNDERCOOLING_K,
    _eta_xz,
    _hard_result_valid,
    _run_compiled,
    _write_json,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_event_time_poc_5um import (
    _hard_counts,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_real_target_vgg_induction_20step_5um import (
    EXPECTED_BANK_SHA256,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
    CAPACITY,
    TARGET_PROCESS,
    _hard_maximum_xz,
)


REQUIRED_UPDATES = (0, 20, 50, 100)


def read_complete_history(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    updates = tuple(int(row["update"]) for row in rows)
    if updates != tuple(range(101)):
        raise RuntimeError("history must contain exactly updates 0 through 100")
    if rows[-1]["gradient_norm"] or rows[-1]["gradient_runtime_seconds"]:
        raise RuntimeError("update 100 must not contain a gradient or runtime")
    return rows


def selected_updates(rows):
    eligible = [row for row in rows if float(row["melt_guard"]) == 0.0]
    best = min(eligible, key=lambda row: (float(row["image_loss"]), int(row["update"])))
    return tuple(dict.fromkeys((*REQUIRED_UPDATES[:-1], int(best["update"]), 100)))


def run(tesr_path, history_path, output_dir, *, n_steps=POC_N_STEPS):
    from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import build_poc_problem

    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    rows = read_complete_history(history_path)
    updates = selected_updates(rows)
    best_update = int(min(
        (row for row in rows if float(row["melt_guard"]) == 0.0),
        key=lambda row: (float(row["image_loss"]), int(row["update"])),
    )["update"])
    problem = build_poc_problem(tesr_path)
    if problem["bank_sha256"] != EXPECTED_BANK_SHA256:
        raise RuntimeError("candidate bank changed")
    parameters = problem["parameters"]._replace(
        mean_undercooling_K=MEAN_UNDERCOOLING_K,
        std_undercooling_K=STD_UNDERCOOLING_K,
    )
    hard_forward = make_hard_v2_forward(
        problem,
        n_steps=n_steps,
        capacity=CAPACITY,
        q_occ_max=Q_OCC_MAX,
    )

    def fixed_hard_forward(process):
        return hard_forward(process, parameters)

    compiled = jax.jit(fixed_hard_forward).lower(
        jnp.asarray(TARGET_PROCESS, dtype=jnp.float32)
    ).compile()
    processes = {
        f"update_{update}": (
            float(rows[update]["power_W"]),
            float(rows[update]["velocity_mm_per_s"]),
        )
        for update in updates
    }
    processes["target"] = TARGET_PROCESS
    arrays = {}
    states = {}
    for name, process in processes.items():
        device_result, elapsed = _run_compiled(
            compiled, jnp.asarray(process, dtype=jnp.float32)
        )
        result = jax.device_get(device_result)
        if not _hard_result_valid(result):
            raise RuntimeError(f"{name} hard forward failed software gates")
        arrays[f"eta_xz_{name}"] = np.asarray(
            _eta_xz(result["eta"], problem["shape_zyx"]), dtype=np.float32
        )
        arrays[f"maximum_temperature_xz_{name}"] = np.asarray(
            _hard_maximum_xz(result, problem["shape_zyx"]), dtype=np.float32
        )
        states[name] = {
            "process": process,
            "runtime_seconds": elapsed,
            **_hard_counts(result),
            "maximum_opportunities": int(result["maximum_crossings"]),
        }
        print({"event": "snapshot", "name": name, **states[name]}, flush=True)
    data_path = output / "vgg_spatial_induction_lr01_5um_snapshot_fields.npz"
    np.savez_compressed(data_path, **arrays)
    metadata = {
        "complete": True,
        "n_steps": int(n_steps),
        "updates": updates,
        "best_update": best_update,
        "target_process": TARGET_PROCESS,
        "shape_zyx": problem["shape_zyx"],
        "xz_index": int(problem["xz_index"]),
        "liquidus_temperature_K": float(
            problem["config"].nucleation.liquidus_temperature
        ),
        "num_orientations": int(problem["config"].num_orientations),
        "states": states,
        "data": data_path,
        "wall_seconds": sum(state["runtime_seconds"] for state in states.values()),
    }
    _write_json(output / "vgg_spatial_induction_lr01_5um_snapshot_export.json", metadata)
    return metadata


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tesr", required=True)
    parser.add_argument("--history", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--n-steps", type=int, default=POC_N_STEPS)
    return parser.parse_args()


def main():
    arguments = _parse_args()
    run(
        arguments.tesr,
        arguments.history,
        arguments.output_dir,
        n_steps=arguments.n_steps,
    )


if __name__ == "__main__":
    main()
