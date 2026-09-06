"""One fixed B or C objective, ten Adam updates, one terminal PF forward."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from src.pf.tasks.stochastic_gradient import dists_abc_gradient_common as common


def validate_state(state, *, full=False, expected_shape=(50, 100, 260)):
    if str(state.get("schema_name")) != "dists_abc_training_state" or int(state.get("schema_version", -1)) != 1:
        raise ValueError("training state schema mismatch")
    if str(state.get("state_role")) != "training_candidate" or str(state.get("group")) not in ("B", "C"):
        raise ValueError("training state role/group mismatch")
    group = str(state["group"])
    if int(state["multiplier"]) != common.GROUPS[group] or int(state["update"]) not in range(11):
        raise ValueError("training multiplier/update mismatch")
    shape = tuple(state["shape_zyx"])
    if shape != expected_shape:
        raise ValueError("training state grid mismatch")
    fields = {"schema_version": ((), np.int32), "update": ((), np.int32), "multiplier": ((), np.int32),
              "q": ((12,), np.float32), "power_W": ((134,), np.float32),
              "boundary": ((101, 499), np.float32), "maximum_temperature_xz": ((shape[0], shape[2]), np.float32),
              "shape_zyx": ((3,), np.int32), "xz_index": ((), np.int32), "spacing_mm": ((3,), np.float64),
              "fired": ((4155,), np.bool_), "blocked": ((4155,), np.bool_),
              "finite": ((), np.bool_), "maximum_opportunities": ((), np.int32),
              **{k: ((), np.int32) for k in common.offline.HEALTH[1:]}, "total_loss": ((), np.float32)}
    if full:
        fields.update(eta=((int(np.prod(shape)), 20), np.float32),
                      maximum_temperature=((int(np.prod(shape)),), np.float32),
                      colors=((20, 3), np.float32), liquidus_temperature=((), np.float64))
    for key, (size, dtype) in fields.items():
        a = np.asarray(state[key])
        if a.shape != size or a.dtype != dtype or not np.isfinite(a).all():
            raise ValueError(f"invalid training state field {key}: {a.shape}/{a.dtype}")
    if not bool(state["finite"]) or any(int(state[k]) for k in common.offline.HEALTH[1:]):
        raise ValueError("training physical health failed")
    if not (0 <= int(state["xz_index"]) < shape[1]) or np.any(state["q"] < 0) or np.any(state["q"] > 1):
        raise ValueError("invalid q/index bounds")
    if full and not np.array_equal(state["maximum_temperature"].reshape(shape)[:, int(state["xz_index"])], state["maximum_temperature_xz"]):
        raise ValueError("full and XZ temperature association differs")


def save_state(path, state, *, full=False, expected_shape=(50, 100, 260)):
    validate_state(state, full=full, expected_shape=expected_shape)
    common.write_new_arrays(path, state)
    recovered = common.geometry.read_arrays(path)
    validate_state(recovered, full=full, expected_shape=expected_shape)
    if full and expected_shape == (50, 100, 260):
        from src.pf.tasks.stochastic_gradient.run_bspline_dists_region_vgg_10step_2um import boundary_from_xz
        eta_xz = recovered["eta"].reshape((*expected_shape, 20))[:, int(recovered["xz_index"])]
        image = boundary_from_xz(eta_xz, (0, 50, 4, 253), 10.)
        if np.max(np.abs(image - recovered["boundary"])) > common.SCORE_ATOL:
            raise RuntimeError("retained eta does not reproduce its actual boundary")


def run(args, output, summary):
    import jax
    import jax.numpy as jnp
    import optax
    from src.pf.tasks.stochastic_gradient.run_bspline_dists_region_vgg_10step_2um import streaming_temperature_maximum
    from src.pf.tasks.stochastic_gradient import run_normalized_bspline_roi_design_50step_2um as normalized

    group = "B" if args.multiplier == 2 else "C"
    common.require_gpu(0 if group == "B" else 1)
    shared_dir = Path(args.common_dir)
    shared_summary = common.read_json(shared_dir / "reports/summary.json")
    if not shared_summary["complete"] or not shared_summary["A_q_check"]["passed"]:
        raise RuntimeError("common T/S and historical A checks have not passed")
    if shared_summary["source_commit"] != args.source_commit:
        raise RuntimeError("common diagnostic and runner source commits differ")
    shared = common.geometry.read_arrays(shared_dir / "numpy/u0_gradients.npz")
    cfg, a_cfg, historical_u0, _, target_boundary = common.load_inputs(args)
    visual = common.load_visual(target_boundary, output, args.multiplier, 2)
    for key in ("alpha", "beta"):
        if not np.array_equal(getattr(visual.model, key).detach().numpy(), shared[key]):
            raise RuntimeError("common diagnostic and training weights differ")
    if {k: visual.metadata[k] for k in a_cfg["visual_loss"]} != a_cfg["visual_loss"]:
        raise RuntimeError("training backbone/observation differs from historical A")
    if any(os.environ.get(k) != "2" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")):
        raise RuntimeError("formal BLAS thread budget must be 2")
    summary.update(status="compiling", group=group, multiplier=args.multiplier, common_dir=str(shared_dir),
                   torch_threads=visual.torch.get_num_threads(), visual_loss=visual.metadata)
    common.io.write_json(output / "reports/summary.json", summary)
    experiment, rebuilt = common.build_experiment(args, cfg, visual.loss, True)
    if not np.array_equal(np.asarray(experiment["basis_device"]), shared["basis"]):
        raise RuntimeError("common and formal bases differ")
    basis = experiment["basis_device"]
    q = jnp.asarray(shared["q0"])
    if not np.array_equal(np.asarray(q), historical_u0["q"]):
        raise RuntimeError("formal q0 differs from historical A")
    optimizer = optax.adam(.01, b1=.9, b2=.999, eps=1e-8)
    optimizer_state = optimizer.init(q)
    if int(optimizer_state[0].count) or np.any(optimizer_state[0].mu) or np.any(optimizer_state[0].nu):
        raise RuntimeError("Adam moments must start at zero")
    config = {**rebuilt, "source_commit": args.source_commit, "scientific_source_commit": common.SCIENTIFIC_COMMIT,
              "group": group, "structure_multiplier": args.multiplier, "visual_loss": visual.metadata,
              "loss": {**rebuilt["loss"], "formula": visual.metadata["formula"]},
              "optimizer": {**rebuilt["optimizer"], "updates": 10, "learning_rate_q": .01},
              "historical_A": str(args.a_run), "common_diagnostic": str(shared_dir)}
    common.io.write_json(output / "reports/run_config.json", config)
    temperature = experiment["problem"]["temperature_for_process"]
    began = time.perf_counter()
    thermal = jax.jit(lambda p: streaming_temperature_maximum(temperature, p, cfg["physics"]["n_steps"]).reshape(-1)).lower(700 * (basis @ q)).compile()
    summary.update(status="running", configuration=config, compilation=experiment["timing"],
                   thermal_compile_seconds=time.perf_counter() - began,
                   counts={"value_gradient_attempts": 0, "value_gradient_completed": 0,
                           "terminal_forward_attempts": 0, "terminal_forward_completed": 0,
                           "thermal_completed": 0, "extra_pf_forward": 0})
    shape, index = experiment["shape"], int(experiment["problem"]["xz_index"])
    rows, updates, retained = [], [], {}
    best_loss, best_update = float("inf"), None
    started_all = time.perf_counter()

    def persist():
        summary["updated_at_unix"] = time.time()
        common.io.write_json(output / "reports/summary.json", summary)

    def evaluate(update, current_q, need_gradient):
        nonlocal best_loss, best_update
        kind = "value_gradient" if need_gradient else "terminal_forward"
        summary.update(status=kind, active_update=update)
        summary["counts"][f"{kind}_attempts"] += 1
        persist()
        executable = experiment["gradient_compiled"] if need_gradient else experiment["forward_compiled"]
        began = time.perf_counter()
        result = executable(current_q)
        jax.block_until_ready(result)
        elapsed = time.perf_counter() - began
        if need_gradient:
            (value, aux), gradient = result
        else:
            (value, aux), gradient = result, None
        value, aux = jax.device_get(value), jax.device_get(aux)
        gradient_host = None if gradient is None else np.asarray(jax.device_get(gradient))
        summary["counts"][f"{kind}_completed"] += 1
        q_host = np.asarray(jax.device_get(current_q))
        health = {k: bool(aux[k]) if k == "finite" else int(aux[k]) for k in common.offline.HEALTH}
        if not health["finite"] or any(health[k] for k in common.offline.HEALTH[1:]) or not np.isfinite(value) or (gradient_host is not None and (gradient_host.shape != (12,) or gradient_host.dtype != np.float32 or not np.isfinite(gradient_host).all())):
            common.write_new_arrays(output / f"numpy/failed_u{update:02d}.npz", {"q": q_host, "eta": aux["eta"],
                                     "boundary": aux["rectangular_boundary"], "value": value,
                                     "gradient_q": np.empty(0, np.float32) if gradient_host is None else gradient_host,
                                     **{k: np.asarray(aux[k]) for k in common.offline.HEALTH}})
            raise RuntimeError(f"physical state or gradient failed at u{update}")
        summary.update(status="thermal", last_evaluation_seconds=elapsed)
        persist()
        began = time.perf_counter()
        maximum = np.asarray(thermal(jnp.asarray(aux["power_W"])))
        thermal_seconds = time.perf_counter() - began
        summary["counts"]["thermal_completed"] += 1
        state = {"schema_name": np.asarray("dists_abc_training_state"), "schema_version": np.asarray(1, np.int32),
                 "state_role": np.asarray("training_candidate"), "group": np.asarray(group),
                 "multiplier": np.asarray(args.multiplier, np.int32), "update": np.asarray(update, np.int32),
                 "shape_zyx": np.asarray(shape, np.int32), "xz_index": np.asarray(index, np.int32),
                 "spacing_mm": historical_u0["spacing_mm"], "q": q_host, "power_W": np.asarray(aux["power_W"]),
                 "boundary": np.asarray(aux["rectangular_boundary"]), "maximum_temperature_xz": maximum.reshape(shape)[:, index],
                 "total_loss": np.asarray(value), **{k: np.asarray(aux[k]) for k in visual.names},
                 "fired": np.asarray(aux["fired"]), "blocked": np.asarray(aux["blocked"]),
                 "maximum_opportunities": np.asarray(aux["maximum_opportunities"]),
                 **{k: np.asarray(aux[k]) for k in common.offline.HEALTH},
                 "source_commit": np.asarray(args.source_commit), "target_archive": np.asarray(cfg["target"]["path"]),
                 "input_sources_json": np.asarray(json.dumps(config, sort_keys=True)),
                 "eta_source": np.asarray("actual training forward auxiliary, no replay")}
        save_state(output / f"numpy/u{update:02d}.npz", state)
        if update in (0, 1, 10) or float(value) < best_loss:
            full = {**state, "eta": np.asarray(aux["eta"]), "maximum_temperature": maximum,
                    "colors": np.asarray(experiment["target"]["colors"]),
                    "liquidus_temperature": np.asarray(experiment["target"]["liquidus_temperature"], np.float64)}
            path = output / f"numpy/full_u{update:02d}.npz"
            save_state(path, full, full=True)
            retained[update] = str(path)
        if float(value) < best_loss:
            best_loss, best_update = float(value), update
        row = {"update": update, "group": group, "total_loss": float(value),
               **{k: float(aux[k]) for k in visual.names}, **health,
               "fired": int(np.count_nonzero(state["fired"])), "blocked": int(np.count_nonzero(state["blocked"])),
               "maximum_opportunities": int(state["maximum_opportunities"]),
               "evaluation_seconds": elapsed, "thermal_seconds": thermal_seconds,
               "gradient_available": need_gradient, **common.offline.memory_record(64)}
        row.update({f"q_{i + 1:02d}": float(v) for i, v in enumerate(q_host)})
        row.update({f"P_bin_{i + 1:03d}_W": float(v) for i, v in enumerate(state["power_W"])})
        rows.append(row)
        common.io.write_csv(output / "reports/states.csv", rows)
        if update == 0:
            common.write_new_arrays(output / "numpy/u0_direct_gradient.npz",
                                     {"gradient_q": gradient_host, "q0": q_host, "power_W": state["power_W"],
                                      "group": np.asarray(group), "source_commit": np.asarray(args.source_commit)})
            check = common.q_check(shared[f"q_gradient_{group}"], gradient_host)
            check["reference"] = "this runner's actual u0 value-and-gradient output"
            parity = {"q0": np.array_equal(q_host, shared["q0"]),
                      "power": bool(np.allclose(state["power_W"], shared["power0_W"], rtol=0, atol=1e-4)),
                      "boundary": float(np.max(np.abs(state["boundary"] - shared["boundary"]))) <= common.SCORE_ATOL,
                      "fired": np.array_equal(state["fired"], historical_u0["fired"]),
                      "blocked": np.array_equal(state["blocked"], historical_u0["blocked"]),
                      "temperature": common.geometry.temperature_parity(state["maximum_temperature_xz"], historical_u0["maximum_temperature_xz"])["passed"]}
            cpu_scores = common.read_json(shared_dir.parent / "cpu/reports/summary.json")["scores"]
            parity["score"] = abs(float(value) - cpu_scores[f"total_{group}"]) <= common.SCORE_ATOL
            passed = check["passed"] and all(parity.values())
            own = {"status": "passed" if passed else "failed", "passed": passed, "q_check": check,
                   "physical_parity": parity, "group": group, "source_commit": args.source_commit}
            common.io.write_json(output / "reports/u0_check.json", own)
            summary["u0_check"] = own
            persist()
            if not passed:
                raise RuntimeError(f"{group} u0 direct/synthesized gradient or physical parity failed")
        summary.update(evaluated_states=len(rows), best_update=best_update, best_loss=best_loss,
                       last_state=row, retained_full_states=retained, elapsed_seconds=time.perf_counter() - started_all)
        persist()
        print(f"{group} u{update:02d}: loss={float(value):.10f}, evaluation={elapsed:.1f}s, best=u{best_update}", flush=True)
        return gradient

    def advance(update, current_q, gradient):
        nonlocal optimizer_state
        if update == 0:
            summary["status"] = "waiting_for_peer_u0"
            persist()
            peer = common.wait_for_peer(args.peer_dir)
            summary["peer_u0_status"] = peer
            print(f"{group} u0 passed; peer={peer}; using retained u0 gradient for Adam step 1", flush=True)
        next_q, next_state, values = common.adam_step(current_q, gradient, optimizer_state, optimizer, basis)
        values.update(schema_version=np.asarray(1, np.int32), from_update=np.asarray(update, np.int32),
                      group=np.asarray(group), q_before=np.asarray(current_q), source_commit=np.asarray(args.source_commit))
        common.write_new_arrays(output / f"numpy/update_{update:02d}.npz", values)
        optimizer_state = next_state
        # Unique per-update checkpoints preserve state associations and both moment dtypes.
        normalized._save_checkpoint(output / f"checkpoints/u{update + 1:02d}.npz", next_q, optimizer_state, update + 1, None)
        checkpoint = common.geometry.read_arrays(output / f"checkpoints/u{update + 1:02d}.npz")
        for key, expected in (("q", values["next_q"]), ("adam_mu", values["adam_mu"]),
                              ("adam_nu", values["adam_nu"]), ("adam_count", values["adam_count"])):
            if checkpoint[key].dtype != expected.dtype or not np.array_equal(checkpoint[key], expected):
                raise RuntimeError(f"checkpoint state association failed: {key}")
        updates.append({"from_update": update, "group": group,
                        "gradient_q_L2": float(np.linalg.norm(values["gradient_q"].astype(np.float64))),
                        "actual_delta_q_L2": float(np.linalg.norm(values["delta_q"].astype(np.float64))),
                        "actual_delta_P_L2_W": float(np.linalg.norm(values["delta_P_W"].astype(np.float64))),
                        "projection_hit_count": int(np.count_nonzero(values["projection_correction_q"])),
                        "adam_count": int(values["adam_count"])})
        common.io.write_csv(output / "reports/updates.csv", updates)
        summary.update(completed_updates=len(updates), status="running")
        persist()
        return next_q

    common.execute_ten_steps(evaluate, advance, q)
    if len(rows) != 11 or len(updates) != 10 or summary["counts"]["value_gradient_completed"] != 10 or summary["counts"]["terminal_forward_completed"] != 1:
        raise RuntimeError("formal evaluation budget differs from ten gradients plus one terminal forward")
    roles = {"u0": retained[0], "u1": retained[1], "Best": retained[best_update], "u10": retained[10], "Target": cfg["target"]["path"]}
    summary.update(complete=True, status="complete", morphology_roles=roles, elapsed_seconds=time.perf_counter() - started_all)
    persist()
    print(f"{group} completed: ten updates and u10 terminal forward; no extra PF", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ab-root", "a-run", "fit-archive", "target-boundary", "common-dir", "output-dir", "peer-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--multiplier", type=int, choices=(2, 3), required=True)
    parser.add_argument("--source-commit", required=True)
    args = parser.parse_args()
    output = common.offline.prepare_output(args.output_dir)
    summary = {"complete": False, "status": "building", "source_commit": args.source_commit,
               "group": "B" if args.multiplier == 2 else "C", "evaluated_states": 0, "completed_updates": 0}
    try:
        with common.memory_monitor(output, common.GPU_UUIDS[0 if args.multiplier == 2 else 1]):
            run(args, output, summary)
    except Exception as error:
        common.offline.record_failure(output, summary, error)
        if not (output / "reports/u0_check.json").exists():
            common.io.write_json(output / "reports/u0_check.json", {"status": "failed", "passed": False, "error": str(error)})
        raise


if __name__ == "__main__":
    main()
