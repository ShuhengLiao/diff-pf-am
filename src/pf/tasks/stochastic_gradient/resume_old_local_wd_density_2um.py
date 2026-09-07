"""Exact Adam continuation of the frozen 190 W -> 600/100 W WD case."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import time

import numpy as np

from src.pf.tasks.stochastic_gradient import run_local_wd_density_10step_2um as wd

base, normalized, shared, geometry = wd.base, wd.normalized, wd.shared, wd.geometry
START, FINAL = 10, 50


def evaluation_schedule(start=START, final=FINAL):
    """True requests value/gradient; the terminal state is forward only."""
    return [(u, u < final) for u in range(start, final + 1)]


def load_checkpoint(path, optimizer, expected_update, *, pending=False):
    import jax.numpy as jnp

    saved = wd.read(path)
    fields = {"q": ((12,), np.float32), "adam_mu": ((12,), np.float32),
              "adam_nu": ((12,), np.float32), "adam_count": ((), np.int32),
              "update": ((), np.int32), "loss": ((), np.float64)}
    for key, (shape, dtype) in fields.items():
        value = saved[key]
        if value.shape != shape or value.dtype != dtype:
            raise RuntimeError(f"STOP: checkpoint {key} shape/dtype mismatch")
        if key != "loss" or not pending:
            if not np.isfinite(value).all():
                raise RuntimeError(f"STOP: checkpoint {key} nonfinite")
    if int(saved["schema_version"]) != 2 or float(saved["power_scale_W"]) != 700:
        raise RuntimeError("STOP: checkpoint schema/power scale mismatch")
    if int(saved["update"]) != expected_update or int(saved["adam_count"]) != expected_update:
        raise RuntimeError("STOP: checkpoint q/count index mismatch")
    if np.any(saved["adam_nu"] < 0) or np.any((saved["q"] < 0) | (saved["q"] > 1)):
        raise RuntimeError("STOP: checkpoint moments/q invalid")
    np.testing.assert_array_equal(saved["c_equivalent_W"], saved["q"] * np.float32(700))
    q = jnp.asarray(saved["q"])
    template = optimizer.init(q)
    adam = template[0]._replace(count=jnp.asarray(saved["adam_count"]),
                               mu=jnp.asarray(saved["adam_mu"]), nu=jnp.asarray(saved["adam_nu"]))
    return q, (adam, *template[1:]), saved


def save_checkpoint(path, optimizer, q, state, update, loss):
    normalized._save_checkpoint(path, q, state, update, loss)
    restored_q, restored, saved = load_checkpoint(path, optimizer, update, pending=loss is None)
    for actual, expected in ((restored_q, q), (restored[0].mu, state[0].mu),
                             (restored[0].nu, state[0].nu), (restored[0].count, state[0].count)):
        np.testing.assert_array_equal(actual, expected)
    if loss is None:
        assert np.isnan(saved["loss"])
    else:
        assert float(saved["loss"]) == float(loss)


def restore_parity(state, old, names):
    checks = {key: np.array_equal(state[key], old[key])
              for key in ("q", "fired", "blocked", *geometry.HEALTH)}
    checks["power"] = np.allclose(state["power_W"], old["power_W"], rtol=0, atol=1e-4)
    error = float(np.max(np.abs(state["boundary"] - old["boundary"])))
    checks["boundary"] = error <= 1e-6
    for key in ("total_loss", *names):
        checks[key] = bool(np.isclose(state[key], old[key], rtol=1e-5, atol=1e-6))
    thermal = geometry.temperature_parity(state["maximum_temperature_xz"], old["maximum_temperature_xz"])
    checks["thermal"] = thermal["passed"]
    return dict(passed=all(checks.values()), checks=checks, boundary_max_abs=error, thermal=thermal)


def validate_full(path):
    a = wd.read(path)
    cells = int(np.prod(a["shape_zyx"]))
    assert int(a["schema_version"]) == 1 and str(a["schema_name"]) == "local_wd_density_retained_state"
    assert a["eta"].shape == (1, cells, 20) and a["eta"].dtype == np.float32
    assert a["maximum_temperature"].shape == (1, cells) and a["maximum_temperature"].dtype == np.float32
    assert a["power_schedules_W"].shape == (1, 134) and a["power_schedules_W"].dtype == np.float32
    assert a["labels"].shape == a["state_roles"].shape == (1,)
    assert a["boundary"].shape == (1, 101, 499)
    assert np.isfinite(a["eta"]).all() and np.isfinite(a["maximum_temperature"]).all()
    return a


def save_full(path, exp, role, label, eta, maximum, power, boundary, update, q):
    base._atomic_savez(path, schema_version=np.asarray(1, np.int32),
        schema_name=np.asarray("local_wd_density_retained_state"),
        state_roles=np.asarray([role]), labels=np.asarray([label]),
        eta=np.asarray(eta)[None], maximum_temperature=np.asarray(maximum).reshape(1, -1),
        power_schedules_W=np.asarray(power)[None], boundary=np.asarray(boundary)[None],
        candidate_q=np.asarray(q)[None], candidate_updates=np.asarray([update], np.int32),
        shape_zyx=np.asarray(exp["shape"], np.int32),
        spacing_mm=np.asarray(exp["problem"]["config"].spacing, np.float64),
        xz_index=np.asarray(exp["problem"]["xz_index"], np.int32),
        liquidus_temperature=np.asarray(exp["target"]["liquidus_temperature"]),
        colors=np.asarray(exp["target"]["colors"]))
    validate_full(path)


def csv_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def run(args):
    import jax
    import jax.numpy as jnp
    import optax
    from src.pf.tasks.stochastic_gradient import analyze_bspline_vgg_robustness_2um as metrics

    if args.output_dir.exists():
        raise FileExistsError(f"refusing existing output: {args.output_dir}")
    historical_cfg = json.loads((args.history_dir / "reports/run_config.json").read_text())
    original = json.loads((args.history_dir / "reports/summary.json").read_text())
    assert original["complete"] and original["completed_updates"] == START
    assert original["best_update"] == START
    assert historical_cfg["experiment"] == wd.SETTINGS
    scales = historical_cfg["visual_loss"]["scales"]
    optimizer = optax.adam(0.1, **wd.SETTINGS["adam"])
    q, adam, checkpoint = load_checkpoint(args.history_dir / "checkpoints/latest.npz", optimizer, START)
    old10 = wd.read(args.history_dir / "numpy/u10.npz")
    np.testing.assert_array_equal(q, old10["q"])
    np.testing.assert_array_equal(q, wd.read(args.history_dir / "numpy/update_09.npz")["next_q"])
    assert float(checkpoint["loss"]) == float(old10["total_loss"])
    target = base.reachability.load_hard_target(args.input_dir / "target.npz")
    boundary = base.reachability._soft_boundary(target["eta"], target["shape_zyx"], target["xz_index"], (0, 50, 4, 253))
    visual = wd.LocalWassersteinDensity(boundary[None], scales)
    exp, cfg = wd.experiment(args, visual.loss, True)
    cfg["visual_loss"] = visual.metadata
    cfg["optimizer"]["updates"] = FINAL
    cfg["continuation"] = dict(history=str(args.history_dir), start_update=START, final_update=FINAL,
        optimizer_state="direct exact q/mu/nu/count restore", historical_code="bb199563dcc6fd274a9a01f1f32fd4e4701f388a",
        historical_config=historical_cfg, initial_full_source=str(args.initial_full_archive))
    for u in range(START + 1):
        s = wd.read(args.history_dir / "numpy" / f"u{u:02d}.npz")
        np.testing.assert_allclose(normalized.power_from_q(s["q"], exp["basis_host"]), s["power_W"], rtol=0, atol=1e-4)
    for key in ("controller", "physics", "roi_mode", "target_melt_mask"):
        assert cfg[key] == historical_cfg[key], key
    for folder in ("reports", "numpy", "checkpoints"):
        (args.output_dir / folder).mkdir(parents=True)
    for pattern in ("u[0-9][0-9].npz", "update_[0-9][0-9].npz"):
        for path in (args.history_dir / "numpy").glob(pattern):
            shutil.copy2(path, args.output_dir / "numpy" / path.name)
    base._atomic_json(args.output_dir / "reports/run_config.json", cfg)
    rows = csv_rows(args.history_dir / "reports/states.csv")
    updates = csv_rows(args.history_dir / "reports/updates.csv")
    best_loss, best_update = float(checkpoint["loss"]), START
    summary = dict(complete=False, stage="restoring_u10", completed_updates=START,
        best_update=best_update, best_loss=best_loss, source_commit=args.source_commit,
        pf_value_gradient_calls=0, terminal_forward_calls=0, historical_updates=START)
    thermal = wd.thermal_functions(exp)
    full_thermal = jax.jit(lambda p: shared.streaming_temperature_maximum(exp["problem"]["temperature_for_process"], p, 14167))
    target["maximum_temperature_xz"] = target["maximum_temperature"].reshape(exp["shape"])[:, exp["problem"]["xz_index"]]
    fit = wd.read(args.input_dir / "fit_power.npz")["fit_power_W"]
    metric_rows = []

    def record_metrics(u, s):
        power = s["power_W"]
        metric_rows.append(dict(update=u, **metrics.independent_metrics(s, s["boundary"], target, boundary, cfg, fit),
            P_front_mean_W=float(power[:67].astype(np.float64).mean()),
            P_back_mean_W=float(power[67:].astype(np.float64).mean()),
            tail_minimum_last10_W=float(power[-10:].min()), q_zero_count=int(np.count_nonzero(s["q"] == 0)),
            power_zero_count=int(np.count_nonzero(power == 0))))
        base._atomic_csv(args.output_dir / "reports/independent_metrics.csv", metric_rows, tuple(metric_rows[0]))

    for u in range(START):
        record_metrics(u, wd.read(args.output_dir / "numpy" / f"u{u:02d}.npz"))
    old_full = wd.read(args.initial_full_archive)
    initial_index = tuple(old_full["state_roles"]).index("initial")
    s0 = wd.read(args.history_dir / "numpy/u00.npz")
    np.testing.assert_array_equal(old_full["power_schedules_W"][initial_index], s0["power_W"])
    np.testing.assert_array_equal(old_full["boundary"][initial_index], s0["boundary"])
    initial_thermal_parity = geometry.temperature_parity(
        old_full["maximum_temperature"][initial_index].reshape(exp["shape"])[:, int(s0["xz_index"])], s0["maximum_temperature_xz"])
    if not initial_thermal_parity["passed"]:
        raise RuntimeError(f"STOP: retained u0 full/slice temperature mismatch: {initial_thermal_parity}")
    summary["initial_full_temperature_parity"] = initial_thermal_parity
    save_full(args.output_dir / "numpy/morphology_u00.npz", exp, "initial", "u0",
              old_full["eta"][initial_index], old_full["maximum_temperature"][initial_index], s0["power_W"], s0["boundary"], 0, s0["q"])
    save_full(args.output_dir / "numpy/morphology_target.npz", exp, "target", "Target", target["eta"],
              target["maximum_temperature"], target["P_active"], boundary, -1, np.full(12, np.nan, np.float32))
    del old_full

    for u, need_gradient in evaluation_schedule():
        summary.update(active_update=u, updated_at_unix=time.time())
        base._atomic_json(args.output_dir / "reports/summary.json", summary)
        wd.event("state_started", update=u, need_gradient=need_gradient)
        result, seconds = base._run_compiled(exp["gradient_compiled"] if need_gradient else exp["forward_compiled"], q)
        result = jax.device_get(result)
        if need_gradient:
            (value, aux), gradient = result
            summary["pf_value_gradient_calls"] += 1
        else:
            value, aux = result
            gradient = None
            summary["terminal_forward_calls"] += 1
        state, row = wd.capture(args, exp, visual, u, q, value, aux, seconds, thermal, gradient)
        if u == START:
            base._atomic_savez(args.output_dir / "numpy/restored_u10_gradient.npz", q=np.asarray(q), gradient_q=gradient)
            parity = restore_parity(state, old10, visual.names)
            base._atomic_json(args.output_dir / "reports/restore_check.json", parity)
            if not parity["passed"]:
                raise RuntimeError(f"STOP: restored u10 primal mismatch: {parity}")
            summary["exact_optimizer_state_restored"] = True
            summary["restore_check"] = parity
        is_best = float(value) < best_loss
        if is_best:
            best_loss, best_update = float(value), u
        if u % 10 == 0 or is_best:
            maximum, thermal_seconds = base._run_compiled(full_thermal, state["power_W"])
            maximum = np.asarray(jax.device_get(maximum)).reshape(-1)
            parity = geometry.temperature_parity(maximum.reshape(exp["shape"])[:, int(state["xz_index"])], state["maximum_temperature_xz"])
            if not parity["passed"]:
                raise RuntimeError(f"STOP: full/slice temperature mismatch: {parity}")
            eta = np.asarray(aux["eta"])
            derived = shared.boundary_from_xz(eta.reshape((*exp["shape"], -1))[:, int(state["xz_index"])], (0, 50, 4, 253), 10)
            np.testing.assert_allclose(derived, state["boundary"], rtol=0, atol=1e-6)
            if u % 10 == 0:
                save_full(args.output_dir / "numpy" / f"morphology_u{u:02d}.npz", exp,
                    "final" if u == FINAL else "milestone", f"u{u}", eta, maximum, state["power_W"], state["boundary"], u, state["q"])
            if is_best or u == START:
                save_full(args.output_dir / "numpy/morphology_best.npz", exp, "best", f"Best u{best_update}",
                    eta, maximum, state["power_W"], state["boundary"], u, state["q"])
                save_checkpoint(args.output_dir / "checkpoints/best.npz", optimizer, q, adam, u, float(value))
            wd.event("full_state_saved", update=u, thermal_seconds=thermal_seconds)
        save_checkpoint(args.output_dir / "checkpoints/latest.npz", optimizer, q, adam, u, float(value))
        row.update(best_update_so_far=best_update, best_loss_so_far=best_loss)
        if u == START:
            rows[-1] = row
        else:
            rows.append(row)
        base._atomic_csv(args.output_dir / "reports/states.csv", rows, tuple(row))
        record_metrics(u, state)
        summary.update(stage="optimizing", evaluated_states=len(rows), completed_updates=u,
                       last_state=row, best_update=best_update, best_loss=best_loss)
        base._atomic_json(args.output_dir / "reports/summary.json", summary)
        wd.event("state", update=u, total=float(value), front_W=row["P_front_mean"], back_W=row["P_back_mean"], seconds=seconds)
        if need_gradient:
            before = adam[0]
            current = np.asarray(q).copy()
            raw_delta, next_adam = optimizer.update(jnp.asarray(gradient), adam, q)
            raw_next = optax.apply_updates(q, raw_delta)
            projection = normalized.projection_diagnostics(current, np.asarray(raw_next))
            next_q = jnp.clip(raw_next, 0, 1)
            for leaf in jax.tree_util.tree_leaves((next_q, raw_delta, next_adam)):
                if not np.isfinite(np.asarray(leaf)).all():
                    raise RuntimeError("STOP: nonfinite optimizer transition")
            assert int(before.count) == u and int(next_adam[0].count) == u + 1
            payload = dict(from_update=np.asarray(u, np.int32), gradient_q=np.asarray(gradient),
                adam_updates_q=np.asarray(raw_delta), delta_q=np.asarray(next_q) - current,
                q=current, next_q=np.asarray(next_q), adam_mu_before=np.asarray(before.mu),
                adam_nu_before=np.asarray(before.nu), adam_count_before=np.asarray(before.count),
                adam_mu_after=np.asarray(next_adam[0].mu), adam_nu_after=np.asarray(next_adam[0].nu),
                adam_count_after=np.asarray(next_adam[0].count))
            path = args.output_dir / "numpy" / f"update_{u:02d}.npz"
            base._atomic_savez(path, **payload)
            saved = wd.read(path)
            for key in payload:
                np.testing.assert_array_equal(saved[key], payload[key])
            update_row = normalized._update_record(u, np.asarray(gradient), projection)
            update_row["predicted_delta_loss"] = float(np.asarray(gradient, np.float64) @ (np.asarray(next_q, np.float64) - current))
            updates.append(update_row)
            base._atomic_csv(args.output_dir / "reports/updates.csv", updates, tuple(update_row))
            q, adam = next_q, next_adam
            save_checkpoint(args.output_dir / "checkpoints/latest.npz", optimizer, q, adam, u + 1, None)
        del result, aux
    assert len(rows) == 51 and len(updates) == 50 and int(adam[0].count) == 50
    assert summary["pf_value_gradient_calls"] == 40 and summary["terminal_forward_calls"] == 1
    summary.update(complete=True, software_valid=True, stage="complete", updated_at_unix=time.time())
    base._atomic_json(args.output_dir / "reports/summary.json", summary)
    wd.event("complete", best_update=best_update, best_loss=best_loss)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input-dir", "output-dir", "history-dir", "initial-full-archive"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    args = parser.parse_args()
    try:
        run(args)
    except Exception as exc:
        base._atomic_json(args.output_dir / "reports/runner_error.json", dict(error=f"{type(exc).__name__}: {exc}"))
        raise


if __name__ == "__main__":
    main()
