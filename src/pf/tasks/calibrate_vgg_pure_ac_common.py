"""Shared runner for paired pure-AC VGG calibration experiments."""

import argparse
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from src.pf.calibration import ambbench_case0, vgg_bridge
from src.pf.calibration.pure_ac_vgg import (
    BOUNDARY_BETA,
    BOUNDARY_RENDERER,
    HARD_BOUNDARY_DEFINITION,
    KAPPA_G_REF,
    M_G_REF,
    OOB_WEIGHT,
    PURE_AC_TOTAL_TIME,
    RAW_SCALE_MAX,
    RAW_SCALE_MIN,
    SOFT_BOUNDARY_DEFINITION,
    SOLID_MASK_TAU,
    align_boundary,
    boundary_native_shape,
    evaluate_state,
    ever_melted_mask,
    initial_q,
    make_objective,
    parameters_from_q,
    reference_state_and_loss,
    time_step_for_n_steps,
)


def parse_args(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--preflight-report", required=True)
    parser.add_argument("--n-iters", type=int, default=200)
    parser.add_argument("--n-steps", type=int, default=10000)
    parser.add_argument("--chunk", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument(
        "--vgg-device", choices=("cpu", "cuda", "mps", "auto"), default="cuda"
    )
    parser.add_argument("--history-flush-interval", type=int, default=10)
    return parser.parse_args()


def _prepare_output(out_dir):
    out_dir = Path(out_dir)
    live_log = out_dir / "logs" / "run.log"
    if out_dir.exists():
        existing = [
            path
            for path in out_dir.rglob("*")
            if path.is_file() and path != live_log
        ]
        if existing:
            raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    directories = {
        name: out_dir / name
        for name in ("logs", "reports", "numpy", "vtk", "figures")
    }
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)
    return out_dir, directories


def _host_parameters(q, *, parameterization, config, lg_ref):
    values = parameters_from_q(
        jnp.asarray(q),
        parameterization=parameterization,
        config=config,
        lg_ref=lg_ref,
    )
    return {key: float(np.asarray(value)) for key, value in values.items()}


def _constraint_violations(values):
    return {
        "lg_below_4dx": max(4.0 - values["lg_over_dx"], 0.0),
        "lg_above_8dx": max(values["lg_over_dx"] - 8.0, 0.0),
        "sigma_below_0p7": max(0.7 - values["sigma_scale"], 0.0),
        "sigma_above_1p5": max(values["sigma_scale"] - 1.5, 0.0),
    }


def _row(iteration, q, total_loss, aux, gradient, elapsed, parameterization):
    values = {key: float(np.asarray(value)) for key, value in aux.items()}
    gradient_host = np.asarray(gradient, dtype=np.float64)
    row = {
        "iteration": int(iteration),
        "q": np.asarray(q, dtype=np.float64).tolist(),
        "parameterization": parameterization,
        "total_loss": float(np.asarray(total_loss)),
        "vgg_loss": values["vgg_loss"],
        "normalized_vgg_loss": values["normalized_vgg_loss"],
        "oob_loss": values["oob_loss"],
        "m_g": values["m_g"],
        "kappa_g": values["kappa_g"],
        "L0_eff": values["L0_eff"],
        "m_g_scale": values["m_g_scale"],
        "kappa_g_scale": values["kappa_g_scale"],
        "lg": values["lg"],
        "lg_over_dx": values["lg_over_dx"],
        "lg_scale": values["lg_scale"],
        "sigma_scale": values["sigma_scale"],
        "kappa_over_m": values["kappa_g"] / values["m_g"],
        "kappa_times_m": values["kappa_g"] * values["m_g"],
        "soft_boundary_density": values["soft_boundary_density"],
        "gradient_q": gradient_host.tolist(),
        "gradient_q_norm": float(np.linalg.norm(gradient_host)),
        "elapsed_seconds": float(elapsed),
        "constraint_violations": _constraint_violations(values),
    }
    return row


def _write_history(path, rows):
    path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


def _hard_boundary_metrics(arrays):
    valid = np.asarray(arrays["roi_mask"], dtype=bool)
    predicted = np.asarray(arrays["hard_roi"]) > 0.5
    target = np.asarray(arrays["experimental_roi"]) > 0.5
    true_positive = int(np.count_nonzero(predicted & target & valid))
    false_positive = int(np.count_nonzero(predicted & ~target & valid))
    false_negative = int(np.count_nonzero(~predicted & target & valid))
    predicted_positive = true_positive + false_positive
    target_positive = true_positive + false_negative
    precision = true_positive / predicted_positive if predicted_positive else 0.0
    recall = true_positive / target_positive if target_positive else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    valid_count = int(np.count_nonzero(valid))
    return {
        "true_positive_pixels": true_positive,
        "false_positive_pixels": false_positive,
        "false_negative_pixels": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "boundary_density": predicted_positive / valid_count if valid_count else 0.0,
        "valid_roi_pixels": valid_count,
        "gate": False,
    }


def _state_arrays(state, *, config, ever_melted, colors, target):
    eta = np.asarray(jax.device_get(state["eta"]), dtype=np.float32)
    temperature = np.asarray(
        jax.device_get(state["temperature"]), dtype=np.float32
    )
    q = np.sum(eta**2, axis=1, dtype=np.float32)
    orientation = np.argmax(eta, axis=1).astype(np.uint8)
    orientation_solid = np.where(q >= 0.5, orientation + 1, 0).astype(np.uint8)
    grid_shape = tuple(config.grid_shape)
    expected_boundary_shape = boundary_native_shape(config)
    if tuple(state["soft_boundary"].shape) != expected_boundary_shape:
        raise ValueError(
            f"soft boundary shape {state['soft_boundary'].shape} does not match "
            f"edge-centered shape {expected_boundary_shape}"
        )
    if tuple(state["hard_boundary"].shape) != expected_boundary_shape:
        raise ValueError(
            f"hard boundary shape {state['hard_boundary'].shape} does not match "
            f"edge-centered shape {expected_boundary_shape}"
        )
    return {
        "q_zyx": q.reshape(grid_shape),
        "orientation_ids_zyx": orientation.reshape(grid_shape),
        "orientation_solid_ids_zyx": orientation_solid.reshape(grid_shape),
        "temperature_zyx": temperature.reshape(grid_shape),
        "ever_melted_zyx": np.asarray(
            jax.device_get(ever_melted), dtype=bool
        ).reshape(grid_shape),
        "soft_boundary": np.asarray(
            jax.device_get(state["soft_boundary"]), dtype=np.float32
        ),
        "hard_boundary": np.asarray(
            jax.device_get(state["hard_boundary"]), dtype=np.float32
        ),
        "soft_roi": np.asarray(jax.device_get(state["soft_roi"]), dtype=np.float32),
        "hard_roi": np.asarray(jax.device_get(state["hard_roi"]), dtype=np.float32),
        "experimental_roi": np.asarray(target["real_roi_np"], dtype=np.float32),
        "roi_mask": np.asarray(target["mask_roi_np"], dtype=bool),
        "ipf_z_colors": np.asarray(colors, dtype=np.float32),
        "boundary_renderer": np.asarray(BOUNDARY_RENDERER),
        "boundary_native_shape": np.asarray(expected_boundary_shape, dtype=np.int32),
        "boundary_beta": np.asarray(BOUNDARY_BETA, dtype=np.float32),
        "soft_boundary_definition": np.asarray(SOFT_BOUNDARY_DEFINITION),
        "hard_boundary_definition": np.asarray(HARD_BOUNDARY_DEFINITION),
        "image_st": np.asarray(False),
        "center_slice_axis": np.asarray("x"),
        "center_slice_index": np.asarray(config.grid_shape[2] // 2, dtype=np.int32),
        "eta": eta,
    }


def _save_state(numpy_dir, name, state, arrays, q, values, vgg_components):
    eta_path = numpy_dir / f"{name}_eta.npy"
    np.save(eta_path, arrays["eta"])
    summary_path = numpy_dir / f"{name}_state_summary.npz"
    np.savez_compressed(
        summary_path,
        q=np.asarray(q, dtype=np.float32),
        m_g=np.asarray(values["m_g"]),
        kappa_g=np.asarray(values["kappa_g"]),
        L0_eff=np.asarray(values["L0_eff"]),
        lg=np.asarray(values["lg"]),
        lg_over_dx=np.asarray(values["lg_over_dx"]),
        sigma_scale=np.asarray(values["sigma_scale"]),
        vgg_loss=np.asarray(vgg_components["loss"]),
        vgg_style_loss=np.asarray(vgg_components["style_loss"]),
        vgg_content_loss=np.asarray(vgg_components["content_loss"]),
        **{key: value for key, value in arrays.items() if key != "eta"},
    )
    return eta_path, summary_path


def _save_compact_state(numpy_dir, name, arrays, q, values, vgg_components):
    path = numpy_dir / f"{name}_state_summary.npz"
    np.savez_compressed(
        path,
        q=np.asarray(q, dtype=np.float32),
        m_g=np.asarray(values["m_g"]),
        kappa_g=np.asarray(values["kappa_g"]),
        L0_eff=np.asarray(values["L0_eff"]),
        lg=np.asarray(values["lg"]),
        lg_over_dx=np.asarray(values["lg_over_dx"]),
        sigma_scale=np.asarray(values["sigma_scale"]),
        vgg_loss=np.asarray(vgg_components["loss"]),
        vgg_style_loss=np.asarray(vgg_components["style_loss"]),
        vgg_content_loss=np.asarray(vgg_components["content_loss"]),
        **{key: value for key, value in arrays.items() if key != "eta"},
    )
    return path


def _save_vtu(path, problem, arrays, values):
    mesh = problem["poly"].mesh.copy(deep=True).cast_to_unstructured_grid()
    mesh.cell_data.clear()
    mesh.field_data.clear()
    flat_orientation = arrays["orientation_ids_zyx"].reshape(-1)
    flat_solid_orientation = arrays["orientation_solid_ids_zyx"].reshape(-1)
    flat_q = arrays["q_zyx"].reshape(-1)
    colors = arrays["ipf_z_colors"]
    rgb = (np.clip(colors[flat_orientation], 0.0, 1.0) * 255).astype(np.uint8)
    rgb[flat_q < 0.5] = 0
    mesh.cell_data["orientation_id"] = flat_solid_orientation
    mesh.cell_data["dominant_orientation_id"] = (flat_orientation + 1).astype(
        np.uint8
    )
    mesh.cell_data["solid_fraction_q"] = flat_q.astype(np.float32)
    mesh.cell_data["temperature_K"] = arrays["temperature_zyx"].reshape(-1)
    mesh.cell_data["ever_melted"] = arrays["ever_melted_zyx"].reshape(-1).astype(
        np.uint8
    )
    mesh.cell_data["ipf_z"] = rgb
    for key in ("m_g", "kappa_g", "L0_eff", "lg", "lg_over_dx", "sigma_scale"):
        mesh.field_data[key] = np.asarray([values[key]], dtype=np.float64)
    mesh.save(path, binary=True)


def _evaluate_and_package(
    functions,
    q,
    *,
    parameterization,
    lg_ref,
    vgg_bridge_module,
    target,
    ever_melted,
    colors,
):
    state = evaluate_state(functions, q, vgg_bridge_module, target)
    arrays = _state_arrays(
        state,
        config=functions["config"],
        ever_melted=ever_melted,
        colors=colors,
        target=target,
    )
    values = _host_parameters(
        q,
        parameterization=parameterization,
        config=functions["config"],
        lg_ref=lg_ref,
    )
    components = vgg_bridge_module.loss_components_np(arrays["soft_boundary"])
    return state, arrays, values, components


def run(namespace, *, parameterization):
    if parameterization not in ("raw", "lg_sigma"):
        raise ValueError(f"unknown parameterization {parameterization!r}")
    if namespace.n_iters <= 0 or namespace.lr <= 0.0:
        raise ValueError("n_iters and lr must be positive")
    out_dir, directories = _prepare_output(namespace.out_dir)
    preflight_path = Path(namespace.preflight_report)
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    if not preflight.get("complete"):
        raise RuntimeError("preflight report is not complete")
    if int(preflight["n_steps"]) != namespace.n_steps:
        raise ValueError("preflight n_steps does not match calibration n_steps")
    if int(preflight["chunk"]) != namespace.chunk:
        raise ValueError("preflight chunk does not match calibration chunk")
    expected_dt = time_step_for_n_steps(namespace.n_steps)
    if not np.isclose(float(preflight["dt"]), expected_dt, rtol=0.0, atol=1e-15):
        raise ValueError("preflight dt does not match fixed-total-time grid")
    if not np.isclose(
        float(preflight["total_time"]),
        PURE_AC_TOTAL_TIME,
        rtol=0.0,
        atol=1e-15,
    ):
        raise ValueError("preflight total_time does not match pure-AC contract")
    expected_shape = [201, 201]
    if preflight.get("boundary_renderer") != BOUNDARY_RENDERER:
        raise ValueError("preflight did not use the required edge-centered renderer")
    if preflight.get("boundary_native_shape") != expected_shape:
        raise ValueError(
            "preflight boundary native shape does not match edge-centered (201, 201)"
        )
    if preflight.get("soft_boundary_definition") != SOFT_BOUNDARY_DEFINITION:
        raise ValueError("preflight soft-boundary definition does not match")
    if preflight.get("hard_boundary_definition") != HARD_BOUNDARY_DEFINITION:
        raise ValueError("preflight hard-boundary definition does not match")
    if preflight.get("image_st") is not False:
        raise ValueError("preflight image-ST contract does not match")
    lg_ref = float(preflight["width_measurement"]["coordinate_lg"])

    vgg_bridge.configure(
        device=namespace.vgg_device,
        style_layers=("conv2_1", "conv3_1"),
        content_layers=("conv5_2",),
        style_weight=1.0,
        content_weight=0.05,
        use_feature_mask=True,
    )
    target = vgg_bridge.target_metadata()
    problem = ambbench_case0.build_case0_problem(
        n_steps=namespace.n_steps,
        chunk=namespace.chunk,
        dt=expected_dt,
        total_time=PURE_AC_TOTAL_TIME,
    )
    config = problem["config"]._replace(anisotropy_epsilon=0.0)
    started = time.time()
    reference = reference_state_and_loss(
        problem,
        vgg_bridge,
        n_steps=namespace.n_steps,
        chunk=namespace.chunk,
    )
    reference_vgg_loss = float(reference["vgg_loss"])
    preflight_reference = float(preflight["reference_vgg_loss"])
    reference_relative_difference = abs(reference_vgg_loss - preflight_reference) / max(
        abs(preflight_reference), 1e-12
    )
    if reference_relative_difference > 1e-5:
        raise RuntimeError(
            "baseline VGG loss differs from preflight by "
            f"{reference_relative_difference:.3e}"
        )

    functions = make_objective(
        problem,
        vgg_bridge,
        parameterization=parameterization,
        lg_ref=lg_ref,
        reference_vgg_loss=reference_vgg_loss,
        n_steps=namespace.n_steps,
        chunk=namespace.chunk,
    )
    objective_and_grad = jax.jit(
        jax.value_and_grad(functions["objective_with_aux"], has_aux=True)
    )
    q = initial_q(
        parameterization, config=config, lg_ref=lg_ref, dtype=jnp.float32
    )
    optimizer = optax.adam(namespace.lr)
    optimizer_state = optimizer.init(q)
    rows = []
    best_total = {"loss": float("inf"), "iteration": None, "q": None}
    best_vgg = {"loss": float("inf"), "iteration": None, "q": None}
    aborted_reason = None
    offending_proposal = None
    history_path = directories["reports"] / "history.json"

    for iteration in range(namespace.n_iters):
        (total_loss, aux), gradient = objective_and_grad(q)
        jax.block_until_ready((total_loss, aux, gradient))
        row = _row(
            iteration,
            q,
            total_loss,
            aux,
            gradient,
            time.time() - started,
            parameterization,
        )
        rows.append(row)
        print(json.dumps(row), flush=True)
        finite = np.isfinite(row["total_loss"]) and np.all(
            np.isfinite(np.asarray(row["gradient_q"]))
        )
        if not finite:
            aborted_reason = "nonfinite_loss_or_gradient"
            break
        if row["total_loss"] < best_total["loss"]:
            best_total = {
                "loss": row["total_loss"],
                "iteration": iteration,
                "q": np.asarray(q).copy(),
            }
        if row["normalized_vgg_loss"] < best_vgg["loss"]:
            best_vgg = {
                "loss": row["normalized_vgg_loss"],
                "iteration": iteration,
                "q": np.asarray(q).copy(),
            }
        updates, optimizer_state = optimizer.update(gradient, optimizer_state, q)
        proposal = optax.apply_updates(q, updates)
        if parameterization == "raw":
            proposal_scales = np.exp(np.asarray(proposal, dtype=np.float64))
            if np.any(proposal_scales < RAW_SCALE_MIN) or np.any(
                proposal_scales > RAW_SCALE_MAX
            ):
                offending_proposal = {
                    "q": np.asarray(proposal, dtype=np.float64).tolist(),
                    "scales": proposal_scales.tolist(),
                    "after_iteration": iteration,
                }
                aborted_reason = "raw_scale_safety_domain_exceeded"
                break
        q = proposal
        if (
            (iteration + 1) % namespace.history_flush_interval == 0
            or iteration + 1 == namespace.n_iters
        ):
            _write_history(history_path, rows)

    if aborted_reason is None:
        (total_loss, aux), gradient = objective_and_grad(q)
        jax.block_until_ready((total_loss, aux, gradient))
        final_row = _row(
            namespace.n_iters,
            q,
            total_loss,
            aux,
            gradient,
            time.time() - started,
            parameterization,
        )
        rows.append(final_row)
        print(json.dumps(final_row), flush=True)
        if not (
            np.isfinite(final_row["total_loss"])
            and np.all(np.isfinite(np.asarray(final_row["gradient_q"])))
        ):
            aborted_reason = "nonfinite_final_loss_or_gradient"
        else:
            if final_row["total_loss"] < best_total["loss"]:
                best_total = {
                    "loss": final_row["total_loss"],
                    "iteration": namespace.n_iters,
                    "q": np.asarray(q).copy(),
                }
            if final_row["normalized_vgg_loss"] < best_vgg["loss"]:
                best_vgg = {
                    "loss": final_row["normalized_vgg_loss"],
                    "iteration": namespace.n_iters,
                    "q": np.asarray(q).copy(),
                }
    _write_history(history_path, rows)
    if best_total["q"] is None:
        raise FloatingPointError("no finite checkpoint was produced")

    ever_melted = ever_melted_mask(
        problem, n_steps=namespace.n_steps, chunk=namespace.chunk
    )
    ever_melted.block_until_ready()
    colors = problem["poly"].unique_oris_rgb[2]
    _, best_arrays, best_values, best_components = _evaluate_and_package(
        functions,
        best_total["q"],
        parameterization=parameterization,
        lg_ref=lg_ref,
        vgg_bridge_module=vgg_bridge,
        target=target,
        ever_melted=ever_melted,
        colors=colors,
    )
    _, final_arrays, final_values, final_components = _evaluate_and_package(
        functions,
        q,
        parameterization=parameterization,
        lg_ref=lg_ref,
        vgg_bridge_module=vgg_bridge,
        target=target,
        ever_melted=ever_melted,
        colors=colors,
    )
    best_vgg_arrays = best_arrays
    best_vgg_values = best_values
    best_vgg_components = best_components
    if parameterization == "lg_sigma":
        _, best_vgg_arrays, best_vgg_values, best_vgg_components = (
            _evaluate_and_package(
                functions,
                best_vgg["q"],
                parameterization=parameterization,
                lg_ref=lg_ref,
                vgg_bridge_module=vgg_bridge,
                target=target,
                ever_melted=ever_melted,
                colors=colors,
            )
        )
    best_eta_path, best_summary_path = _save_state(
        directories["numpy"],
        "best",
        None,
        best_arrays,
        best_total["q"],
        best_values,
        best_components,
    )
    final_summary_path = _save_compact_state(
        directories["numpy"],
        "final",
        final_arrays,
        q,
        final_values,
        final_components,
    )
    best_vtu_path = directories["vtk"] / "best_state.vtu"
    _save_vtu(best_vtu_path, problem, best_arrays, best_values)
    best_vgg_outputs = {
        "eta": str(best_eta_path),
        "summary": str(best_summary_path),
        "vtk": str(best_vtu_path),
    }
    if parameterization == "lg_sigma":
        best_vgg_eta_path, best_vgg_summary_path = _save_state(
            directories["numpy"],
            "best_vgg",
            None,
            best_vgg_arrays,
            best_vgg["q"],
            best_vgg_values,
            best_vgg_components,
        )
        best_vgg_vtu_path = directories["vtk"] / "best_vgg_state.vtu"
        _save_vtu(
            best_vgg_vtu_path,
            problem,
            best_vgg_arrays,
            best_vgg_values,
        )
        best_vgg_outputs = {
            "eta": str(best_vgg_eta_path),
            "summary": str(best_vgg_summary_path),
            "vtk": str(best_vgg_vtu_path),
        }

    baseline_outputs = None
    if parameterization == "raw":
        reference_state = {
            **reference,
            "soft_roi": align_boundary(reference["soft_boundary"], target, "linear"),
            "hard_roi": align_boundary(reference["hard_boundary"], target, "nearest"),
        }
        reference_arrays = _state_arrays(
            reference_state,
            config=config,
            ever_melted=ever_melted,
            colors=colors,
            target=target,
        )
        reference_values = _host_parameters(
            initial_q("raw", config=config, lg_ref=lg_ref),
            parameterization="raw",
            config=config,
            lg_ref=lg_ref,
        )
        reference_components = vgg_bridge.loss_components_np(
            reference_arrays["soft_boundary"]
        )
        baseline_eta_path, baseline_summary_path = _save_state(
            directories["numpy"],
            "baseline",
            None,
            reference_arrays,
            initial_q("raw", config=config, lg_ref=lg_ref),
            reference_values,
            reference_components,
        )
        baseline_outputs = {
            "eta": str(baseline_eta_path),
            "summary": str(baseline_summary_path),
            "hard_boundary_metrics": _hard_boundary_metrics(reference_arrays),
        }

    history_arrays = {
        "iteration": np.asarray([row["iteration"] for row in rows], dtype=np.int32),
        "q": np.asarray([row["q"] for row in rows], dtype=np.float32),
        "total_loss": np.asarray([row["total_loss"] for row in rows], dtype=np.float64),
        "vgg_loss": np.asarray([row["vgg_loss"] for row in rows], dtype=np.float64),
        "normalized_vgg_loss": np.asarray(
            [row["normalized_vgg_loss"] for row in rows], dtype=np.float64
        ),
        "oob_loss": np.asarray([row["oob_loss"] for row in rows], dtype=np.float64),
        "m_g": np.asarray([row["m_g"] for row in rows], dtype=np.float64),
        "kappa_g": np.asarray([row["kappa_g"] for row in rows], dtype=np.float64),
        "L0_eff": np.asarray([row["L0_eff"] for row in rows], dtype=np.float64),
        "lg_over_dx": np.asarray([row["lg_over_dx"] for row in rows], dtype=np.float64),
        "sigma_scale": np.asarray([row["sigma_scale"] for row in rows], dtype=np.float64),
        "gradient_q": np.asarray([row["gradient_q"] for row in rows], dtype=np.float64),
    }
    history_npz_path = directories["numpy"] / "optimization_history.npz"
    np.savez(history_npz_path, **history_arrays)

    complete = aborted_reason is None and rows[-1]["iteration"] == namespace.n_iters
    width_coordinate_pass = (
        best_values["lg_over_dx"] >= 4.5 if parameterization == "lg_sigma" else None
    )
    report = {
        "complete": bool(complete),
        "parameterization": parameterization,
        "model": "pure_isotropic_allen_cahn_with_algebraic_zeta_T",
        "straight_through": False,
        "reference_vgg_loss_is_precomputed_constant": True,
        "aborted_reason": aborted_reason,
        "offending_proposal": offending_proposal,
        "config": {
            "n_iters": namespace.n_iters,
            "n_steps": namespace.n_steps,
            "chunk": namespace.chunk,
            "total_time": PURE_AC_TOTAL_TIME,
            "lr": namespace.lr,
            "dt": config.dt,
            "time_integrator": "single_explicit_euler_update_per_time_step",
            "phase_field_updates": namespace.n_steps,
            "grid_shape_zyx": list(config.grid_shape),
            "spacing_xyz_mm": list(config.spacing),
            "center_slice_array": "eta[:, :, 50, :]",
            "center_slice_physical_plane": "YZ at mid-track x",
            "boundary_beta": BOUNDARY_BETA,
            "boundary_renderer": BOUNDARY_RENDERER,
            "boundary_native_shape": list(boundary_native_shape(config)),
            "soft_boundary_definition": SOFT_BOUNDARY_DEFINITION,
            "hard_boundary_definition": HARD_BOUNDARY_DEFINITION,
            "vgg_observation": "soft_boundary",
            "image_st": False,
            "solid_only_boundary": True,
            "hard_boundary_solid_mask": False,
            "hard_boundary_diagnostic_only": True,
            "solid_mask_tau": SOLID_MASK_TAU,
            "solid_mask_gradient_detached": False,
            "roi_mask": True,
            "feature_mask": True,
            "native_boundary_resize_before_crop": False,
            "sim_to_real_size": 201,
            "bbox": [0, 151, 22, 179],
            "vgg_loss_normalization": "J_vgg / precomputed_constant_J_vgg_ref",
            "oob_weight": OOB_WEIGHT if parameterization == "lg_sigma" else 0.0,
            "raw_scale_safety_domain": (
                [RAW_SCALE_MIN, RAW_SCALE_MAX] if parameterization == "raw" else None
            ),
            **vgg_bridge.config_metadata(),
        },
        "reference": {
            "m_g": M_G_REF,
            "kappa_g": KAPPA_G_REF,
            "L0": config.material.L0,
            "vgg_loss": reference_vgg_loss,
            "preflight_relative_difference": reference_relative_difference,
            "lg_ref": lg_ref,
            "width_measurement": preflight["width_measurement"],
        },
        "initial": rows[0],
        "best_total": {
            "iteration": int(best_total["iteration"]),
            "q": np.asarray(best_total["q"], dtype=np.float64).tolist(),
            "row": rows[int(best_total["iteration"])],
            "parameters": best_values,
            "vgg_components": best_components,
            "hard_boundary_metrics": _hard_boundary_metrics(best_arrays),
        },
        "best_vgg": {
            "iteration": int(best_vgg["iteration"]),
            "q": np.asarray(best_vgg["q"], dtype=np.float64).tolist(),
            "normalized_vgg_loss": best_vgg["loss"],
            "parameters": best_vgg_values,
            "vgg_components": best_vgg_components,
            "hard_boundary_metrics": _hard_boundary_metrics(best_vgg_arrays),
            "outputs": best_vgg_outputs,
        },
        "final": {
            "row": rows[-1],
            "parameters": final_values,
            "vgg_components": final_components,
            "hard_boundary_metrics": _hard_boundary_metrics(final_arrays),
        },
        "width_coordinate_pass_lg_over_dx_ge_4p5": width_coordinate_pass,
        "width_claim_is_physical_measurement": bool(
            preflight["width_measurement"]["coordinate_is_measured_width"]
        ),
        "outputs": {
            "history_json": str(history_path),
            "history_npz": str(history_npz_path),
            "best_eta": str(best_eta_path),
            "best_summary": str(best_summary_path),
            "final_summary": str(final_summary_path),
            "best_vtu": str(best_vtu_path),
            "baseline": baseline_outputs,
        },
        "elapsed_seconds": time.time() - started,
        "jax_backend": jax.default_backend(),
        "jax_devices": [str(device) for device in jax.devices()],
    }
    report_path = directories["reports"] / "calibration.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "complete": report["complete"],
        "best_total": report["best_total"],
        "best_vgg": report["best_vgg"],
        "width_coordinate_pass": width_coordinate_pass,
        "report": str(report_path),
    }, indent=2), flush=True)
    if not complete:
        raise SystemExit(1)
    return report
