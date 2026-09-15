"""Archive the retained IN718 thermal calibration and fixed-parameter validation.

Run from the repository root with --output-dir pointing to a fresh run directory.
The first three Adam updates are the smoke check of the same 100-update run.
"""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import time

import contourpy
import jax
import jax.numpy as jnp
import numpy as np

from src.reference_code import thermal_calibration as thermal


def save_npz(path, arrays):
    # Only replace this run's own progress archive, never another run's output.
    temporary = path.with_suffix(".partial")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def contour_arrays(mask, prefix):
    y = (np.arange(thermal.Ny) + 0.5) * thermal.L / thermal.Ny * 1000
    z = (np.arange(thermal.Nz) + 0.5) * thermal.L / thermal.Nz * 1000
    lines = contourpy.contour_generator(x=y, y=z, z=mask,
                                       line_type="Separate").lines(0.5)
    coordinates = np.concatenate(lines) if lines else np.empty((0, 2))
    offsets = np.cumsum([0] + [len(line) for line in lines], dtype=np.int64)
    return {prefix + "_contour": coordinates,
            prefix + "_contour_offsets": offsets}


def geometry_arrays(mask, suffix):
    depth, width, area = thermal.geom_um(mask)
    return {"width_" + suffix: width, "depth_" + suffix: depth,
            "area_" + suffix: area}


def snapshot(parameters):
    temperature = thermal.get_T(thermal.T_EVAL, parameters, *thermal.CASES[0])
    return (np.asarray(thermal.cal_melt(temperature)),
            np.asarray(temperature).reshape(thermal.Nz, thermal.Ny, thermal.Nx).max(axis=-1))


def inspect_archive(path):
    with np.load(path, allow_pickle=False) as archive:
        manifest = {}
        for key in archive.files:
            value = archive[key]
            if np.issubdtype(value.dtype, np.number) and not np.isfinite(value).all():
                raise ValueError(f"Nonfinite archive value: {path.name}:{key}")
            manifest[key] = {"shape": list(value.shape), "dtype": str(value.dtype)}
    return manifest


def validate_case(path, parameters):
    manifest = inspect_archive(path)
    with np.load(path, allow_pickle=False) as a:
        np.testing.assert_array_equal(a["calibrated_parameters"], parameters)
        pairs = [("experiment_mask", "exp"), ("prediction_mask", "pred")]
        if "initial_prediction_mask" in a:
            pairs.append(("initial_prediction_mask", "initial"))
        for key, suffix in pairs:
            assert a[key].shape == (thermal.Nz, thermal.Ny)
            assert np.all((a[key] >= 0) & (a[key] <= 1))
            for metric, value in geometry_arrays(a[key], suffix).items():
                np.testing.assert_equal(a[metric], value)
            prefix = {"exp": "experiment", "pred": "prediction", "initial": "initial"}[suffix]
            for contour_key, value in contour_arrays(a[key], prefix).items():
                np.testing.assert_array_equal(a[contour_key], value)
        for prefix in ["prediction"] + (["initial_prediction"] if "initial_prediction_mask" in a else []):
            field = a[prefix + "_field"]
            assert field.shape == (thermal.Nz, thermal.Ny)
            np.testing.assert_allclose(a[prefix + "_mask"],
                                       0.5 * (1 + np.tanh(100 * (field / thermal.T_MELT - 1))),
                                       rtol=1e-6, atol=1e-7)
    return manifest


def run(args):
    output = Path(args.output_dir).resolve()
    numpy_dir = output / "numpy"
    reports_dir = output / "reports"
    numpy_dir.mkdir(parents=True, exist_ok=False)
    reports_dir.mkdir(exist_ok=False)
    summary_path = reports_dir / "summary.json"
    started = time.monotonic()
    versions = {name: importlib.metadata.version(name) for name in
                ["jax", "jaxlib", "numpy", "optax", "contourpy", "pyvista"]}
    summary = {
        "status": "running", "source_base_commit": args.source_commit,
        "entrypoint": "src.reference_code.run_thermal_recalibration",
        "output_dir": str(output), "python": platform.python_version(),
        "versions": versions, "devices": [str(d) for d in jax.devices()],
        "jax_enable_x64": jax.config.x64_enabled,
        "environment": {key: os.environ.get(key) for key in
                        ["CUDA_VISIBLE_DEVICES", "XLA_PYTHON_CLIENT_PREALLOCATE",
                         "XLA_PYTHON_CLIENT_MEM_FRACTION", "TF_GPU_ALLOCATOR"]},
        "optimizer": {"name": "optax.adam", "learning_rate": 0.005, "updates": 100,
                      "initial_parameters": [0.5, 0.5, 0.5], "smoke_updates": 3},
        "parameter_names": ["eta", "phi1", "phi2"],
        "calibration_observable": {"time_s": thermal.T_EVAL, "projection": "max over x"},
        "prediction_observable": {"start_s": 1e-6, "stop_s": 1e-3, "samples": 120,
                                  "projection": "max over time and x"},
        "temperature_field": "capped temperature, max over x (and prediction sample times)",
        "contours": {"level": 0.5, "coordinate_order": ["y", "z"], "unit": "um",
                     "z_surface_um": thermal.L * 1000, "method": "ContourPy serial Separate",
                     "segments": "offsets delimit unmodified open or closed polylines"},
        "geometry": "geom_um soft sums; width/depth in um, area in um^2",
        "relative_error": "abs(pred-exp)/exp*100; held-out arithmetic mean over cases 1-4",
        "thermal": {"shape_zyx": [thermal.Nz, thermal.Ny, thermal.Nx], "domain_mm": thermal.L,
                    "alpha_mm2_s": thermal.ALPHA, "rho_kg_mm3": thermal.RHO, "cp_J_kgK": thermal.CP,
                    "melt_K": thermal.T_MELT, "ambient_K": thermal.T_AMB,
                    "temperature_cap_K": 2000., "integral_steps": thermal.INTEGRAL_STEPS,
                    "total_time_s": thermal.TOTAL_TIME, "t_off_s": thermal.T_OFF, "dt_s": thermal.DT},
    }

    def write_summary():
        summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")

    write_summary()
    try:
        if not any(device.platform == "gpu" for device in jax.devices()):
            raise RuntimeError("GPU backend required")
        experiment = {}
        summary["inputs"] = {}
        for k in thermal.CASES:
            path = Path(thermal.DATA) / f"exp{k}.npy"
            original = np.load(path, allow_pickle=False)
            assert original.shape == (thermal.Nz, thermal.Ny)
            assert np.isfinite(original).all() and np.all((original >= 0) & (original <= 1))
            # Match the retained run(): JAX applies its configured input dtype.
            experiment[k] = jnp.asarray(original)
            summary["inputs"][str(k)] = {"path": str(path.resolve()),
                                         "source_dtype": str(original.dtype),
                                         "runtime_dtype": str(experiment[k].dtype)}
        p0 = jnp.array([0.5, 0.5, 0.5])
        initial_mask, initial_field = snapshot(p0)
        history_path = numpy_dir / "calibration_history.npz"
        parameters, losses, gradients = [], [], []
        history = {"initial_parameters": np.asarray(p0), "schema_version": np.array(1),
                   "initial_calibration_mask": initial_mask, "initial_calibration_field": initial_field}

        def record(step, p, loss, gradient):
            p_host = np.asarray(p)
            if not np.isfinite(p_host).all() or not np.isfinite(float(loss)):
                raise FloatingPointError(f"Nonfinite state at update {step}")
            if gradient is not None and not np.isfinite(np.asarray(gradient)).all():
                raise FloatingPointError(f"Nonfinite gradient at update {step}")
            parameters.append(p_host.copy())
            losses.append(float(loss))
            if gradient is not None:
                gradients.append(np.asarray(gradient).copy())
            history.update(parameters=np.stack(parameters), loss=np.asarray(losses),
                           gradients=np.asarray(gradients).reshape(-1, 3),
                           step=np.arange(len(parameters)))
            save_npz(history_path, history)
            if step <= 3 or step % 10 == 0:
                print(f"update={step} loss={float(loss):.10g} p={p_host.tolist()}", flush=True)
            if step == 3:
                for previous, current in zip(parameters[:-1], parameters[1:]):
                    if np.array_equal(previous, current):
                        raise RuntimeError("Parameters did not change in smoke update")
                inspect_archive(history_path)
                summary["smoke_passed"] = True
                write_summary()
                print("SMOKE PASSED: continuing the same Adam state to update 100", flush=True)

        final, loss_history = thermal.calibrate(experiment[0], *thermal.CASES[0], callback=record)
        final_host = np.asarray(final)
        final_mask, final_field = snapshot(final)
        history.update(final_parameters=final_host, final_calibration_mask=final_mask,
                       final_calibration_field=final_field)
        save_npz(history_path, history)
        with np.load(history_path, allow_pickle=False) as saved:
            assert saved["parameters"].shape == (101, 3)
            assert saved["loss"].shape == (101,)
            assert saved["gradients"].shape == (100, 3)
            np.testing.assert_array_equal(saved["loss"], loss_history)
            np.testing.assert_array_equal(saved["parameters"][-1], final_host)
            for index in [0, 3, 100]:
                replay = float(thermal.calibration_loss(jnp.asarray(saved["parameters"][index]),
                                                        experiment[0], *thermal.CASES[0]))
                np.testing.assert_allclose(saved["loss"][index], replay, rtol=2e-5, atol=2e-7)
        best = int(np.argmin(loss_history))
        summary.update(initial_parameters=parameters[0].tolist(), final_parameters=final_host.tolist(),
                       initial_loss=loss_history[0], final_loss=loss_history[-1],
                       best_loss=loss_history[best], best_step=best,
                       best_parameters=parameters[best].tolist())
        summary["files"] = {str(history_path): inspect_archive(history_path)}
        summary["cases"] = {}
        initial_prediction, initial_prediction_field = thermal.predict_pool(p0, *thermal.CASES[0],
                                                                            return_field=True)
        for k, (power, velocity) in thermal.CASES.items():
            prediction, field = thermal.predict_pool(final, power, velocity, return_field=True)
            exp = np.asarray(experiment[k])
            arrays = {"schema_version": np.array(1), "case_id": np.array(k),
                      "experiment_mask": exp, "prediction_mask": prediction, "prediction_field": field,
                      "power_W": power, "scan_speed_mm_s": velocity,
                      "calibrated_parameters": final_host,
                      "y_um": (np.arange(thermal.Ny) + 0.5) * thermal.L / thermal.Ny * 1000,
                      "z_um": (np.arange(thermal.Nz) + 0.5) * thermal.L / thermal.Nz * 1000,
                      "contour_level": 0.5}
            arrays.update(geometry_arrays(exp, "exp"), **geometry_arrays(prediction, "pred"))
            arrays.update(contour_arrays(exp, "experiment"), **contour_arrays(prediction, "prediction"))
            if k == 0:
                arrays.update(initial_parameters=np.asarray(p0), initial_prediction_mask=initial_prediction,
                              initial_prediction_field=initial_prediction_field)
                arrays.update(geometry_arrays(initial_prediction, "initial"),
                              **contour_arrays(initial_prediction, "initial"))
            row = {"power_W": power, "scan_speed_mm_s": velocity}
            for metric in ["width", "depth", "area"]:
                for suffix in ["exp", "pred"] + (["initial"] if k == 0 else []):
                    row[metric + "_" + suffix] = arrays[metric + "_" + suffix]
                error = abs(row[metric + "_pred"] - row[metric + "_exp"]) / row[metric + "_exp"] * 100
                row[metric + "_relative_error_percent"] = error
                arrays[metric + "_relative_error_percent"] = error
            row["prediction_mask_loss"] = float(jnp.sum((experiment[k] - prediction)**2)
                                                 / jnp.sum(experiment[k]**2))
            path = numpy_dir / f"case{k}.npz"
            save_npz(path, arrays)
            summary["files"][str(path)] = validate_case(path, final_host)
            summary["cases"][str(k)] = row
            write_summary()
            print(f"case={k} {json.dumps(row)}", flush=True)
        summary["held_out_mean_relative_error_percent"] = {
            metric: float(np.mean([summary["cases"][str(k)][metric + "_relative_error_percent"]
                                   for k in range(1, 5)])) for metric in ["width", "depth", "area"]}
        summary.update(status="complete", validation_passed=True, elapsed_seconds=time.monotonic() - started)
        write_summary()
        print(json.dumps({key: summary[key] for key in
                          ["status", "initial_loss", "best_loss", "final_loss", "final_parameters",
                           "held_out_mean_relative_error_percent", "elapsed_seconds"]}), flush=True)
    except Exception as error:
        summary.update(status="failed", error=f"{type(error).__name__}: {error}",
                       elapsed_seconds=time.monotonic() - started)
        write_summary()
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--source-commit", required=True, help="Local source HEAD before this run's changes")
    run(parser.parse_args())
