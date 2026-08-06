"""One-dimensional SS316L solidification-front resolution matrix."""
import csv
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.ss316l_design.parameters import DT_S
from src.pf.ss316l_liquid_probe.analysis import (
    ZERO_D_TEMPERATURES_K,
    arrhenius_mobility,
    code_effective_values,
)


DOMAIN_UM = 256.0
INITIAL_FRONT_UM = 64.0
MAXIMUM_FRONT_ADVANCE_UM = 40.0
MAXIMUM_STEPS = 10_000
FRAME_STRIDE = 50
SPACINGS_UM = (2.0, 1.0, 0.5, 0.25)
SUBSTEP_CANDIDATES = (4, 8, 16, 32, 64)
KAPPA_VARIANTS = (
    ("code_effective", 2.77e-10),
    ("kappa_x10_diagnostic", 2.77e-9),
)


def _write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _crossing_position(x_um, eta, threshold):
    below = np.flatnonzero(np.asarray(eta) < float(threshold))
    if below.size == 0:
        return float(x_um[-1])
    right = int(below[0])
    if right == 0:
        return float(x_um[0])
    left = right - 1
    eta_left = float(eta[left])
    eta_right = float(eta[right])
    fraction = (eta_left - threshold) / max(eta_left - eta_right, 1.0e-30)
    return float(x_um[left] + fraction * (x_um[right] - x_um[left]))


def interface_metrics(x_um, eta):
    """Measure front position and the eta=0.1--0.9 width."""
    values = np.asarray(eta, dtype=float)
    position = _crossing_position(x_um, values, 0.5)
    x09 = _crossing_position(x_um, values, 0.9)
    x01 = _crossing_position(x_um, values, 0.1)
    return {
        "front_position_um": position,
        "interface_width_um": max(x01 - x09, 0.0),
    }


def _simulate_front(
    temperature_K,
    spacing_um,
    kappa_g,
    ac_substeps,
    *,
    maximum_steps=MAXIMUM_STEPS,
    frame_stride=FRAME_STRIDE,
):
    if maximum_steps <= 0 or maximum_steps % frame_stride:
        raise ValueError("maximum_steps must be positive and divisible by frame_stride")
    values = code_effective_values()
    nx = int(round(DOMAIN_UM / float(spacing_um)))
    x_um = (np.arange(nx, dtype=float) + 0.5) * float(spacing_um)
    eta_initial = jnp.asarray(x_um < INITIAL_FRONT_UM, dtype=jnp.float64)
    mobility = float(arrhenius_mobility(temperature_K, values))
    dx_mm = float(spacing_um) / 1000.0
    dt_sub = DT_S / int(ac_substeps)
    frames = int(maximum_steps // frame_stride)

    def one_step(eta, _):
        def one_substep(_, current):
            minus = jnp.concatenate((current[:1], current[:-1]))
            plus = jnp.concatenate((current[1:], current[-1:]))
            laplacian = (plus - 2.0 * current + minus) / dx_mm**2
            rate = mobility * (
                float(kappa_g) * laplacian
                - values["m_g"] * (current**3 - current)
            )
            updated = current + dt_sub * rate
            updated = updated.at[:2].set(1.0)
            updated = updated.at[-2:].set(0.0)
            return updated

        return jax.lax.fori_loop(0, int(ac_substeps), one_substep, eta), None

    @jax.jit
    def run():
        def one_frame(eta, _):
            eta, _ = jax.lax.scan(
                one_step, eta, None, length=int(frame_stride)
            )
            return eta, eta

        final, history = jax.lax.scan(
            one_frame, eta_initial, None, length=frames
        )
        return final, jnp.concatenate((eta_initial[None, :], history), axis=0)

    final, history = jax.device_get(run())
    history = np.asarray(history, dtype=float)
    frame_steps = np.arange(frames + 1, dtype=np.int32) * int(frame_stride)
    metric_rows = []
    stop_index = frames
    for frame_index, step in enumerate(frame_steps):
        metrics = interface_metrics(x_um, history[frame_index])
        advance = metrics["front_position_um"] - INITIAL_FRONT_UM
        metric_rows.append(
            {
                "step": int(step),
                "time_s": float(step * DT_S),
                "front_position_um": metrics["front_position_um"],
                "front_advance_um": advance,
                "interface_width_um": metrics["interface_width_um"],
                "q_min": float(np.min(history[frame_index] ** 2)),
                "q_max": float(np.max(history[frame_index] ** 2)),
                "finite": bool(np.all(np.isfinite(history[frame_index]))),
            }
        )
        if advance >= MAXIMUM_FRONT_ADVANCE_UM:
            stop_index = frame_index
            break
    history = history[: stop_index + 1]
    metric_rows = metric_rows[: stop_index + 1]
    frame_steps = frame_steps[: stop_index + 1]
    fit = [
        row for row in metric_rows if 10.0 <= row["front_advance_um"] <= 30.0
    ]
    if len(fit) >= 3:
        speed = float(
            np.polyfit(
                [row["time_s"] for row in fit],
                [row["front_position_um"] for row in fit],
                1,
            )[0]
        )
        censored = False
    else:
        speed = None
        censored = True
    final_metrics = interface_metrics(x_um, history[-1])
    summary = {
        "temperature_K": float(temperature_K),
        "spacing_um": float(spacing_um),
        "kappa_g_J_per_mm": float(kappa_g),
        "ac_substeps": int(ac_substeps),
        "actual_steps": int(frame_steps[-1]),
        "actual_time_s": float(frame_steps[-1] * DT_S),
        "front_advance_um": float(
            final_metrics["front_position_um"] - INITIAL_FRONT_UM
        ),
        "front_speed_um_per_s": speed,
        "interface_width_um": float(final_metrics["interface_width_um"]),
        "interface_cells": float(
            final_metrics["interface_width_um"] / float(spacing_um)
        ),
        "censored_or_pinned": bool(censored),
        "finite": bool(np.all(np.isfinite(history))),
    }
    return {
        "summary": summary,
        "history_rows": metric_rows,
        "x_um": x_um.astype(np.float32),
        "eta": history.astype(np.float32),
        "frame_steps": frame_steps,
    }


def _relative_difference(left, right):
    if left is None or right is None:
        return float("inf")
    return abs(float(left) - float(right)) / max(
        abs(float(left)), abs(float(right)), 1.0e-12
    )


def one_dimensional_front_matrix(
    output_dir=None,
    *,
    temperatures_K=ZERO_D_TEMPERATURES_K,
    spacings_um=SPACINGS_UM,
    kappa_variants=KAPPA_VARIANTS,
    maximum_steps=MAXIMUM_STEPS,
    frame_stride=FRAME_STRIDE,
    convergence_substeps=SUBSTEP_CANDIDATES,
):
    """Run temporal convergence followed by the fixed spatial matrix."""
    convergence = []
    selected_substeps = None
    previous = None
    for substeps in convergence_substeps:
        result = _simulate_front(
            1600.0,
            min(float(value) for value in spacings_um),
            max(float(value[1]) for value in kappa_variants),
            int(substeps),
            maximum_steps=maximum_steps,
            frame_stride=frame_stride,
        )
        row = dict(result["summary"])
        if previous is None:
            row["speed_relative_change"] = None
            row["width_relative_change"] = None
        else:
            row["speed_relative_change"] = _relative_difference(
                row["front_speed_um_per_s"], previous["front_speed_um_per_s"]
            )
            row["width_relative_change"] = _relative_difference(
                row["interface_width_um"], previous["interface_width_um"]
            )
            if (
                row["finite"]
                and previous["finite"]
                and row["speed_relative_change"] <= 0.02
                and row["width_relative_change"] <= 0.02
            ):
                selected_substeps = int(substeps)
        convergence.append(row)
        if selected_substeps is not None:
            break
        previous = row
    if selected_substeps is None:
        raise RuntimeError("1D temporal convergence was not reached by 64 substeps")

    output_dir = Path(output_dir) if output_dir is not None else None
    profile_dir = output_dir / "numpy" / "one_d_profiles" if output_dir else None
    if profile_dir is not None:
        profile_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    histories = []
    reference_result = None
    for variant_name, kappa_g in kappa_variants:
        for temperature_K in temperatures_K:
            for spacing_um in spacings_um:
                result = _simulate_front(
                    temperature_K,
                    spacing_um,
                    kappa_g,
                    selected_substeps,
                    maximum_steps=maximum_steps,
                    frame_stride=frame_stride,
                )
                case_name = (
                    f"{variant_name}_T{int(temperature_K)}_dx"
                    f"{float(spacing_um):g}".replace(".", "p")
                )
                summary = {
                    "variant": variant_name,
                    "case": case_name,
                    **result["summary"],
                }
                rows.append(summary)
                for history in result["history_rows"]:
                    histories.append({"variant": variant_name, "case": case_name, **history})
                if profile_dir is not None:
                    np.savez_compressed(
                        profile_dir / f"{case_name}.npz",
                        x_um=result["x_um"],
                        eta=result["eta"],
                        frame_steps=result["frame_steps"],
                    )
                if (
                    variant_name == "code_effective"
                    and float(temperature_K) == 1600.0
                    and float(spacing_um) == min(float(value) for value in spacings_um)
                ):
                    reference_result = result

    if selected_substeps != 4:
        for temperature_K in temperatures_K:
            result = _simulate_front(
                temperature_K,
                2.0,
                KAPPA_VARIANTS[0][1],
                4,
                maximum_steps=maximum_steps,
                frame_stride=frame_stride,
            )
            rows.append(
                {
                    "variant": "production_substeps4",
                    "case": f"production_T{int(temperature_K)}_dx2",
                    **result["summary"],
                }
            )

    if reference_result is None:
        raise RuntimeError("the resolved 1D reference case was not produced")
    reference_eta = np.asarray(reference_result["eta"][-1], dtype=float)
    reference_x = np.asarray(reference_result["x_um"], dtype=float)
    reference_metrics = interface_metrics(reference_x, reference_eta)
    reference_gradient = np.gradient(
        reference_eta, float(min(spacings_um)) / 1000.0, edge_order=1
    ) ** 2
    interface = (reference_eta >= 0.1) & (reference_eta <= 0.9)
    if np.count_nonzero(interface) < 2:
        raise RuntimeError("resolved 1D reference has fewer than two interface cells")
    gradient_threshold = float(np.percentile(reference_gradient[interface], 5.0))
    width_reference = float(reference_metrics["interface_width_um"])
    if not np.isfinite(gradient_threshold) or gradient_threshold <= 0.0:
        raise RuntimeError("resolved 1D reference did not produce a positive G_eta threshold")
    if not np.isfinite(width_reference) or width_reference <= 0.0:
        raise RuntimeError("resolved 1D reference did not produce a positive width")

    diagnostic_rows = []
    underresolution = False
    for temperature_K in temperatures_K:
        candidates = {
            float(row["spacing_um"]): row
            for row in rows
            if row["variant"] == "code_effective"
            and float(row["temperature_K"]) == float(temperature_K)
            and int(row["ac_substeps"]) == selected_substeps
        }
        coarse = candidates.get(2.0)
        fine = candidates.get(min(float(value) for value in spacings_um))
        if coarse is None or fine is None:
            continue
        speed_difference = _relative_difference(
            coarse["front_speed_um_per_s"], fine["front_speed_um_per_s"]
        )
        case_underresolved = bool(
            coarse["interface_cells"] < 6.0 or speed_difference > 0.10
        )
        underresolution = underresolution or case_underresolved
        diagnostic_rows.append(
            {
                "temperature_K": float(temperature_K),
                "coarse_interface_cells": float(coarse["interface_cells"]),
                "coarse_to_fine_speed_relative_difference": float(speed_difference),
                "underresolved": case_underresolved,
            }
        )
    report = {
        "task": "SS316L code-effective one-dimensional front resolution matrix",
        "kinetic_scale": 1.0,
        "domain_um": DOMAIN_UM,
        "temperatures_K": [float(value) for value in temperatures_K],
        "spacings_um": [float(value) for value in spacings_um],
        "kappa_variants": {
            name: float(value) for name, value in kappa_variants
        },
        "selected_ac_substeps": selected_substeps,
        "temporal_convergence": convergence,
        "width_reference_um": width_reference,
        "gradient_threshold_per_mm2": gradient_threshold,
        "underresolution_confirmed": bool(underresolution),
        "diagnostics": diagnostic_rows,
        "finite": bool(all(row["finite"] for row in rows)),
        "pass": bool(all(row["finite"] for row in rows)),
    }
    if output_dir is not None:
        _write_csv(output_dir / "reports" / "one_d_cases.csv", rows)
        _write_csv(output_dir / "reports" / "one_d_history.csv", histories)
        _write_csv(output_dir / "reports" / "one_d_diagnostics.csv", diagnostic_rows)
        _write_json(output_dir / "reports" / "one_d_report.json", report)
    return {
        "report": report,
        "case_rows": rows,
        "history_rows": histories,
        "diagnostic_rows": diagnostic_rows,
    }
