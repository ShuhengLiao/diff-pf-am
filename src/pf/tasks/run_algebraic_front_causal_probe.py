"""Minimal causal matrix for clean algebraic-zeta epitaxial regrowth."""
import argparse
import json
from pathlib import Path
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy import ndimage

from src.pf.gaussian_nucleation.compact_sphere.ambbench_case0 import (
    build_compact_sphere_case0_problem,
)
from src.pf.independent_zeta.liquid_memory import (
    GRAIN_Q_MIN,
    erase_fully_liquid_orientation,
    propagate_epitaxial_owners,
    update_fully_liquid_history,
)
from src.pf.independent_zeta.model import (
    algebraic_phase,
    make_independent_zeta_integrator,
)
from src.pf.tasks.run_independent_cet_probes import CHUNK, N_STEPS
from src.pf.tasks.run_liquid_memory_line_probe import (
    LINE_TRANSVERSE_CELLS,
    _line_temperature,
)
from src.pf.tasks.run_yang2021_radius12_cet_gate import (
    SHARED_SITES,
    _exact_problem,
    _radius12_sphere,
)
from src.pf.tasks.run_yang_survival_existence_probes import YANG_PHASE_BETA


FRAME_STRIDE = 100
STABILITY_RELEASE_ZETA = 1.0 - 1.0 / np.sqrt(2.0)
VARIANTS = (
    ("scale1_release0p5", 1.0, 0.5),
    ("scale4_release0p5", 4.0, 0.5),
    ("scale1_stability_release", 1.0, STABILITY_RELEASE_ZETA),
    ("scale4_stability_release", 4.0, STABILITY_RELEASE_ZETA),
)


class CausalState(NamedTuple):
    eta: jax.Array
    zeta: jax.Array
    temperature_previous: jax.Array
    ever_above_liquidus: jax.Array
    ever_fully_liquid: jax.Array
    owner: jax.Array
    previous_solid: jax.Array
    orphan_ever: jax.Array


def _variant_summary(state, line_shape, spacing_um):
    center = (slice(None), 1, 1)
    eta = np.asarray(state.eta)
    q = np.sum(eta**2, axis=1).reshape(line_shape)[center]
    zeta = np.asarray(state.zeta).reshape(line_shape)[center]
    fully = np.asarray(state.ever_fully_liquid, dtype=bool).reshape(line_shape)[
        center
    ]
    owner = np.asarray(state.owner).reshape(line_shape)[center]
    orphan = np.asarray(state.orphan_ever, dtype=bool).reshape(line_shape)[center]
    zeta_solid = zeta >= 0.5
    eta_solid = q >= GRAIN_Q_MIN
    target = fully & zeta_solid
    recovered = target & eta_solid
    source = eta_solid & ~fully
    if np.any(eta_solid) and np.any(target):
        distance_to_eta = ndimage.distance_transform_edt(
            ~eta_solid, sampling=float(spacing_um)
        )
        lag = float(np.percentile(distance_to_eta[target], 95.0))
    else:
        lag = float("inf") if np.any(target) else 0.0
    owned = recovered & (owner > 0)
    if np.any(source) and np.any(owned):
        distance_from_source = ndimage.distance_transform_edt(
            ~source, sampling=float(spacing_um)
        )
        advance = float(np.max(distance_from_source[owned]))
    else:
        advance = 0.0
    return {
        "fully_liquid_cell_count": int(np.count_nonzero(fully)),
        "eta_recovered_cell_count": int(np.count_nonzero(recovered)),
        "eta_recovery_fraction": float(
            np.count_nonzero(recovered) / max(np.count_nonzero(target), 1)
        ),
        "owner_fraction_of_recovered": float(
            np.count_nonzero(owned) / max(np.count_nonzero(recovered), 1)
        ),
        "orphan_fraction_of_recovered": float(
            np.count_nonzero(recovered & orphan)
            / max(np.count_nonzero(recovered), 1)
        ),
        "eta_zeta_front_lag_p95_um": lag,
        "maximum_owned_front_advance_um": advance,
        "final_q_minimum_in_fully_liquid_cells": (
            float(np.min(q[fully])) if np.any(fully) else None
        ),
        "finite": bool(
            np.all(np.isfinite(q)) and np.all(np.isfinite(zeta))
        ),
    }


def _main_effects(summaries):
    baseline = summaries["scale1_release0p5"]["eta_recovery_fraction"]
    scale = summaries["scale4_release0p5"]["eta_recovery_fraction"]
    release = summaries["scale1_stability_release"]["eta_recovery_fraction"]
    combined = summaries["scale4_stability_release"]["eta_recovery_fraction"]
    kinetic_gain = scale - baseline
    release_gain = release - baseline
    combined_gain = combined - baseline
    if max(abs(kinetic_gain), abs(release_gain), abs(combined_gain)) < 0.02:
        conclusion = "neither tested factor materially changes clean-front recovery"
    elif kinetic_gain > release_gain + 0.05:
        conclusion = "kinetic-scale provenance is the dominant tested factor"
    elif release_gain > kinetic_gain + 0.05:
        conclusion = "the hard-erasure release rule is the dominant tested factor"
    else:
        conclusion = "kinetic scale and release timing have comparable or interacting effects"
    return {
        "kinetic_scale_gain_at_release_0p5": float(kinetic_gain),
        "stability_release_gain_at_scale_1": float(release_gain),
        "combined_gain_over_baseline": float(combined_gain),
        "conclusion": conclusion,
    }


def run(out_dir, n_steps=N_STEPS, frame_stride=FRAME_STRIDE):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(path.is_file() for path in out_dir.rglob("*")):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    reports_dir = out_dir / "reports"
    numpy_dir = out_dir / "numpy"
    reports_dir.mkdir(parents=True, exist_ok=True)
    numpy_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    sphere = _radius12_sphere()
    problem = build_compact_sphere_case0_problem(
        n_steps=int(n_steps),
        chunk=min(CHUNK, int(n_steps)),
        bank_seed=0,
        proposal_density_m3=0.0,
        sphere_config=sphere,
        case="full1",
        n_grains=64000,
    )
    problem, base_parameters, zeta_parameters, coefficients = _exact_problem(
        problem
    )
    full_shape = tuple(int(value) for value in problem["config"].grid_shape)
    medium = next(
        site for site in SHARED_SITES if site["clearance_class"] == "median"
    )
    _, y_index, x_index = medium["coordinate_zyx"]
    line_shape = (
        full_shape[0],
        LINE_TRANSVERSE_CELLS,
        LINE_TRANSVERSE_CELLS,
    )
    model = problem["config"]._replace(
        grid_shape=line_shape,
        num_orientations=1,
        anisotropy_epsilon=0.0,
    )
    integrate = make_independent_zeta_integrator(
        model,
        sphere,
        1609.0,
        dynamic=False,
        phase_beta=YANG_PHASE_BETA,
    )
    parameters = tuple(
        base_parameters._replace(kinetic_scale=float(scale))
        for _, scale, _ in VARIANTS
    )
    releases = tuple(float(release) for _, _, release in VARIANTS)
    temperature_at_step = problem["temperature_at_step"]
    thermal = problem["thermal_parameters"]
    initial_temperature = _line_temperature(
        temperature_at_step(0, thermal), full_shape, y_index, x_index
    ).astype(jnp.float32)
    cells = int(np.prod(line_shape))
    owner_orientation = jnp.array([-1, 0], dtype=jnp.int32)

    def initialize_state():
        eta = jnp.ones((cells, 1), dtype=jnp.float32)
        zeta = algebraic_phase(
            initial_temperature, 1609.0, beta=YANG_PHASE_BETA
        ).astype(eta.dtype)
        return CausalState(
            eta=eta,
            zeta=zeta,
            temperature_previous=initial_temperature,
            ever_above_liquidus=jnp.zeros((cells,), dtype=bool),
            ever_fully_liquid=jnp.zeros((cells,), dtype=bool),
            owner=jnp.ones((cells,), dtype=jnp.int32),
            previous_solid=jnp.ones((cells,), dtype=bool),
            orphan_ever=jnp.zeros((cells,), dtype=bool),
        )

    def advance_state(state, temperature, eta_parameters, release):
        eta, zeta = integrate(
            state.eta,
            state.zeta,
            state.temperature_previous,
            temperature,
            eta_parameters,
            zeta_parameters,
        )
        above, fully = update_fully_liquid_history(
            zeta,
            temperature,
            state.ever_above_liquidus,
            state.ever_fully_liquid,
            model.nucleation.liquidus_temperature,
        )
        eta, held_zero = erase_fully_liquid_orientation(
            eta, zeta, fully, release_zeta_min=release
        )
        current_solid = jnp.sum(eta**2, axis=1) >= GRAIN_Q_MIN
        dominant = jnp.zeros((cells,), dtype=jnp.int32)
        owner, _, orphan_birth = propagate_epitaxial_owners(
            state.owner,
            owner_orientation,
            dominant,
            state.previous_solid,
            current_solid,
            held_zero,
            line_shape,
        )
        return CausalState(
            eta=eta,
            zeta=zeta,
            temperature_previous=temperature,
            ever_above_liquidus=above,
            ever_fully_liquid=fully,
            owner=owner,
            previous_solid=current_solid,
            orphan_ever=state.orphan_ever | orphan_birth,
        )

    @jax.jit
    def run_chunk(states, step_start, count):
        def body(carry, offset):
            temperature = _line_temperature(
                temperature_at_step(step_start + offset + 1, thermal),
                full_shape,
                y_index,
                x_index,
            ).astype(jnp.float32)
            return tuple(
                advance_state(
                    state,
                    temperature,
                    eta_parameters,
                    release,
                )
                for state, eta_parameters, release in zip(
                    carry, parameters, releases
                )
            ), None

        offsets = jnp.arange(CHUNK, dtype=jnp.int32)
        return jax.lax.scan(
            lambda carry, offset: jax.lax.cond(
                offset < count,
                lambda value: body(value, offset),
                lambda value: (value, None),
                carry,
            ),
            states,
            offsets,
        )[0]

    states = tuple(initialize_state() for _ in VARIANTS)
    frame_steps = [0]
    q_frames = [[np.ones((full_shape[0],), dtype=np.float32)] for _ in VARIANTS]
    zeta_initial = np.asarray(states[0].zeta).reshape(line_shape)[:, 1, 1]
    zeta_frames = [[zeta_initial] for _ in VARIANTS]
    for step_start in range(0, int(n_steps), CHUNK):
        count = min(CHUNK, int(n_steps) - step_start)
        states = run_chunk(
            states,
            jnp.asarray(step_start, dtype=jnp.int32),
            jnp.asarray(count, dtype=jnp.int32),
        )
        completed = step_start + count
        if completed % int(frame_stride) == 0 or completed == int(n_steps):
            frame_steps.append(completed)
            for index, state in enumerate(states):
                eta_host, zeta_host = jax.device_get((state.eta, state.zeta))
                q_frames[index].append(
                    np.sum(np.asarray(eta_host) ** 2, axis=1)
                    .reshape(line_shape)[:, 1, 1]
                    .astype(np.float32)
                )
                zeta_frames[index].append(
                    np.asarray(zeta_host)
                    .reshape(line_shape)[:, 1, 1]
                    .astype(np.float32)
                )

    states = jax.device_get(states)
    spacing_um = 1000.0 * float(model.spacing[2])
    summaries = {
        name: {
            "kinetic_scale": float(scale),
            "release_zeta_min": float(release),
            **_variant_summary(state, line_shape, spacing_um),
        }
        for (name, scale, release), state in zip(VARIANTS, states)
    }
    report = {
        "task": "minimal algebraic-zeta clean-front causal matrix",
        "complete": True,
        "independent_probe": True,
        "default_solver_modified": False,
        "nucleation_enabled": False,
        "anisotropy_epsilon": 0.0,
        "dynamic_zeta": False,
        "temperature_only_zeta": {
            "center_temperature_K": 1609.0,
            "phase_beta": YANG_PHASE_BETA,
        },
        "line_source": {
            "site_class": "median",
            "site_coordinate_zyx": medium["coordinate_zyx"],
            "line_yx": [int(y_index), int(x_index)],
        },
        "stability_release_zeta": float(STABILITY_RELEASE_ZETA),
        "fixed_yang2021_coefficients": coefficients,
        "variants": summaries,
        "main_effects": _main_effects(summaries),
        "elapsed_seconds": float(time.perf_counter() - started),
        "devices": [str(device) for device in jax.devices()],
    }
    arrays = {"frame_steps": np.asarray(frame_steps, dtype=np.int32)}
    for index, (name, _, _) in enumerate(VARIANTS):
        arrays[f"{name}_q"] = np.stack(q_frames[index])
        arrays[f"{name}_zeta"] = np.stack(zeta_frames[index])
    np.savez_compressed(
        numpy_dir / "algebraic_front_causal_frames.npz", **arrays
    )
    report_path = reports_dir / "algebraic_front_causal_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"final_report": report}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-steps", type=int, default=N_STEPS)
    parser.add_argument("--frame-stride", type=int, default=FRAME_STRIDE)
    arguments = parser.parse_args()
    run(arguments.out_dir, arguments.n_steps, arguments.frame_stride)


if __name__ == "__main__":
    main()
