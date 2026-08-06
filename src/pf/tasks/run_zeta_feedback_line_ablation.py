"""Locate the feedback term that prevents full melting on an actual Case-0 line."""
import argparse
import json
from pathlib import Path
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.ambbench_case0 import (
    build_compact_sphere_case0_problem,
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
STRICT_Q_MAX = 0.1
STRICT_ZETA_MAX = 0.05


class LineState(NamedTuple):
    eta: jax.Array
    zeta: jax.Array
    temperature_previous: jax.Array
    minimum_q: jax.Array
    minimum_zeta: jax.Array
    ever_above_liquidus: jax.Array


def _high_temperature_mixed_state(temperature_K, m_g, m_p):
    phi = 0.5 * (
        1.0
        - np.tanh(
            YANG_PHASE_BETA * (float(temperature_K) / 1609.0 - 1.0)
        )
    )
    ratio = float(m_g) / float(m_p)
    q = 1.0
    zeta = 1.0
    for _ in range(10000):
        zeta = (phi + ratio * q) / (1.0 + ratio * q)
        q_next = max(0.0, 1.0 - 2.0 * (1.0 - zeta) ** 2)
        if abs(q_next - q) < 1.0e-14:
            q = q_next
            break
        q = q_next
    return {
        "temperature_K": float(temperature_K),
        "phi_T": float(phi),
        "m_g_over_m_p": ratio,
        "stationary_q": float(q),
        "stationary_zeta": float(zeta),
    }


def _summary(state, line_shape):
    center = (slice(None), 1, 1)
    q_final = np.sum(np.asarray(state.eta) ** 2, axis=1).reshape(line_shape)[
        center
    ]
    zeta_final = np.asarray(state.zeta).reshape(line_shape)[center]
    minimum_q = np.asarray(state.minimum_q).reshape(line_shape)[center]
    minimum_zeta = np.asarray(state.minimum_zeta).reshape(line_shape)[center]
    above = np.asarray(state.ever_above_liquidus, dtype=bool).reshape(line_shape)[
        center
    ]
    strict = above & (minimum_q < STRICT_Q_MAX) & (minimum_zeta < STRICT_ZETA_MAX)
    strict_recovered = strict & (q_final >= 0.5)
    return {
        "historical_minimum_q": float(np.min(minimum_q)),
        "historical_minimum_zeta": float(np.min(minimum_zeta)),
        "ever_above_liquidus_cell_count": int(np.count_nonzero(above)),
        "strict_fully_liquid_cell_count": int(np.count_nonzero(strict)),
        "strict_fully_liquid_fraction_of_thermally_molten": float(
            np.count_nonzero(strict) / max(np.count_nonzero(above), 1)
        ),
        "strict_fully_liquid_final_eta_recovery_fraction": float(
            np.count_nonzero(strict_recovered) / max(np.count_nonzero(strict), 1)
        ),
        "final_q_minimum": float(np.min(q_final)),
        "final_zeta_minimum": float(np.min(zeta_final)),
        "finite": bool(
            np.all(np.isfinite(q_final))
            and np.all(np.isfinite(zeta_final))
        ),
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
    problem, parameters, zeta_parameters, coefficients = _exact_problem(problem)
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
    integrate_bidirectional = make_independent_zeta_integrator(
        model,
        sphere,
        1609.0,
        dynamic=True,
        phase_beta=YANG_PHASE_BETA,
    )
    integrate_one_way = make_independent_zeta_integrator(
        model,
        sphere,
        1609.0,
        dynamic=True,
        phase_beta=YANG_PHASE_BETA,
    )
    integrate_algebraic = make_independent_zeta_integrator(
        model,
        sphere,
        1609.0,
        dynamic=False,
        phase_beta=YANG_PHASE_BETA,
    )
    one_way_zeta_parameters = zeta_parameters._replace(gamma_p=0.0)
    temperature_at_step = problem["temperature_at_step"]
    thermal = problem["thermal_parameters"]
    initial_temperature = _line_temperature(
        temperature_at_step(0, thermal), full_shape, y_index, x_index
    ).astype(jnp.float32)
    cells = int(np.prod(line_shape))

    def initialize_state():
        eta = jnp.ones((cells, 1), dtype=jnp.float32)
        zeta = algebraic_phase(
            initial_temperature, 1609.0, beta=YANG_PHASE_BETA
        ).astype(eta.dtype)
        return LineState(
            eta=eta,
            zeta=zeta,
            temperature_previous=initial_temperature,
            minimum_q=jnp.sum(eta**2, axis=1),
            minimum_zeta=zeta,
            ever_above_liquidus=jnp.zeros((cells,), dtype=bool),
        )

    def advance_state(state, temperature, integrate, zeta_values):
        eta, zeta = integrate(
            state.eta,
            state.zeta,
            state.temperature_previous,
            temperature,
            parameters,
            zeta_values,
        )
        return LineState(
            eta=eta,
            zeta=zeta,
            temperature_previous=temperature,
            minimum_q=jnp.minimum(state.minimum_q, jnp.sum(eta**2, axis=1)),
            minimum_zeta=jnp.minimum(state.minimum_zeta, zeta),
            ever_above_liquidus=(
                state.ever_above_liquidus
                | (temperature >= model.nucleation.liquidus_temperature)
            ),
        )

    @jax.jit
    def run_chunk(states, step_start, count):
        def body(carry, offset):
            bidirectional, one_way, algebraic = carry
            temperature = _line_temperature(
                temperature_at_step(step_start + offset + 1, thermal),
                full_shape,
                y_index,
                x_index,
            ).astype(jnp.float32)
            return (
                advance_state(
                    bidirectional,
                    temperature,
                    integrate_bidirectional,
                    zeta_parameters,
                ),
                advance_state(
                    one_way,
                    temperature,
                    integrate_one_way,
                    one_way_zeta_parameters,
                ),
                advance_state(
                    algebraic,
                    temperature,
                    integrate_algebraic,
                    zeta_parameters,
                ),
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

    states = (initialize_state(), initialize_state(), initialize_state())
    frame_steps = [0]
    q_frames = [[np.ones((full_shape[0],), dtype=np.float32)] for _ in states]
    zeta_initial = np.asarray(states[0].zeta).reshape(line_shape)[:, 1, 1]
    zeta_frames = [[zeta_initial] for _ in states]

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
    names = ("bidirectional", "one_way_no_eta_to_zeta", "algebraic_temperature")
    summaries = {
        name: _summary(state, line_shape)
        for name, state in zip(names, states)
    }
    feedback_identified = bool(
        summaries["bidirectional"]["strict_fully_liquid_cell_count"] == 0
        and summaries["one_way_no_eta_to_zeta"][
            "strict_fully_liquid_cell_count"
        ]
        > 0
        and summaries["algebraic_temperature"][
            "strict_fully_liquid_cell_count"
        ]
        > 0
    )
    report = {
        "task": "actual-thermal-line zeta feedback ablation",
        "complete": True,
        "independent_probe": True,
        "default_solver_modified": False,
        "nucleation_enabled": False,
        "anisotropy_epsilon": 0.0,
        "physics_parameters_changed": False,
        "structural_ablation": (
            "Set gamma_p=0 only in zeta_rhs to remove eta-to-zeta feedback; "
            "the zeta-to-eta liquid penalty remains unchanged."
        ),
        "line_source": {
            "site_class": "median",
            "site_coordinate_zyx": medium["coordinate_zyx"],
            "line_yx": [int(y_index), int(x_index)],
        },
        "strict_liquid_definition": {
            "ever_temperature_at_or_above_liquidus": True,
            "historical_q_max": STRICT_Q_MAX,
            "historical_zeta_max": STRICT_ZETA_MAX,
        },
        "fixed_yang2021_coefficients": coefficients,
        "predicted_uniform_mixed_state_at_2000_K": (
            _high_temperature_mixed_state(
                2000.0, coefficients["m_g"], coefficients["m_p"]
            )
        ),
        "variants": summaries,
        "eta_to_zeta_feedback_prevents_full_melting": feedback_identified,
        "pass": feedback_identified,
        "elapsed_seconds": float(time.perf_counter() - started),
        "devices": [str(device) for device in jax.devices()],
    }
    np.savez_compressed(
        numpy_dir / "zeta_feedback_line_frames.npz",
        frame_steps=np.asarray(frame_steps, dtype=np.int32),
        bidirectional_q=np.stack(q_frames[0]),
        bidirectional_zeta=np.stack(zeta_frames[0]),
        one_way_q=np.stack(q_frames[1]),
        one_way_zeta=np.stack(zeta_frames[1]),
        algebraic_q=np.stack(q_frames[2]),
        algebraic_zeta=np.stack(zeta_frames[2]),
    )
    report_path = reports_dir / "zeta_feedback_line_ablation_report.json"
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
