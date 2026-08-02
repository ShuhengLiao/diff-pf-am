"""Compare current and Zhang-style Gaussian triggers in the LPBF Case 0 model.

Variant A is the unmodified compact-sphere trigger. Variant B keeps the
same LPBF temperature field, Gaussian bank, Allen--Cahn dynamics, and
immediate compact-sphere implantation, but evaluates undercooling from the
liquidus and permits firing only while cooling inside the thermal mushy zone.
"""
import argparse
import csv
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.ambbench_case0 import (
    build_compact_sphere_case0_problem,
)
from src.pf.gaussian_nucleation.compact_sphere.config import (
    CompactSphereConfig,
    CompactSphereParameters,
    compact_sphere_interface_parameters,
)
from src.pf.gaussian_nucleation.compact_sphere.implantation import (
    apply_compact_spheres,
)
from src.pf.gaussian_nucleation.compact_sphere.integrator import (
    make_subcycled_ac_integrator,
)
from src.pf.gaussian_nucleation.compact_sphere.solver import (
    make_compact_sphere_stepper,
)
from src.pf.gaussian_nucleation.compact_sphere.state import (
    CompactSpherePFState,
    CompactSphereStepDiagnostics,
    CompactSphereThresholdDiagnostics,
)
from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    build_compact_sphere_stencil,
)
from src.pf.gaussian_nucleation.compact_sphere.threshold import (
    compact_centered_gate,
    compact_decreasing_gate,
    compact_increasing_gate,
    initialize_lifecycle,
    truncated_gaussian_undercooling,
)
from src.pf.gaussian_nucleation.common import smooth_or
from src.pf.tasks.run_compact_sphere_cet_domain_threshold_sweep import (
    cet_topology_metrics,
)
from src.pf.tasks.run_compact_sphere_stage_c_indicator_sweep import (
    SOLID_PHI_MIN,
    solid_phase_indicator,
)
from src.pf.tasks.run_compact_sphere_stage_d import _run_control
from src.pf.tasks.run_compact_sphere_stage_e import (
    _columnar_mask,
    _contact_count,
    _equiaxed_mask,
    _first_batch_liquid_fraction,
)


VARIANT_A = "a_current_solidus_reference"
VARIANT_B = "b_liquidus_mushy_immediate"
VARIANTS = (VARIANT_A, VARIANT_B)
N_STEPS = 10000
CHUNK = 50
PROPOSAL_DENSITY_M3 = 1.0e14
RADIUS_UM = 8.0
INTERFACE_WIDTH_UM = 4.0
KINETIC_SCALE = 4.0
AC_SUBSTEPS = 4


def _write_csv(path, rows):
    if not rows:
        raise ValueError("cannot write an empty CSV")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def liquidus_mushy_event_step(
    eta_ac,
    temperature_previous,
    temperature,
    hard_state,
    soft_state,
    critical_undercooling,
    stencil,
    model_config,
    sphere_config,
):
    """Zhang-style liquidus undercooling with a cooling mushy-zone gate."""
    site_indices = stencil.site_linear_indices
    valid = stencil.site_valid
    previous = jnp.reshape(temperature_previous, (-1,))
    current = jnp.reshape(temperature, (-1,))
    q_dense = jnp.sum(eta_ac**2, axis=1)
    q_site = q_dense[site_indices]
    previous_site = previous[site_indices]
    current_site = current[site_indices]
    liquidus = model_config.nucleation.liquidus_temperature
    solidus = model_config.nucleation.solidus_temperature

    molten = (
        valid
        & (current_site > liquidus)
        & (q_site < sphere_config.q_arm_max)
    )
    armed = hard_state.armed | molten
    available = valid & armed & (~hard_state.fired) & (~hard_state.captured)
    cooling = current_site < previous_site
    mushy = (current_site >= solidus) & (current_site < liquidus)
    effective_undercooling = liquidus - current_site
    candidate = (
        available
        & cooling
        & mushy
        & (q_site < sphere_config.q_nucleation_max)
    )
    event_hard = candidate & (
        effective_undercooling >= critical_undercooling
    )
    captured_now = (
        available
        & (~event_hard)
        & (q_site >= sphere_config.q_capture_min)
    )

    dtype = eta_ac.dtype
    previous_soft = previous_site.astype(dtype)
    current_soft = current_site.astype(dtype)
    threshold_soft_value = critical_undercooling.astype(dtype)
    liquidus_soft = jnp.asarray(liquidus, dtype=dtype)
    solidus_soft = jnp.asarray(solidus, dtype=dtype)
    arm_instant = (
        valid.astype(dtype)
        * compact_increasing_gate(
            current_soft,
            liquidus_soft,
            sphere_config.activation_tau_K,
        )
        * compact_decreasing_gate(
            q_site,
            sphere_config.q_arm_max,
            sphere_config.q_tau,
        )
    )
    armed_soft = smooth_or(soft_state.armed, arm_instant)
    capture_instant = (
        armed_soft
        * (1.0 - soft_state.activation)
        * compact_increasing_gate(
            q_site,
            sphere_config.q_capture_min,
            sphere_config.q_tau,
        )
    )
    captured_soft = smooth_or(soft_state.captured, capture_instant)
    cooling_soft = compact_increasing_gate(
        previous_soft - current_soft,
        0.0,
        sphere_config.activation_tau_K,
    )
    mushy_soft = compact_increasing_gate(
        current_soft,
        solidus_soft,
        sphere_config.activation_tau_K,
    ) * compact_decreasing_gate(
        current_soft,
        liquidus_soft,
        sphere_config.activation_tau_K,
    )
    liquid_soft = compact_decreasing_gate(
        q_site,
        sphere_config.q_nucleation_max,
        sphere_config.q_tau,
    )
    threshold_soft = compact_centered_gate(
        liquidus_soft - current_soft,
        threshold_soft_value,
        sphere_config.activation_tau_K,
    )
    target_soft = (
        valid.astype(dtype)
        * armed_soft
        * (1.0 - captured_soft)
        * cooling_soft
        * mushy_soft
        * liquid_soft
        * threshold_soft
    )
    activation_soft = jnp.maximum(soft_state.activation, target_soft)
    event_soft = jnp.maximum(
        activation_soft - soft_state.activation, 0.0
    )

    hard_next = hard_state._replace(
        armed=armed,
        fired=hard_state.fired | event_hard,
        captured=hard_state.captured | captured_now,
    )
    soft_next = soft_state._replace(
        armed=armed_soft,
        activation=activation_soft,
        captured=captured_soft,
    )
    diagnostics = CompactSphereThresholdDiagnostics(
        q=q_dense,
        critical_undercooling=critical_undercooling,
        candidate_hard=candidate,
        event_hard=event_hard,
        event_soft=event_soft,
        captured_now=captured_now,
    )
    return hard_next, soft_next, diagnostics


def make_trigger_stepper(model_config, bank, sphere_config, variant):
    """Return an A or B stepper and the shared compact-sphere stencil."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown trigger variant {variant!r}")
    stencil = build_compact_sphere_stencil(
        model_config, bank, sphere_config
    )
    if variant == VARIANT_A:
        initialize, step = make_compact_sphere_stepper(
            model_config, bank, sphere_config
        )
        return initialize, step, stencil

    integrate_ac = make_subcycled_ac_integrator(model_config, sphere_config)

    def initialize(initial_eta, initial_temperature):
        initial_temperature = jnp.reshape(initial_temperature, (-1,))
        expected_eta_shape = (
            stencil.num_cells,
            stencil.num_orientations,
        )
        if initial_eta.shape != expected_eta_shape:
            raise ValueError(
                f"initial_eta must have shape {expected_eta_shape}"
            )
        if initial_temperature.shape != (stencil.num_cells,):
            raise ValueError(
                "initial_temperature cell count does not match stencil"
            )
        hard, soft = initialize_lifecycle(stencil, initial_eta.dtype)
        return CompactSpherePFState(
            eta=initial_eta,
            temperature_prev=initial_temperature,
            hard=hard,
            soft=soft,
        )

    def step(state, temperature_next, parameters):
        eta_ac = integrate_ac(
            state.eta,
            state.temperature_prev,
            temperature_next,
            parameters,
        )
        critical_undercooling = truncated_gaussian_undercooling(
            stencil.threshold_uniform,
            parameters.mean_undercooling_K,
            parameters.std_undercooling_K,
        )
        hard, soft, threshold = liquidus_mushy_event_step(
            eta_ac,
            state.temperature_prev,
            temperature_next,
            state.hard,
            state.soft,
            critical_undercooling,
            stencil,
            model_config,
            sphere_config,
        )
        eta_hard, eta_soft, implantation = apply_compact_spheres(
            eta_ac,
            threshold.event_hard,
            threshold.event_soft,
            stencil,
            sphere_config,
        )
        eta_next = eta_soft + jax.lax.stop_gradient(eta_hard - eta_soft)
        return (
            CompactSpherePFState(
                eta=eta_next,
                temperature_prev=jnp.reshape(temperature_next, (-1,)),
                hard=hard,
                soft=soft,
            ),
            CompactSphereStepDiagnostics(
                threshold=threshold,
                implantation=implantation,
            ),
        )

    return initialize, step, stencil


def _run_population(problem, sphere_config, parameters, variant):
    model = problem["config"]
    initialize, step, stencil = make_trigger_stepper(
        model, problem["bank"], sphere_config, variant
    )
    temperature_at_step = problem["temperature_at_step"]
    thermal_parameters = problem["thermal_parameters"]
    chunk = int(problem["chunk"])
    support_cells = jnp.sum(stencil.target_valid[0].astype(jnp.int32))

    @jax.jit
    def run_chunk(
        state,
        ever_liquid,
        maximum_batch_fraction,
        event_step,
        event_temperature,
        event_q,
        written,
        step_start,
    ):
        def thermal_step(carry, offset):
            (
                values,
                melted,
                maximum_fraction,
                first_step,
                first_temperature,
                first_q,
                written_once,
            ) = carry
            current_step = step_start + offset + 1
            current = temperature_at_step(current_step, thermal_parameters)
            current_flat = jnp.reshape(current, (-1,))
            melted_next = melted | (
                current_flat >= model.nucleation.liquidus_temperature
            )
            eta_before = values.eta
            q_before = jnp.sum(eta_before**2, axis=1)
            values, diagnostic = step(values, current, parameters)
            event = diagnostic.threshold.event_hard
            new_event_count = jnp.sum(event.astype(values.eta.dtype))
            batch_fraction = _first_batch_liquid_fraction(
                new_event_count,
                support_cells,
                eta_before,
                melted_next,
                sphere_config.q_write_max,
            )
            site_temperature = current_flat[stencil.site_linear_indices]
            site_q = q_before[stencil.site_linear_indices]
            center_writable = diagnostic.implantation.write_hard[
                stencil.site_linear_indices
            ]
            first_step = jnp.where(event, current_step, first_step)
            first_temperature = jnp.where(
                event, site_temperature, first_temperature
            )
            first_q = jnp.where(event, site_q, first_q)
            written_once = written_once | (event & center_writable)
            return (
                values,
                melted_next,
                jnp.maximum(maximum_fraction, batch_fraction),
                first_step,
                first_temperature,
                first_q,
                written_once,
            ), None

        return jax.lax.scan(
            thermal_step,
            (
                state,
                ever_liquid,
                maximum_batch_fraction,
                event_step,
                event_temperature,
                event_q,
                written,
            ),
            jnp.arange(chunk, dtype=jnp.int32),
        )[0]

    initial_temperature = temperature_at_step(0, thermal_parameters)
    state = initialize(problem["initial_eta"], initial_temperature)
    ever_liquid = jnp.zeros((state.eta.shape[0],), dtype=bool)
    maximum_batch_fraction = jnp.asarray(0.0, dtype=state.eta.dtype)
    event_step = jnp.full(
        (stencil.num_padded_sites,), -1, dtype=jnp.int32
    )
    event_temperature = jnp.full(
        (stencil.num_padded_sites,), jnp.nan, dtype=initial_temperature.dtype
    )
    event_q = jnp.full(
        (stencil.num_padded_sites,), jnp.nan, dtype=state.eta.dtype
    )
    written = jnp.zeros((stencil.num_padded_sites,), dtype=bool)
    for step_start in range(0, int(problem["n_steps"]), chunk):
        (
            state,
            ever_liquid,
            maximum_batch_fraction,
            event_step,
            event_temperature,
            event_q,
            written,
        ) = run_chunk(
            state,
            ever_liquid,
            maximum_batch_fraction,
            event_step,
            event_temperature,
            event_q,
            written,
            jnp.asarray(step_start, dtype=jnp.int32),
        )
    return jax.device_get(
        (
            state,
            ever_liquid,
            maximum_batch_fraction,
            event_step,
            event_temperature,
            event_q,
            written,
        )
    ), stencil


def _event_rows(problem, variant, state, stencil, event_data):
    event_step, event_temperature, event_q, written = event_data
    count = stencil.num_sites
    steps = np.asarray(event_step[:count])
    temperatures = np.asarray(event_temperature[:count])
    q_values = np.asarray(event_q[:count])
    written_values = np.asarray(written[:count], dtype=bool)
    fired = np.asarray(state.hard.fired[:count], dtype=bool)
    captured = np.asarray(state.hard.captured[:count], dtype=bool)
    sites = np.asarray(stencil.site_linear_indices[:count])
    rows = []
    for site_id in range(count):
        rows.append(
            {
                "variant": variant,
                "site_id": site_id,
                "linear_index": int(sites[site_id]),
                "fired": bool(fired[site_id]),
                "captured": bool(captured[site_id]),
                "written_at_center": bool(written_values[site_id]),
                "event_step": int(steps[site_id]),
                "event_time_ms": (
                    float(steps[site_id] * problem["config"].dt * 1000.0)
                    if fired[site_id]
                    else None
                ),
                "event_temperature_K": (
                    float(temperatures[site_id]) if fired[site_id] else None
                ),
                "q_before_event": (
                    float(q_values[site_id]) if fired[site_id] else None
                ),
            }
        )
    return rows


def _summarize_case(
    problem,
    variant,
    result,
    stencil,
    control_eta,
    numpy_dir,
    reports_dir,
):
    (
        state,
        ever_liquid,
        maximum_batch_fraction,
        event_step,
        event_temperature,
        event_q,
        written,
    ) = result
    shape = tuple(int(value) for value in problem["config"].grid_shape)
    eta = np.asarray(state.eta)
    ever_liquid = np.asarray(ever_liquid, dtype=bool).reshape(shape)
    fired = np.asarray(state.hard.fired, dtype=bool)
    equiaxed, q, phi, dominant = _equiaxed_mask(
        eta, control_eta, fired, stencil, shape
    )
    final_solid = phi >= SOLID_PHI_MIN
    track_solid = final_solid & ever_liquid
    columnar = _columnar_mask(final_solid, ever_liquid, equiaxed)
    equiaxed_track = equiaxed & track_solid
    track_count = max(int(np.count_nonzero(track_solid)), 1)
    liquid_count = max(int(np.count_nonzero(ever_liquid)), 1)
    fired_valid = fired[: stencil.num_sites]
    written_valid = np.asarray(written[: stencil.num_sites], dtype=bool)
    event_temperature_valid = np.asarray(
        event_temperature[: stencil.num_sites]
    )[fired_valid]
    event_q_valid = np.asarray(event_q[: stencil.num_sites])[fired_valid]
    liquidus = float(problem["config"].nucleation.liquidus_temperature)
    solidus = float(problem["config"].nucleation.solidus_temperature)
    mushy_events = (
        (event_temperature_valid >= solidus)
        & (event_temperature_valid < liquidus)
    )
    topology, topology_rows = cet_topology_metrics(
        equiaxed_track,
        columnar,
        track_solid,
        tuple(float(value) * 1000.0 for value in problem["config"].spacing[::-1]),
    )
    prefix = f"seed{problem['bank_seed']:02d}_{variant}"
    np.savez_compressed(
        numpy_dir / f"{prefix}.npz",
        q=q.astype(np.float32),
        phi=phi.astype(np.float32),
        dominant=dominant.astype(np.int16),
        ever_liquid=ever_liquid,
        equiaxed=equiaxed,
        columnar=columnar,
        event_step=np.asarray(event_step[: stencil.num_sites]),
        event_temperature_K=np.asarray(
            event_temperature[: stencil.num_sites]
        ),
        event_q=np.asarray(event_q[: stencil.num_sites]),
        event_written=np.asarray(written_valid),
        site_linear_indices=np.asarray(
            stencil.site_linear_indices[: stencil.num_sites]
        ),
    )
    event_rows = _event_rows(
        problem,
        variant,
        state,
        stencil,
        (event_step, event_temperature, event_q, written),
    )
    _write_csv(reports_dir / f"{prefix}_events.csv", event_rows)
    _write_csv(reports_dir / f"{prefix}_cet_sections.csv", topology_rows)
    event_count = int(np.count_nonzero(fired_valid))
    summary = {
        "variant": variant,
        "bank_seed": int(problem["bank_seed"]),
        **problem["bank_summary"],
        "fired_site_count": event_count,
        "captured_site_count": int(
            np.count_nonzero(
                np.asarray(state.hard.captured[: stencil.num_sites])
            )
        ),
        "written_event_count": int(
            np.count_nonzero(fired_valid & written_valid)
        ),
        "event_temperature_mean_K": (
            float(np.mean(event_temperature_valid)) if event_count else None
        ),
        "event_temperature_std_K": (
            float(np.std(event_temperature_valid)) if event_count else None
        ),
        "event_q_mean": (
            float(np.mean(event_q_valid)) if event_count else None
        ),
        "mushy_event_fraction": (
            float(np.mean(mushy_events)) if event_count else None
        ),
        "below_solidus_event_count": int(
            np.count_nonzero(event_temperature_valid < solidus)
        ),
        "maximum_first_batch_liquid_fraction": float(
            np.asarray(maximum_batch_fraction)
        ),
        "final_track_solid_fraction": float(
            np.count_nonzero(track_solid) / liquid_count
        ),
        "equiaxed_track_fraction": float(
            np.count_nonzero(equiaxed_track) / track_count
        ),
        "columnar_track_fraction": float(
            np.count_nonzero(columnar & track_solid) / track_count
        ),
        "equiaxed_columnar_contact_count": _contact_count(
            equiaxed_track, columnar
        ),
        "q_max": float(np.max(q)),
        "finite": bool(np.all(np.isfinite(eta))),
        "cet": topology,
    }
    return summary


def _comparison_rows(case_summaries):
    grouped = {}
    for row in case_summaries:
        grouped.setdefault(row["bank_seed"], {})[row["variant"]] = row
    comparisons = []
    for seed in sorted(grouped):
        variants = grouped[seed]
        if set(variants) != set(VARIANTS):
            continue
        current = variants[VARIANT_A]
        zhang = variants[VARIANT_B]
        comparisons.append(
            {
                "bank_seed": seed,
                "b_minus_a_fired_site_count": (
                    zhang["fired_site_count"] - current["fired_site_count"]
                ),
                "b_minus_a_event_temperature_mean_K": (
                    zhang["event_temperature_mean_K"]
                    - current["event_temperature_mean_K"]
                    if zhang["event_temperature_mean_K"] is not None
                    and current["event_temperature_mean_K"] is not None
                    else None
                ),
                "b_over_a_equiaxed_track_fraction": (
                    zhang["equiaxed_track_fraction"]
                    / max(current["equiaxed_track_fraction"], 1e-12)
                ),
                "b_minus_a_equiaxed_track_fraction": (
                    zhang["equiaxed_track_fraction"]
                    - current["equiaxed_track_fraction"]
                ),
                "a_cet_pass": current["cet"]["pass"],
                "b_cet_pass": zhang["cet"]["pass"],
                "b_minus_a_cet_band_um": (
                    zhang["cet"]["maximum_passing_band_um"]
                    - current["cet"]["maximum_passing_band_um"]
                ),
            }
        )
    return comparisons


def run(
    out_dir,
    bank_seeds=(0,),
    n_steps=N_STEPS,
    chunk=CHUNK,
    proposal_density_m3=PROPOSAL_DENSITY_M3,
    radius_um=RADIUS_UM,
    interface_width_um=INTERFACE_WIDTH_UM,
    kinetic_scale=KINETIC_SCALE,
    ac_substeps=AC_SUBSTEPS,
):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    n_steps = int(n_steps)
    chunk = int(chunk)
    if n_steps <= 0 or chunk <= 0 or n_steps % chunk != 0:
        raise ValueError("positive chunk must divide n_steps")
    bank_seeds = tuple(int(seed) for seed in bank_seeds)
    if not bank_seeds:
        raise ValueError("bank_seeds cannot be empty")
    reports_dir = out_dir / "reports"
    numpy_dir = out_dir / "numpy"
    reports_dir.mkdir(parents=True, exist_ok=True)
    numpy_dir.mkdir(parents=True, exist_ok=True)

    sphere = CompactSphereConfig(
        radius_um=radius_um,
        interface_width_um=interface_width_um,
        ac_substeps=ac_substeps,
    )
    m_g, kappa_g = compact_sphere_interface_parameters(interface_width_um)
    parameters = CompactSphereParameters(
        m_g=m_g,
        kappa_g=kappa_g,
        kinetic_scale=kinetic_scale,
        anisotropy_epsilon=0.0,
    )
    control_problem = build_compact_sphere_case0_problem(
        n_steps=n_steps,
        chunk=chunk,
        proposal_density_m3=0.0,
        sphere_config=sphere,
    )
    started = time.perf_counter()
    control_eta, _ = _run_control(control_problem, sphere, parameters)
    case_summaries = []
    for bank_seed in bank_seeds:
        problem = build_compact_sphere_case0_problem(
            n_steps=n_steps,
            chunk=chunk,
            bank_seed=bank_seed,
            proposal_density_m3=proposal_density_m3,
            sphere_config=sphere,
        )
        problem["bank_seed"] = bank_seed
        for variant in VARIANTS:
            result, stencil = _run_population(
                problem, sphere, parameters, variant
            )
            case_summaries.append(
                _summarize_case(
                    problem,
                    variant,
                    result,
                    stencil,
                    np.asarray(control_eta),
                    numpy_dir,
                    reports_dir,
                )
            )
    comparisons = _comparison_rows(case_summaries)
    _write_csv(
        reports_dir / "cases.csv",
        [
            {key: value for key, value in row.items() if key != "cet"}
            for row in case_summaries
        ],
    )
    _write_csv(reports_dir / "comparisons.csv", comparisons)
    report = {
        "task": "LPBF compact-sphere Zhang-trigger A/B probe",
        "complete": True,
        "execution_pass": bool(
            all(row["finite"] and row["q_max"] <= 1.0 + 1e-5 for row in case_summaries)
        ),
        "variants": {
            VARIANT_A: (
                "production trigger using melting_temperature - T"
            ),
            VARIANT_B: (
                "liquidus_temperature - T during cooling in the "
                "thermal mushy zone, followed by immediate implantation"
            ),
        },
        "claim_boundary": (
            "This isolates trigger timing in the existing LPBF model. It "
            "does not add constitutional undercooling, recalibrate the "
            "Gaussian distribution, or introduce a persistent embryo field."
        ),
        "bank_seeds": list(bank_seeds),
        "n_steps": n_steps,
        "chunk": chunk,
        "proposal_density_m3": proposal_density_m3,
        "mean_undercooling_K": parameters.mean_undercooling_K,
        "std_undercooling_K": parameters.std_undercooling_K,
        "radius_um": radius_um,
        "interface_width_um": interface_width_um,
        "kinetic_scale": kinetic_scale,
        "ac_substeps": ac_substeps,
        "m_g": m_g,
        "kappa_g": kappa_g,
        "cases": case_summaries,
        "comparisons": comparisons,
        "elapsed_seconds": time.perf_counter() - started,
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
    }
    (reports_dir / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)
    if not report["execution_pass"]:
        raise SystemExit(6)
    return report


def _parse_seeds(value):
    return tuple(int(item.strip()) for item in value.split(",") if item.strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--bank-seeds", default="0")
    parser.add_argument("--n-steps", type=int, default=N_STEPS)
    parser.add_argument("--chunk", type=int, default=CHUNK)
    parser.add_argument(
        "--proposal-density-m3", type=float, default=PROPOSAL_DENSITY_M3
    )
    parser.add_argument("--radius-um", type=float, default=RADIUS_UM)
    parser.add_argument(
        "--interface-width-um", type=float, default=INTERFACE_WIDTH_UM
    )
    parser.add_argument(
        "--kinetic-scale", type=float, default=KINETIC_SCALE
    )
    parser.add_argument("--ac-substeps", type=int, default=AC_SUBSTEPS)
    arguments = parser.parse_args()
    arguments.bank_seeds = _parse_seeds(arguments.bank_seeds)
    run(**vars(arguments))


if __name__ == "__main__":
    main()
