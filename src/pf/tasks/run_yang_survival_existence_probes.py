"""Run isolated zeta-assisted nucleus survival existence probes.

D0 co-implants the current compact eta embryo with zeta=1 on its actual
written support. D1 uses the Yang2021 phase/grain energy ratio, liquidus
phase center, theta=21, and a one-cell nucleus at the liquid/solid interface.
D2 keeps the D1 phase model and trigger but uses the fixed 8 um compact
embryo with the existing q<0.1 per-cell write rule.
D3 changes only that per-cell rule to q<0.9 so the interface-centered compact
embryo is actually written; it remains a hard-forward existence probe.
None of the probes is connected to the default solver.
"""
import argparse
import csv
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
from src.pf.gaussian_nucleation.compact_sphere.config import (
    CompactSphereParameters,
    compact_sphere_interface_parameters,
)
from src.pf.gaussian_nucleation.compact_sphere.implantation import (
    apply_compact_spheres,
)
from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    build_compact_sphere_stencil,
)
from src.pf.gaussian_nucleation.compact_sphere.threshold import (
    initialize_lifecycle,
    truncated_gaussian_undercooling,
)
from src.pf.independent_zeta.calibration import calibrate_L_p
from src.pf.independent_zeta.model import (
    IndependentZetaParameters,
    IndependentZetaState,
    algebraic_phase,
    make_independent_zeta_integrator,
)
from src.pf.tasks.probe_compact_sphere_zhang_trigger_ab import (
    liquidus_mushy_event_step,
)
from src.pf.tasks.run_independent_cet_probes import (
    AC_SUBSTEPS,
    CHUNK,
    INTERFACE_WIDTH_UM,
    KINETIC_SCALE,
    N_STEPS,
    POST_STEPS,
    PROPOSAL_DENSITY_M3,
    _descendant_mask,
    _one_site_bank,
    _parameters,
    _sphere,
    select_sites,
)


PROBE_D0 = "d0_eta_zeta_coimplant"
PROBE_D1 = "d1_yang2021_interface_cell"
PROBE_D2 = "d2_yang2021_interface_compact"
PROBE_D3 = "d3_yang2021_interface_compact_q0p9"
PROBES = (PROBE_D0, PROBE_D1, PROBE_D2, PROBE_D3)
TERMINAL_NAMES = {0: "unresolved", 1: "implanted", 2: "captured"}
YANG_PHASE_BETA = 21.0
YANG_GAMMA_P = 1.0
YANG_MG_OVER_MP = 2.0
INTERFACE_Q_MIN = 0.1
INTERFACE_Q_MAX = 0.9


class D0State(NamedTuple):
    eta: jax.Array
    zeta: jax.Array
    temperature_prev: jax.Array
    hard: object
    soft: object


class D1State(NamedTuple):
    eta: jax.Array
    zeta: jax.Array
    temperature_prev: jax.Array
    ever_thermally_molten: jax.Array
    fired: jax.Array
    captured: jax.Array


class ProbeDiagnostics(NamedTuple):
    q_before: jax.Array
    event_now: jax.Array
    captured_now: jax.Array
    write_hard: jax.Array
    event_weight: jax.Array
    zeta_before_write: jax.Array
    zeta_after_write: jax.Array


class ProbeMetadata(NamedTuple):
    decision_step: jax.Array
    terminal_code: jax.Array
    event_temperature: jax.Array
    event_q_center: jax.Array
    q_event: jax.Array
    zeta_before_event: jax.Array
    zeta_after_event: jax.Array
    written_support: jax.Array


def yang_interface_decision(
    q_site,
    previous_temperature,
    current_temperature,
    valid,
    ever_thermally_molten,
    fired,
    captured,
    critical_undercooling,
    liquidus_temperature,
):
    """Return one-shot Yang-style interface implantation/capture decisions."""
    ever_molten = ever_thermally_molten | (
        valid & (current_temperature > liquidus_temperature)
    )
    available = valid & ever_molten & (~fired) & (~captured)
    cooling_below_liquidus = (
        (current_temperature < previous_temperature)
        & (current_temperature < liquidus_temperature)
    )
    threshold_met = (
        liquidus_temperature - current_temperature
        >= critical_undercooling
    )
    event = (
        available
        & cooling_below_liquidus
        & threshold_met
        & (q_site >= INTERFACE_Q_MIN)
        & (q_site < INTERFACE_Q_MAX)
    )
    captured_now = (
        available
        & cooling_below_liquidus
        & threshold_met
        & (~event)
        & (q_site >= INTERFACE_Q_MAX)
    )
    return ever_molten, event, captured_now


def _make_d0_stepper(model, bank, sphere, zeta_parameters):
    stencil = build_compact_sphere_stencil(model, bank, sphere)
    integrate = make_independent_zeta_integrator(
        model, sphere, 1533.0, dynamic=True, phase_beta=100.0
    )
    critical = truncated_gaussian_undercooling(
        stencil.threshold_uniform, 12.0, 6.0
    )

    def initialize(initial_eta, initial_temperature):
        temperature = jnp.reshape(initial_temperature, (-1,))
        hard, soft = initialize_lifecycle(stencil, initial_eta.dtype)
        return D0State(
            eta=initial_eta,
            zeta=algebraic_phase(temperature, 1533.0).astype(initial_eta.dtype),
            temperature_prev=temperature,
            hard=hard,
            soft=soft,
        )

    def step(state, temperature, parameters):
        eta_ac, zeta_ac = integrate(
            state.eta,
            state.zeta,
            state.temperature_prev,
            temperature,
            parameters,
            zeta_parameters,
        )
        hard, soft, threshold = liquidus_mushy_event_step(
            eta_ac,
            state.temperature_prev,
            temperature,
            state.hard,
            state.soft,
            critical,
            stencil,
            model,
            sphere,
        )
        eta_next, _, implantation = apply_compact_spheres(
            eta_ac,
            threshold.event_hard,
            jnp.zeros_like(threshold.event_soft),
            stencil,
            sphere,
        )
        actual_support = (
            (implantation.event_weight > 0.0) & implantation.write_hard
        )
        zeta_next = jnp.where(actual_support, 1.0, zeta_ac)
        return D0State(
            eta=eta_next,
            zeta=zeta_next,
            temperature_prev=jnp.reshape(temperature, (-1,)),
            hard=hard,
            soft=soft,
        ), ProbeDiagnostics(
            q_before=threshold.q,
            event_now=threshold.event_hard,
            captured_now=threshold.captured_now,
            write_hard=implantation.write_hard,
            event_weight=implantation.event_weight,
            zeta_before_write=zeta_ac,
            zeta_after_write=zeta_next,
        )

    return initialize, step, stencil


def _make_d1_stepper(model, bank, sphere, zeta_parameters):
    stencil = build_compact_sphere_stencil(model, bank, sphere)
    integrate = make_independent_zeta_integrator(
        model,
        sphere,
        1609.0,
        dynamic=True,
        phase_beta=YANG_PHASE_BETA,
    )
    critical = truncated_gaussian_undercooling(
        stencil.threshold_uniform, 12.0, 6.0
    )
    site_index = stencil.site_linear_indices[0]
    orientation = stencil.orientations[0]

    def initialize(initial_eta, initial_temperature):
        temperature = jnp.reshape(initial_temperature, (-1,))
        false = jnp.zeros((stencil.num_padded_sites,), dtype=bool)
        return D1State(
            eta=initial_eta,
            zeta=algebraic_phase(
                temperature, 1609.0, beta=YANG_PHASE_BETA
            ).astype(initial_eta.dtype),
            temperature_prev=temperature,
            ever_thermally_molten=false,
            fired=false,
            captured=false,
        )

    def step(state, temperature, parameters):
        eta_ac, zeta_next = integrate(
            state.eta,
            state.zeta,
            state.temperature_prev,
            temperature,
            parameters,
            zeta_parameters,
        )
        q_dense = jnp.sum(eta_ac**2, axis=1)
        previous = jnp.reshape(state.temperature_prev, (-1,))[
            stencil.site_linear_indices
        ]
        current = jnp.reshape(temperature, (-1))[
            stencil.site_linear_indices
        ]
        ever_molten, event, captured_now = yang_interface_decision(
            q_dense[stencil.site_linear_indices],
            previous,
            current,
            stencil.site_valid,
            state.ever_thermally_molten,
            state.fired,
            state.captured,
            critical,
            jnp.asarray(model.nucleation.liquidus_temperature, eta_ac.dtype),
        )

        def implant(values):
            values = values.at[site_index, :].set(0.0)
            return values.at[site_index, orientation].set(1.0)

        eta_next = jax.lax.cond(event[0], implant, lambda values: values, eta_ac)
        event_weight = jnp.zeros((stencil.num_cells,), eta_ac.dtype).at[
            site_index
        ].set(event[0].astype(eta_ac.dtype))
        write_hard = jnp.zeros((stencil.num_cells,), dtype=bool).at[
            site_index
        ].set(event[0])
        return D1State(
            eta=eta_next,
            zeta=zeta_next,
            temperature_prev=jnp.reshape(temperature, (-1,)),
            ever_thermally_molten=ever_molten,
            fired=state.fired | event,
            captured=state.captured | captured_now,
        ), ProbeDiagnostics(
            q_before=q_dense,
            event_now=event,
            captured_now=captured_now,
            write_hard=write_hard,
            event_weight=event_weight,
            zeta_before_write=zeta_next,
            zeta_after_write=zeta_next,
        )

    return initialize, step, stencil


def _make_d2_stepper(
    model,
    bank,
    sphere,
    zeta_parameters,
    *,
    q_write_max=None,
):
    stencil = build_compact_sphere_stencil(model, bank, sphere)
    integrate = make_independent_zeta_integrator(
        model,
        sphere,
        1609.0,
        dynamic=True,
        phase_beta=YANG_PHASE_BETA,
    )
    critical = truncated_gaussian_undercooling(
        stencil.threshold_uniform, 12.0, 6.0
    )
    implantation_sphere = (
        sphere
        if q_write_max is None
        else sphere._replace(q_write_max=float(q_write_max))
    )

    def initialize(initial_eta, initial_temperature):
        temperature = jnp.reshape(initial_temperature, (-1,))
        false = jnp.zeros((stencil.num_padded_sites,), dtype=bool)
        return D1State(
            eta=initial_eta,
            zeta=algebraic_phase(
                temperature, 1609.0, beta=YANG_PHASE_BETA
            ).astype(initial_eta.dtype),
            temperature_prev=temperature,
            ever_thermally_molten=false,
            fired=false,
            captured=false,
        )

    def step(state, temperature, parameters):
        eta_ac, zeta_next = integrate(
            state.eta,
            state.zeta,
            state.temperature_prev,
            temperature,
            parameters,
            zeta_parameters,
        )
        q_dense = jnp.sum(eta_ac**2, axis=1)
        previous = jnp.reshape(state.temperature_prev, (-1,))[
            stencil.site_linear_indices
        ]
        current = jnp.reshape(temperature, (-1))[
            stencil.site_linear_indices
        ]
        ever_molten, event, captured_now = yang_interface_decision(
            q_dense[stencil.site_linear_indices],
            previous,
            current,
            stencil.site_valid,
            state.ever_thermally_molten,
            state.fired,
            state.captured,
            critical,
            jnp.asarray(model.nucleation.liquidus_temperature, eta_ac.dtype),
        )
        eta_next, _, implantation = apply_compact_spheres(
            eta_ac,
            event,
            jnp.zeros_like(event, dtype=eta_ac.dtype),
            stencil,
            implantation_sphere,
        )
        return D1State(
            eta=eta_next,
            zeta=zeta_next,
            temperature_prev=jnp.reshape(temperature, (-1,)),
            ever_thermally_molten=ever_molten,
            fired=state.fired | event,
            captured=state.captured | captured_now,
        ), ProbeDiagnostics(
            q_before=q_dense,
            event_now=event,
            captured_now=captured_now,
            write_hard=implantation.write_hard,
            event_weight=implantation.event_weight,
            zeta_before_write=zeta_next,
            zeta_after_write=zeta_next,
        )

    return initialize, step, stencil


def _make_control_stepper(
    model,
    sphere,
    center_temperature_K,
    phase_beta,
    zeta_parameters,
):
    integrate = make_independent_zeta_integrator(
        model,
        sphere,
        center_temperature_K,
        dynamic=True,
        phase_beta=phase_beta,
    )

    def initialize(initial_eta, initial_temperature):
        temperature = jnp.reshape(initial_temperature, (-1,))
        return IndependentZetaState(
            eta=initial_eta,
            zeta=algebraic_phase(
                temperature, center_temperature_K, beta=phase_beta
            ).astype(initial_eta.dtype),
            temperature_prev=temperature,
        )

    def step(state, temperature, parameters):
        eta, zeta = integrate(
            state.eta,
            state.zeta,
            state.temperature_prev,
            temperature,
            parameters,
            zeta_parameters,
        )
        return IndependentZetaState(
            eta=eta,
            zeta=zeta,
            temperature_prev=jnp.reshape(temperature, (-1,)),
        )

    return initialize, step


def _empty_metadata(cells, dtype):
    return ProbeMetadata(
        decision_step=jnp.asarray(-1, dtype=jnp.int32),
        terminal_code=jnp.asarray(0, dtype=jnp.int32),
        event_temperature=jnp.asarray(jnp.nan, dtype=dtype),
        event_q_center=jnp.asarray(jnp.nan, dtype=dtype),
        q_event=jnp.full((cells,), jnp.nan, dtype=dtype),
        zeta_before_event=jnp.full((cells,), jnp.nan, dtype=dtype),
        zeta_after_event=jnp.full((cells,), jnp.nan, dtype=dtype),
        written_support=jnp.zeros((cells,), dtype=bool),
    )


def _run_site(
    problem,
    site,
    probe,
    sphere,
    parameters,
    zeta_parameters,
    numpy_dir,
):
    bank = _one_site_bank(problem["bank"], site["site_id"])
    if probe == PROBE_D0:
        initialize, treatment_step, stencil = _make_d0_stepper(
            problem["config"], bank, sphere, zeta_parameters
        )
        center, beta = 1533.0, 100.0
    elif probe == PROBE_D1:
        initialize, treatment_step, stencil = _make_d1_stepper(
            problem["config"], bank, sphere, zeta_parameters
        )
        center, beta = 1609.0, YANG_PHASE_BETA
    elif probe == PROBE_D2:
        initialize, treatment_step, stencil = _make_d2_stepper(
            problem["config"], bank, sphere, zeta_parameters
        )
        center, beta = 1609.0, YANG_PHASE_BETA
    elif probe == PROBE_D3:
        initialize, treatment_step, stencil = _make_d2_stepper(
            problem["config"],
            bank,
            sphere,
            zeta_parameters,
            q_write_max=INTERFACE_Q_MAX,
        )
        center, beta = 1609.0, YANG_PHASE_BETA
    else:
        raise ValueError(f"unknown probe {probe!r}")
    initialize_control, control_step = _make_control_stepper(
        problem["config"], sphere, center, beta, zeta_parameters
    )
    temperature_at_step = problem["temperature_at_step"]
    thermal = problem["thermal_parameters"]
    initial_temperature = temperature_at_step(0, thermal)
    treatment = initialize(problem["initial_eta"], initial_temperature)
    control = initialize_control(problem["initial_eta"], initial_temperature)
    metadata = _empty_metadata(treatment.eta.shape[0], treatment.eta.dtype)
    site_linear = int(site["linear_index"])

    def pair_step(treatment_state, control_state, values, step_id):
        temperature = temperature_at_step(step_id, thermal)
        treatment_next, diagnostic = treatment_step(
            treatment_state, temperature, parameters
        )
        control_next = control_step(control_state, temperature, parameters)
        implanted = jnp.any(diagnostic.event_now)
        captured = jnp.any(diagnostic.captured_now)
        decision = implanted | captured
        first = decision & (values.decision_step < 0)
        support_now = (diagnostic.event_weight > 0.0) & diagnostic.write_hard
        return treatment_next, control_next, ProbeMetadata(
            decision_step=jnp.where(first, step_id, values.decision_step),
            terminal_code=jnp.where(
                first, jnp.where(implanted, 1, 2), values.terminal_code
            ),
            event_temperature=jnp.where(
                first,
                jnp.reshape(temperature, (-1,))[site_linear],
                values.event_temperature,
            ),
            event_q_center=jnp.where(
                first, diagnostic.q_before[site_linear], values.event_q_center
            ),
            q_event=jnp.where(first, diagnostic.q_before, values.q_event),
            zeta_before_event=jnp.where(
                first, diagnostic.zeta_before_write, values.zeta_before_event
            ),
            zeta_after_event=jnp.where(
                first, diagnostic.zeta_after_write, values.zeta_after_event
            ),
            written_support=values.written_support | support_now,
        )

    pair_step_jit = jax.jit(pair_step)

    @jax.jit
    def run_chunk(treatment_state, control_state, values, step_start):
        def body(carry, offset):
            return pair_step(
                carry[0], carry[1], carry[2], step_start + offset + 1
            ), None

        return jax.lax.scan(
            body,
            (treatment_state, control_state, values),
            jnp.arange(CHUNK, dtype=jnp.int32),
        )[0]

    snapshots = {}
    step_start = 0
    while step_start < N_STEPS:
        start_values = treatment, control, metadata
        next_values = run_chunk(
            treatment,
            control,
            metadata,
            jnp.asarray(step_start, dtype=jnp.int32),
        )
        decision = int(np.asarray(jax.device_get(next_values[2].decision_step)))
        if decision < 0:
            treatment, control, metadata = next_values
            step_start += CHUNK
            continue
        treatment, control, metadata = start_values
        current_step = step_start
        target_stop = min(decision + max(POST_STEPS), N_STEPS)
        while current_step < target_stop:
            current_step += 1
            treatment, control, metadata = pair_step_jit(
                treatment,
                control,
                metadata,
                jnp.asarray(current_step, dtype=jnp.int32),
            )
            current_decision = int(
                np.asarray(jax.device_get(metadata.decision_step))
            )
            if current_decision >= 0:
                relative = current_step - current_decision
                if relative in POST_STEPS:
                    snapshots[relative] = jax.device_get(
                        (
                            treatment.eta,
                            treatment.zeta,
                            control.eta,
                            control.zeta,
                            metadata.written_support,
                        )
                    )
        break

    metadata_host = jax.device_get(metadata)
    shape = tuple(int(value) for value in problem["config"].grid_shape)
    orientation = int(site["orientation"])
    written_support = np.asarray(metadata_host.written_support, dtype=bool)
    counts = {}
    zeta_means = {}
    descendant_sections = []
    q_sections = []
    control_q_sections = []
    y_index = int(site["coordinate_zyx"][1])
    for relative in POST_STEPS:
        if relative not in snapshots:
            counts[str(relative)] = 0
            zeta_means[str(relative)] = None
            descendant_sections.append(np.zeros((shape[0], shape[2]), dtype=bool))
            q_sections.append(np.zeros((shape[0], shape[2]), dtype=np.float32))
            control_q_sections.append(
                np.zeros((shape[0], shape[2]), dtype=np.float32)
            )
            continue
        eta, zeta, control_eta, _, support = snapshots[relative]
        descendant, q, control_q, _ = _descendant_mask(
            eta, control_eta, support, orientation, shape
        )
        counts[str(relative)] = int(np.count_nonzero(descendant))
        support = np.asarray(support, dtype=bool)
        zeta_means[str(relative)] = (
            float(np.mean(np.asarray(zeta)[support])) if np.any(support) else None
        )
        descendant_sections.append(descendant[:, y_index, :])
        q_sections.append(q[:, y_index, :].astype(np.float32))
        control_q_sections.append(control_q[:, y_index, :].astype(np.float32))

    prefix = f"{probe}_site{int(site['panel_index']):02d}"
    np.savez_compressed(
        numpy_dir / f"{prefix}.npz",
        relative_steps=np.asarray(POST_STEPS, dtype=np.int32),
        descendant_xz=np.asarray(descendant_sections, dtype=bool),
        q_xz=np.asarray(q_sections, dtype=np.float32),
        control_q_xz=np.asarray(control_q_sections, dtype=np.float32),
        written_support=written_support,
        site_coordinate_zyx=np.asarray(site["coordinate_zyx"], dtype=np.int32),
    )
    terminal_code = int(np.asarray(metadata_host.terminal_code))
    q_event = np.asarray(metadata_host.q_event)
    zeta_before = np.asarray(metadata_host.zeta_before_event)
    zeta_after = np.asarray(metadata_host.zeta_after_event)
    support_valid = np.any(written_support) and np.all(np.isfinite(q_event))
    local_pass = bool(
        terminal_code == 1
        and counts["500"] > 0
        and counts["500"] >= counts["0"]
    )
    return {
        "probe": probe,
        "site_panel_index": int(site["panel_index"]),
        "clearance_class": site["clearance_class"],
        "site_id": int(site["site_id"]),
        "linear_index": site_linear,
        "coordinate_zyx": list(site["coordinate_zyx"]),
        "orientation": orientation,
        "threshold_uniform": float(site["threshold_uniform"]),
        "decision_step": int(np.asarray(metadata_host.decision_step)),
        "terminal": TERMINAL_NAMES[terminal_code],
        "event_temperature_K": (
            float(np.asarray(metadata_host.event_temperature))
            if terminal_code != 0
            else None
        ),
        "event_q_center": (
            float(np.asarray(metadata_host.event_q_center))
            if terminal_code != 0
            else None
        ),
        "written_cell_count": int(np.count_nonzero(written_support)),
        "event_support_q_mean": (
            float(np.mean(q_event[written_support])) if support_valid else None
        ),
        "event_support_zeta_before_mean": (
            float(np.mean(zeta_before[written_support]))
            if support_valid
            else None
        ),
        "event_support_zeta_after_mean": (
            float(np.mean(zeta_after[written_support]))
            if support_valid
            else None
        ),
        "descendant_visible_cell_count": counts,
        "support_zeta_mean": zeta_means,
        "survived_to_500": bool(counts["500"] > 0),
        "nonshrinking_to_500": bool(counts["500"] >= counts["0"]),
        "local_pass": local_pass,
        "finite": bool(
            all(
                np.all(np.isfinite(np.asarray(value)))
                for snapshot in snapshots.values()
                for value in snapshot[:4]
            )
        ),
    }


def _site_cooling_rate(problem, site, center_temperature_K):
    temperature_at_step = problem["temperature_at_step"]
    thermal = problem["thermal_parameters"]
    linear = int(site["linear_index"])

    def at(step):
        values = jax.device_get(temperature_at_step(int(step), thermal))
        return float(np.asarray(values).reshape(-1)[linear])

    event_step = int(site["event_step"])
    if at(event_step) > center_temperature_K:
        low, high = event_step, N_STEPS
    else:
        high = event_step
        low = max(0, high - CHUNK)
        while low > 0 and at(low) <= center_temperature_K:
            high = low
            low = max(0, low - CHUNK)
    if not (at(low) > center_temperature_K and at(high) <= center_temperature_K):
        raise RuntimeError(
            f"no downward {center_temperature_K:g} K crossing brackets the site"
        )
    while low + 1 < high:
        middle = (low + high) // 2
        if at(middle) > center_temperature_K:
            low = middle
        else:
            high = middle
    differences = [
        at(step - 1) - at(step)
        for step in range(max(1, high - 10), min(N_STEPS, high + 10))
        if at(step) < at(step - 1)
    ]
    if not differences:
        raise RuntimeError("no cooling samples around phase-center crossing")
    return float(np.median(differences)), int(high)


def _write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(out_dir):
    out_dir = Path(out_dir)
    if out_dir.exists():
        live_log = out_dir / "logs" / "run.log"
        existing_results = [
            path
            for path in out_dir.rglob("*")
            if path.is_file() and path != live_log
        ]
        if existing_results:
            raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    reports_dir = out_dir / "reports"
    numpy_dir = out_dir / "numpy"
    reports_dir.mkdir(parents=True, exist_ok=True)
    numpy_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    sphere = _sphere()
    eta_parameters = _parameters()
    problem = build_compact_sphere_case0_problem(
        n_steps=N_STEPS,
        chunk=CHUNK,
        bank_seed=0,
        proposal_density_m3=PROPOSAL_DENSITY_M3,
        sphere_config=sphere,
    )
    sites, candidates = select_sites(problem, sphere, eta_parameters)
    (reports_dir / "selected_sites.json").write_text(
        json.dumps({"sites": sites, "candidates": candidates}, indent=2),
        encoding="utf-8",
    )
    high_site = next(site for site in sites if site["clearance_class"] == "high")
    m_g, kappa_g = compact_sphere_interface_parameters(INTERFACE_WIDTH_UM)
    configurations = {
        PROBE_D0: {
            "center_temperature_K": 1533.0,
            "phase_beta": 100.0,
            "m_p": m_g,
            "kappa_p": kappa_g,
            "gamma_p": 1.0,
        },
        PROBE_D1: {
            "center_temperature_K": 1609.0,
            "phase_beta": YANG_PHASE_BETA,
            "m_p": m_g / YANG_MG_OVER_MP,
            "kappa_p": kappa_g,
            "gamma_p": YANG_GAMMA_P,
        },
        PROBE_D2: {
            "center_temperature_K": 1609.0,
            "phase_beta": YANG_PHASE_BETA,
            "m_p": m_g / YANG_MG_OVER_MP,
            "kappa_p": kappa_g,
            "gamma_p": YANG_GAMMA_P,
        },
        PROBE_D3: {
            "center_temperature_K": 1609.0,
            "phase_beta": YANG_PHASE_BETA,
            "m_p": m_g / YANG_MG_OVER_MP,
            "kappa_p": kappa_g,
            "gamma_p": YANG_GAMMA_P,
        },
    }
    calibrations = {}
    zeta_parameters = {}
    calibration_modes = {}
    for probe, configuration in configurations.items():
        if probe in (PROBE_D2, PROBE_D3):
            calibration = calibrations[PROBE_D1]
            calibrations[probe] = calibration
            calibration_modes[probe] = calibration_modes[PROBE_D1]
            if PROBE_D1 in zeta_parameters:
                zeta_parameters[probe] = zeta_parameters[PROBE_D1]
            (reports_dir / f"{probe}_calibration.json").write_text(
                json.dumps(calibration, indent=2), encoding="utf-8"
            )
            continue
        cooling, crossing = _site_cooling_rate(
            problem, high_site, configuration["center_temperature_K"]
        )
        calibration = calibrate_L_p(
            problem["config"],
            cooling,
            center_temperature_K=configuration["center_temperature_K"],
            phase_beta=configuration["phase_beta"],
            m_p=configuration["m_p"],
            kappa_p=configuration["kappa_p"],
            gamma_p=configuration["gamma_p"],
        )
        calibration["high_site_crossing_step"] = crossing
        calibrations[probe] = calibration
        (reports_dir / f"{probe}_calibration.json").write_text(
            json.dumps(calibration, indent=2), encoding="utf-8"
        )
        selected_L_p = calibration["selected_L_p"]
        if calibration["pass"]:
            calibration_modes[probe] = "velocity_matched"
        elif (
            calibration["best"]["eta_finite"]
            and calibration["best"]["zeta_finite"]
            and np.isfinite(calibration["best"]["relative_velocity_error"])
        ):
            selected_L_p = calibration["best"]["L_p"]
            calibration_modes[probe] = "fallback_best_stable"
        if selected_L_p is not None:
            zeta_parameters[probe] = IndependentZetaParameters(
                m_p=configuration["m_p"],
                kappa_p=configuration["kappa_p"],
                L_p=selected_L_p,
                gamma_p=configuration["gamma_p"],
            )

    rows = []
    high_results = {}
    for probe in PROBES:
        if probe not in zeta_parameters:
            continue
        row = _run_site(
            problem,
            high_site,
            probe,
            sphere,
            eta_parameters,
            zeta_parameters[probe],
            numpy_dir,
        )
        rows.append(row)
        high_results[probe] = row
        print(json.dumps({"high_site": row}), flush=True)

    expanded = []
    for probe, high_result in high_results.items():
        if not high_result["local_pass"]:
            continue
        expanded.append(probe)
        for site in sites:
            if site["clearance_class"] == "high":
                continue
            row = _run_site(
                problem,
                site,
                probe,
                sphere,
                eta_parameters,
                zeta_parameters[probe],
                numpy_dir,
            )
            rows.append(row)
            print(json.dumps({"expanded_site": row}), flush=True)

    gates = {}
    for probe in PROBES:
        cases = [row for row in rows if row["probe"] == probe]
        gates[probe] = {
            "calibration_pass": bool(calibrations[probe]["pass"]),
            "calibration_mode": calibration_modes.get(probe, "unusable"),
            "effective_L_p": (
                float(zeta_parameters[probe].L_p)
                if probe in zeta_parameters
                else None
            ),
            "high_site_pass": bool(
                high_results.get(probe, {}).get("local_pass", False)
            ),
            "expanded_to_three_sites": probe in expanded,
            "passing_site_count": int(sum(row["local_pass"] for row in cases)),
            "three_site_gate_pass": bool(
                len(cases) == 3 and sum(row["local_pass"] for row in cases) >= 2
            ),
        }
    report = {
        "task": "isolated zeta-assisted nucleus survival existence probes",
        "complete": True,
        "probes": list(PROBES),
        "sites": sites,
        "parameters": {
            "n_steps": N_STEPS,
            "post_steps": list(POST_STEPS),
            "proposal_density_m3": PROPOSAL_DENSITY_M3,
            "interface_width_um": INTERFACE_WIDTH_UM,
            "kinetic_scale": KINETIC_SCALE,
            "ac_substeps": AC_SUBSTEPS,
            "m_g": m_g,
            "kappa_g": kappa_g,
            "d0": configurations[PROBE_D0],
            "d1": {
                **configurations[PROBE_D1],
                "m_g_over_m_p": YANG_MG_OVER_MP,
                "interface_q_interval": [INTERFACE_Q_MIN, INTERFACE_Q_MAX],
                "nucleus_support": "one grid cell",
            },
            "d2": {
                **configurations[PROBE_D2],
                "m_g_over_m_p": YANG_MG_OVER_MP,
                "interface_q_interval": [INTERFACE_Q_MIN, INTERFACE_Q_MAX],
                "nucleus_support": "fixed 8 um compact sphere",
                "per_cell_write_rule": "q < 0.1",
            },
            "d3": {
                **configurations[PROBE_D3],
                "m_g_over_m_p": YANG_MG_OVER_MP,
                "interface_q_interval": [INTERFACE_Q_MIN, INTERFACE_Q_MAX],
                "nucleus_support": "fixed 8 um compact sphere",
                "per_cell_write_rule": "q < 0.9",
                "gradient_mode": "hard-forward survival only",
            },
        },
        "calibrations": calibrations,
        "calibration_modes": calibration_modes,
        "cases": rows,
        "gates": gates,
        "full_population_executed": False,
        "full_population_reason": (
            "existence probe only; population upgrade requires review of the "
            "high-clearance and conditional three-site survival results"
        ),
        "elapsed_seconds": time.perf_counter() - started,
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
    }
    (reports_dir / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    _write_csv(reports_dir / "cases.csv", rows)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    arguments = parser.parse_args()
    run(arguments.out_dir)


if __name__ == "__main__":
    main()
