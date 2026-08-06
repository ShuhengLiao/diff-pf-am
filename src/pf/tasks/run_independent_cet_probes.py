"""Run the hard-forward delayed-embryo and independent-zeta CET probes."""
import argparse
import csv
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
from src.pf.gaussian_nucleation.compact_sphere.bank import CompactSphereBank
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
from src.pf.gaussian_nucleation.compact_sphere.state import CompactSpherePFState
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
    VARIANT_A,
    VARIANT_B,
    _run_population,
    liquidus_mushy_event_step,
    make_trigger_stepper,
)
from src.pf.tasks.run_compact_sphere_cet_domain_threshold_sweep import (
    cet_topology_metrics,
)
from src.pf.tasks.run_compact_sphere_stage_c_indicator_sweep import (
    SOLID_PHI_MIN,
    solid_phase_indicator,
)
from src.pf.tasks.run_compact_sphere_stage_e import (
    _columnar_mask,
    _equiaxed_mask,
)
from src.pf.tasks.run_compact_sphere_delayed_embryo_probe import (
    make_delayed_embryo_stepper,
)


VARIANT_C = "c_delayed_embryo_1533K"
VARIANT_Z1 = "z1_dynamic_1533K"
VARIANT_Z2 = "z2_algebraic_1609K"
VARIANT_Z3 = "z3_dynamic_1609K"
LOCAL_VARIANTS = (
    VARIANT_A,
    VARIANT_B,
    VARIANT_C,
    VARIANT_Z1,
    VARIANT_Z2,
    VARIANT_Z3,
)
VARIANT_LABELS = {
    VARIANT_A: "A",
    VARIANT_B: "B / Z0",
    VARIANT_C: "C",
    VARIANT_Z1: "Z1",
    VARIANT_Z2: "Z2",
    VARIANT_Z3: "Z3",
}

N_STEPS = 10000
CHUNK = 50
POST_STEPS = (0, 50, 200, 500)
PROPOSAL_DENSITY_M3 = 1.0e14
RADIUS_UM = 8.0
INTERFACE_WIDTH_UM = 4.0
KINETIC_SCALE = 4.0
AC_SUBSTEPS = 4
Q_VISIBLE_MIN = 0.5
TARGET_INCREMENT_MIN = 0.05
BASELINE_IOU_MIN = 0.95
BASELINE_TRACK_FRACTION_MAX_DELTA = 0.02
BASELINE_FRONT_OFFSET_MAX_UM = 4.0


class ZetaNucleationState(NamedTuple):
    eta: jax.Array
    zeta: jax.Array
    temperature_prev: jax.Array
    hard: object
    soft: object


class StandardDiagnostics(NamedTuple):
    q: jax.Array
    activated_now: jax.Array
    implanted_now: jax.Array
    captured_now: jax.Array
    preempted_now: jax.Array
    write_hard: jax.Array
    event_weight: jax.Array


class ProbeMetadata(NamedTuple):
    activation_step: jax.Array
    implant_step: jax.Array
    decision_step: jax.Array
    terminal_code: jax.Array
    activation_temperature: jax.Array
    implant_temperature: jax.Array
    activation_q_center: jax.Array
    implant_q_center: jax.Array
    activation_q_field: jax.Array
    implant_q_field: jax.Array
    written_support: jax.Array


def _write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _finite_host_float(value):
    result = float(np.asarray(value))
    return result if np.isfinite(result) else None


def _parameters():
    m_g, kappa_g = compact_sphere_interface_parameters(INTERFACE_WIDTH_UM)
    return CompactSphereParameters(
        m_g=m_g,
        kappa_g=kappa_g,
        kinetic_scale=KINETIC_SCALE,
        anisotropy_epsilon=0.0,
    )


def _sphere():
    return CompactSphereConfig(
        radius_um=RADIUS_UM,
        interface_width_um=INTERFACE_WIDTH_UM,
        ac_substeps=AC_SUBSTEPS,
    )


def _one_site_bank(bank, site_id):
    index = int(site_id)
    return CompactSphereBank(
        site_linear_indices=bank.site_linear_indices[index : index + 1],
        threshold_uniform=bank.threshold_uniform[index : index + 1],
        orientations=bank.orientations[index : index + 1],
        priority=bank.priority[index : index + 1],
        proposal_count=1,
        accepted_count=1,
        proposal_density_m3=float(bank.proposal_density_m3),
        reference_proposal_density_m3=float(bank.reference_proposal_density_m3),
        effective_density_m3=float(bank.effective_density_m3),
        minimum_center_spacing_um=float(bank.minimum_center_spacing_um),
    )


def _standard_immediate(diagnostic):
    event = diagnostic.threshold.event_hard
    return StandardDiagnostics(
        q=diagnostic.threshold.q,
        activated_now=event,
        implanted_now=event,
        captured_now=diagnostic.threshold.captured_now,
        preempted_now=jnp.zeros_like(event),
        write_hard=diagnostic.implantation.write_hard,
        event_weight=diagnostic.implantation.event_weight,
    )


def _standard_delayed(diagnostic):
    return StandardDiagnostics(
        q=diagnostic.q,
        activated_now=diagnostic.activated_now,
        implanted_now=diagnostic.implanted_now,
        captured_now=diagnostic.captured_now,
        preempted_now=diagnostic.preempted_now,
        write_hard=diagnostic.support_write_hard,
        event_weight=diagnostic.support_event_weight,
    )


def _make_zeta_nucleation_stepper(
    model,
    bank,
    sphere,
    center_temperature_K,
    dynamic,
    zeta_parameters,
):
    stencil = build_compact_sphere_stencil(model, bank, sphere)
    integrate = make_independent_zeta_integrator(
        model, sphere, center_temperature_K, dynamic=dynamic
    )
    critical = truncated_gaussian_undercooling(
        stencil.threshold_uniform, 12.0, 6.0
    )

    def initialize(initial_eta, initial_temperature):
        hard, soft = initialize_lifecycle(stencil, initial_eta.dtype)
        temperature = jnp.reshape(initial_temperature, (-1,))
        return ZetaNucleationState(
            eta=initial_eta,
            zeta=algebraic_phase(temperature, center_temperature_K).astype(
                initial_eta.dtype
            ),
            temperature_prev=temperature,
            hard=hard,
            soft=soft,
        )

    def step(state, temperature_next, parameters):
        eta_ac, zeta_next = integrate(
            state.eta,
            state.zeta,
            state.temperature_prev,
            temperature_next,
            parameters,
            zeta_parameters,
        )
        hard, soft, threshold = liquidus_mushy_event_step(
            eta_ac,
            state.temperature_prev,
            temperature_next,
            state.hard,
            state.soft,
            critical,
            stencil,
            model,
            sphere,
        )
        zeros = jnp.zeros_like(threshold.event_soft)
        eta_hard, _, implantation = apply_compact_spheres(
            eta_ac,
            threshold.event_hard,
            zeros,
            stencil,
            sphere,
        )
        state_next = ZetaNucleationState(
            eta=eta_hard,
            zeta=zeta_next,
            temperature_prev=jnp.reshape(temperature_next, (-1,)),
            hard=hard,
            soft=soft,
        )
        return state_next, StandardDiagnostics(
            q=threshold.q,
            activated_now=threshold.event_hard,
            implanted_now=threshold.event_hard,
            captured_now=threshold.captured_now,
            preempted_now=jnp.zeros_like(threshold.event_hard),
            write_hard=implantation.write_hard,
            event_weight=implantation.event_weight,
        )

    return initialize, step, stencil


def _make_variant_stepper(
    problem,
    bank,
    sphere,
    variant,
    zeta_parameters,
):
    model = problem["config"]
    if variant in (VARIANT_A, VARIANT_B):
        initialize, raw_step, stencil = make_trigger_stepper(
            model, bank, sphere, variant
        )

        def step(state, temperature, parameters):
            state_next, diagnostic = raw_step(state, temperature, parameters)
            return state_next, _standard_immediate(diagnostic)

        return initialize, step, stencil
    if variant == VARIANT_C:
        initialize, raw_step, stencil = make_delayed_embryo_stepper(
            model, bank, sphere
        )

        def step(state, temperature, parameters):
            state_next, diagnostic = raw_step(state, temperature, parameters)
            return state_next, _standard_delayed(diagnostic)

        return initialize, step, stencil
    center = 1533.0 if variant == VARIANT_Z1 else 1609.0
    dynamic = variant in (VARIANT_Z1, VARIANT_Z3)
    return _make_zeta_nucleation_stepper(
        model,
        bank,
        sphere,
        center,
        dynamic,
        zeta_parameters,
    )


def _make_control_stepper(problem, sphere, variant, zeta_parameters):
    model = problem["config"]
    center = 1609.0 if variant in (VARIANT_Z2, VARIANT_Z3) else 1533.0
    dynamic = variant in (VARIANT_Z1, VARIANT_Z3)
    integrate = make_independent_zeta_integrator(
        model, sphere, center, dynamic=dynamic
    )

    def initialize(initial_eta, initial_temperature):
        temperature = jnp.reshape(initial_temperature, (-1,))
        return IndependentZetaState(
            eta=initial_eta,
            zeta=algebraic_phase(temperature, center).astype(initial_eta.dtype),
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
        activation_step=jnp.asarray(-1, dtype=jnp.int32),
        implant_step=jnp.asarray(-1, dtype=jnp.int32),
        decision_step=jnp.asarray(-1, dtype=jnp.int32),
        terminal_code=jnp.asarray(0, dtype=jnp.int32),
        activation_temperature=jnp.asarray(jnp.nan, dtype=dtype),
        implant_temperature=jnp.asarray(jnp.nan, dtype=dtype),
        activation_q_center=jnp.asarray(jnp.nan, dtype=dtype),
        implant_q_center=jnp.asarray(jnp.nan, dtype=dtype),
        activation_q_field=jnp.full((cells,), jnp.nan, dtype=dtype),
        implant_q_field=jnp.full((cells,), jnp.nan, dtype=dtype),
        written_support=jnp.zeros((cells,), dtype=bool),
    )


def _descendant_mask(eta, control_eta, support, orientation, shape):
    eta = np.asarray(eta)
    control_eta = np.asarray(control_eta)
    q = np.sum(eta**2, axis=1).reshape(shape)
    control_q = np.sum(control_eta**2, axis=1).reshape(shape)
    dominant = np.argmax(eta, axis=1).reshape(shape)
    increment = (
        eta[:, orientation] ** 2 - control_eta[:, orientation] ** 2
    ).reshape(shape)
    candidate = (
        (q >= Q_VISIBLE_MIN)
        & (dominant == int(orientation))
        & (increment > TARGET_INCREMENT_MIN)
    )
    labels, _ = ndimage.label(
        candidate, structure=ndimage.generate_binary_structure(3, 1)
    )
    source_labels = np.unique(labels[np.asarray(support, dtype=bool).reshape(shape)])
    source_labels = source_labels[source_labels > 0]
    descendant = np.isin(labels, source_labels)
    return descendant, q, control_q, dominant


def _front_metrics(q_field, support, shape, spacing_zyx_um):
    values = np.asarray(q_field)
    if not np.all(np.isfinite(values)):
        return {
            "minimum_support_distance_um_to_q_ge_0p1": None,
            "minimum_support_distance_um_to_q_ge_0p5": None,
        }
    q = values.reshape(shape)
    support = np.asarray(support, dtype=bool).reshape(shape)
    result = {}
    for threshold in (0.1, 0.5):
        distance = ndimage.distance_transform_edt(
            q < threshold, sampling=spacing_zyx_um
        )
        name = str(threshold).replace(".", "p")
        result[f"minimum_support_distance_um_to_q_ge_{name}"] = (
            float(np.min(distance[support])) if np.any(support) else None
        )
    return result


def _support_q_metrics(q_field, support, prefix):
    values = np.asarray(q_field)
    support = np.asarray(support, dtype=bool)
    selected = values[support]
    if selected.size == 0 or not np.all(np.isfinite(selected)):
        return {
            f"{prefix}_support_q_min": None,
            f"{prefix}_support_q_mean": None,
            f"{prefix}_support_q_max": None,
        }
    return {
        f"{prefix}_support_q_min": float(np.min(selected)),
        f"{prefix}_support_q_mean": float(np.mean(selected)),
        f"{prefix}_support_q_max": float(np.max(selected)),
    }


def _run_single_site(
    problem,
    site,
    variant,
    sphere,
    parameters,
    zeta_parameters,
    numpy_dir,
):
    bank = _one_site_bank(problem["bank"], site["site_id"])
    initialize, treatment_step, stencil = _make_variant_stepper(
        problem, bank, sphere, variant, zeta_parameters
    )
    initialize_control, control_step = _make_control_stepper(
        problem, sphere, variant, zeta_parameters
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
        activated = jnp.any(diagnostic.activated_now)
        implanted = jnp.any(diagnostic.implanted_now)
        captured = jnp.any(diagnostic.captured_now)
        preempted = jnp.any(diagnostic.preempted_now)
        decision = implanted | captured | preempted
        temperature_site = jnp.reshape(temperature, (-1,))[site_linear]
        q_site = diagnostic.q[site_linear]
        activation_first = activated & (values.activation_step < 0)
        implant_first = implanted & (values.implant_step < 0)
        decision_first = decision & (values.decision_step < 0)
        written_now = (diagnostic.event_weight > 0.0) & diagnostic.write_hard
        terminal = jnp.where(
            implanted,
            1,
            jnp.where(captured, 2, jnp.where(preempted, 3, values.terminal_code)),
        )
        values_next = ProbeMetadata(
            activation_step=jnp.where(
                activation_first, step_id, values.activation_step
            ),
            implant_step=jnp.where(implant_first, step_id, values.implant_step),
            decision_step=jnp.where(
                decision_first, step_id, values.decision_step
            ),
            terminal_code=jnp.where(decision_first, terminal, values.terminal_code),
            activation_temperature=jnp.where(
                activation_first, temperature_site, values.activation_temperature
            ),
            implant_temperature=jnp.where(
                implant_first, temperature_site, values.implant_temperature
            ),
            activation_q_center=jnp.where(
                activation_first, q_site, values.activation_q_center
            ),
            implant_q_center=jnp.where(
                implant_first, q_site, values.implant_q_center
            ),
            activation_q_field=jnp.where(
                activation_first, diagnostic.q, values.activation_q_field
            ),
            implant_q_field=jnp.where(
                implant_first, diagnostic.q, values.implant_q_field
            ),
            written_support=values.written_support | written_now,
        )
        return treatment_next, control_next, values_next

    pair_step_jit = jax.jit(pair_step)

    @jax.jit
    def run_chunk(treatment_state, control_state, values, step_start):
        def body(carry, offset):
            return (
                pair_step(
                    carry[0],
                    carry[1],
                    carry[2],
                    step_start + offset + 1,
                ),
                None,
            )

        return jax.lax.scan(
            body,
            (treatment_state, control_state, values),
            jnp.arange(CHUNK, dtype=jnp.int32),
        )[0]

    snapshots = {}
    step_start = 0
    while step_start < N_STEPS:
        treatment_start, control_start, metadata_start = treatment, control, metadata
        treatment_next, control_next, metadata_next = run_chunk(
            treatment,
            control,
            metadata,
            jnp.asarray(step_start, dtype=jnp.int32),
        )
        decision = int(np.asarray(jax.device_get(metadata_next.decision_step)))
        if decision < 0:
            treatment, control, metadata = treatment_next, control_next, metadata_next
            step_start += CHUNK
            continue

        treatment, control, metadata = (
            treatment_start,
            control_start,
            metadata_start,
        )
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
                        (treatment.eta, control.eta, metadata.written_support)
                    )
        break

    metadata_host = jax.device_get(metadata)
    decision_step = int(np.asarray(metadata_host.decision_step))
    intended_support = np.zeros((stencil.num_cells,), dtype=bool)
    targets = np.asarray(stencil.target_cell_indices[0])
    valid = np.asarray(stencil.target_valid[0], dtype=bool)
    weights = np.asarray(stencil.kernel_weights[0])
    intended_support[targets[valid]] = True
    dense_weights = np.zeros((stencil.num_cells,), dtype=np.float64)
    dense_weights[targets[valid]] = weights[valid]
    written_support = np.asarray(metadata_host.written_support, dtype=bool)
    shape = tuple(int(value) for value in problem["config"].grid_shape)
    orientation = int(site["orientation"])
    counts = {}
    descendant_fields = []
    q_sections = []
    control_q_sections = []
    dominant_sections = []
    descendant_sections = []
    y_index = int(site["coordinate_zyx"][1])
    for relative in POST_STEPS:
        if relative not in snapshots:
            counts[str(relative)] = 0
            descendant_fields.append(np.zeros(shape, dtype=bool))
            q_sections.append(np.zeros((shape[0], shape[2]), dtype=np.float32))
            control_q_sections.append(
                np.zeros((shape[0], shape[2]), dtype=np.float32)
            )
            dominant_sections.append(np.zeros((shape[0], shape[2]), dtype=np.int16))
            descendant_sections.append(np.zeros((shape[0], shape[2]), dtype=bool))
            continue
        eta, control_eta, support_at_step = snapshots[relative]
        descendant, q, control_q, dominant = _descendant_mask(
            eta,
            control_eta,
            support_at_step,
            orientation,
            shape,
        )
        counts[str(relative)] = int(np.count_nonzero(descendant))
        descendant_fields.append(descendant)
        q_sections.append(q[:, y_index, :].astype(np.float32))
        control_q_sections.append(control_q[:, y_index, :].astype(np.float32))
        dominant_sections.append(dominant[:, y_index, :].astype(np.int16))
        descendant_sections.append(descendant[:, y_index, :])

    prefix = f"site{site['panel_index']:02d}_{VARIANT_LABELS[variant].replace(' / ', '_').lower()}"
    np.savez_compressed(
        numpy_dir / f"{prefix}.npz",
        relative_steps=np.asarray(POST_STEPS, dtype=np.int32),
        descendant=np.asarray(descendant_fields, dtype=bool),
        q_xz=np.asarray(q_sections, dtype=np.float32),
        control_q_xz=np.asarray(control_q_sections, dtype=np.float32),
        dominant_xz=np.asarray(dominant_sections, dtype=np.int16),
        descendant_xz=np.asarray(descendant_sections, dtype=bool),
        written_support=written_support,
        site_coordinate_zyx=np.asarray(site["coordinate_zyx"], dtype=np.int32),
    )
    activation_q = np.asarray(metadata_host.activation_q_field)
    implant_q = np.asarray(metadata_host.implant_q_field)
    support_cell_fraction = float(
        np.count_nonzero(written_support) / max(np.count_nonzero(intended_support), 1)
    )
    weighted_fraction = float(
        np.sum(dense_weights[written_support]) / max(np.sum(dense_weights), 1e-12)
    )
    spacing_zyx_um = tuple(
        1000.0 * float(value) for value in problem["config"].spacing[::-1]
    )
    activation_front = {
        f"activation_{key}": value
        for key, value in _front_metrics(
            activation_q, intended_support, shape, spacing_zyx_um
        ).items()
    }
    implant_front = {
        f"implant_{key}": value
        for key, value in _front_metrics(
            implant_q, intended_support, shape, spacing_zyx_um
        ).items()
    }
    summary = {
        "variant": variant,
        "variant_label": VARIANT_LABELS[variant],
        "site_panel_index": int(site["panel_index"]),
        "site_id": int(site["site_id"]),
        "linear_index": int(site["linear_index"]),
        "coordinate_zyx": list(site["coordinate_zyx"]),
        "orientation": orientation,
        "activation_step": int(np.asarray(metadata_host.activation_step)),
        "implant_step": int(np.asarray(metadata_host.implant_step)),
        "decision_step": decision_step,
        "terminal_code": int(np.asarray(metadata_host.terminal_code)),
        "terminal": {0: "unresolved", 1: "implanted", 2: "captured", 3: "preempted"}[
            int(np.asarray(metadata_host.terminal_code))
        ],
        "activation_temperature_K": _finite_host_float(
            metadata_host.activation_temperature
        ),
        "implant_temperature_K": _finite_host_float(
            metadata_host.implant_temperature
        ),
        "activation_q_center": _finite_host_float(
            metadata_host.activation_q_center
        ),
        "implant_q_center": _finite_host_float(metadata_host.implant_q_center),
        "activation_to_decision_steps": (
            decision_step - int(np.asarray(metadata_host.activation_step))
            if decision_step >= 0
            and int(np.asarray(metadata_host.activation_step)) >= 0
            else None
        ),
        "activation_to_decision_time_us": (
            (
                decision_step - int(np.asarray(metadata_host.activation_step))
            )
            * float(problem["config"].dt)
            * 1.0e6
            if decision_step >= 0
            and int(np.asarray(metadata_host.activation_step)) >= 0
            else None
        ),
        "written_support_cell_fraction": support_cell_fraction,
        "written_kernel_weight_fraction": weighted_fraction,
        "descendant_visible_cell_count": counts,
        "finite": bool(
            all(np.all(np.isfinite(values[0])) for values in snapshots.values())
        ),
        **_support_q_metrics(activation_q, intended_support, "activation"),
        **_support_q_metrics(implant_q, intended_support, "implant"),
        **activation_front,
        **implant_front,
    }
    return summary


def _control_clearances(problem, sphere, parameters, event_steps, stencil):
    model = problem["config"]
    integrate = make_subcycled_ac_integrator(model, sphere)
    temperature_at_step = problem["temperature_at_step"]
    thermal = problem["thermal_parameters"]
    eta = problem["initial_eta"]
    previous = jnp.reshape(temperature_at_step(0, thermal), (-1,))

    @jax.jit
    def advance_segment(eta_value, previous_value, step_start, count):
        def body(carry, offset):
            values, temperature_previous = carry

            def active(_):
                temperature = jnp.reshape(
                    temperature_at_step(step_start + offset + 1, thermal), (-1,)
                )
                return (
                    integrate(values, temperature_previous, temperature, parameters),
                    temperature,
                )

            return jax.lax.cond(
                offset < count, active, lambda _: carry, operand=None
            ), None

        return jax.lax.scan(
            body,
            (eta_value, previous_value),
            jnp.arange(CHUNK, dtype=jnp.int32),
        )[0]

    grouped = {}
    for site_id, step in enumerate(np.asarray(event_steps, dtype=int)):
        if 0 < step <= N_STEPS - max(POST_STEPS):
            grouped.setdefault(int(step), []).append(site_id)
    shape = tuple(int(value) for value in model.grid_shape)
    spacing = tuple(1000.0 * float(value) for value in model.spacing[::-1])
    rows = []
    current_step = 0
    for target_step in sorted(grouped):
        while current_step < target_step:
            count = min(CHUNK, target_step - current_step)
            eta, previous = advance_segment(
                eta,
                previous,
                jnp.asarray(current_step, dtype=jnp.int32),
                jnp.asarray(count, dtype=jnp.int32),
            )
            current_step += count
        q = np.sum(np.asarray(jax.device_get(eta)) ** 2, axis=1).reshape(shape)
        distance = ndimage.distance_transform_edt(q < 0.1, sampling=spacing).reshape(-1)
        for site_id in grouped[target_step]:
            valid = np.asarray(stencil.target_valid[site_id], dtype=bool)
            targets = np.asarray(stencil.target_cell_indices[site_id])[valid]
            rows.append(
                {
                    "site_id": int(site_id),
                    "event_step": int(target_step),
                    "clearance_um": float(np.min(distance[targets])),
                    "support_q_max": float(np.max(q.reshape(-1)[targets])),
                }
            )
    return rows


def select_sites(problem, sphere, parameters):
    result, stencil = _run_population(problem, sphere, parameters, VARIANT_B)
    event_steps = np.asarray(result[3])[: stencil.num_sites]
    rows = _control_clearances(
        problem, sphere, parameters, event_steps, stencil
    )
    if len(rows) < 3:
        raise RuntimeError("fewer than three B sites have a complete 500-step window")
    rows.sort(key=lambda row: (row["clearance_um"], row["site_id"]))
    quantiles = (0.1, 0.5, 0.9)
    selected_indices = []
    for quantile in quantiles:
        index = int(round(quantile * (len(rows) - 1)))
        while index in selected_indices and index + 1 < len(rows):
            index += 1
        selected_indices.append(index)
    labels = ("low", "median", "high")
    sites = []
    bank = problem["bank"]
    shape = tuple(int(value) for value in problem["config"].grid_shape)
    for panel_index, (label, row) in enumerate(
        zip(labels, (rows[index] for index in selected_indices)), start=1
    ):
        site_id = int(row["site_id"])
        linear = int(np.asarray(bank.site_linear_indices)[site_id])
        sites.append(
            {
                **row,
                "panel_index": panel_index,
                "clearance_class": label,
                "linear_index": linear,
                "coordinate_zyx": [
                    int(value) for value in np.unravel_index(linear, shape)
                ],
                "orientation": int(np.asarray(bank.orientations)[site_id]),
                "threshold_uniform": float(
                    np.asarray(bank.threshold_uniform)[site_id]
                ),
            }
        )
    return sites, rows


def _site_cooling_rate(problem, site):
    temperature_at_step = problem["temperature_at_step"]
    thermal = problem["thermal_parameters"]
    linear = int(site["linear_index"])
    low = int(site["event_step"])
    high = N_STEPS
    while low + 1 < high:
        middle = (low + high) // 2
        value = float(
            np.asarray(jax.device_get(temperature_at_step(middle, thermal))).reshape(-1)[
                linear
            ]
        )
        if value > 1533.0:
            low = middle
        else:
            high = middle
    differences = []
    for step in range(max(1, high - 10), min(N_STEPS, high + 10)):
        previous = float(
            np.asarray(jax.device_get(temperature_at_step(step - 1, thermal))).reshape(
                -1
            )[linear]
        )
        current = float(
            np.asarray(jax.device_get(temperature_at_step(step, thermal))).reshape(-1)[
                linear
            ]
        )
        if current < previous:
            differences.append(previous - current)
    if not differences:
        raise RuntimeError("median site has no cooling samples near 1533 K")
    return float(np.median(differences)), int(high)


def _run_control_history(problem, sphere, parameters, variant, zeta_parameters):
    initialize, step = _make_control_stepper(
        problem, sphere, variant, zeta_parameters
    )
    temperature_at_step = problem["temperature_at_step"]
    thermal = problem["thermal_parameters"]
    model = problem["config"]
    initial_temperature = temperature_at_step(0, thermal)
    state = initialize(problem["initial_eta"], initial_temperature)
    ever_liquid = jnp.zeros((state.eta.shape[0],), dtype=bool)

    @jax.jit
    def run_chunk(state_value, melted, step_start):
        def body(carry, offset):
            values, melted_value = carry
            temperature = temperature_at_step(step_start + offset + 1, thermal)
            values = step(values, temperature, parameters)
            melted_value = melted_value | (
                jnp.reshape(temperature, (-1))
                >= model.nucleation.liquidus_temperature
            )
            return (values, melted_value), None

        return jax.lax.scan(
            body,
            (state_value, melted),
            jnp.arange(CHUNK, dtype=jnp.int32),
        )[0]

    for step_start in range(0, N_STEPS, CHUNK):
        state, ever_liquid = run_chunk(
            state,
            ever_liquid,
            jnp.asarray(step_start, dtype=jnp.int32),
        )
    return jax.device_get((state, ever_liquid))


def _surface(mask):
    structure = ndimage.generate_binary_structure(3, 1)
    return mask & (~ndimage.binary_erosion(mask, structure=structure))


def _front_offset_um(first, second, spacing_zyx_um):
    first_surface = _surface(np.asarray(first, dtype=bool))
    second_surface = _surface(np.asarray(second, dtype=bool))
    if not np.any(first_surface) and not np.any(second_surface):
        return 0.0
    if not np.any(first_surface) or not np.any(second_surface):
        return None
    to_second = ndimage.distance_transform_edt(
        ~second_surface, sampling=spacing_zyx_um
    )
    to_first = ndimage.distance_transform_edt(
        ~first_surface, sampling=spacing_zyx_um
    )
    return float(
        max(np.max(to_second[first_surface]), np.max(to_first[second_surface]))
    )


def _baseline_drift(problem, sphere, parameters, zeta_parameters, numpy_dir):
    controls = {}
    for variant in (VARIANT_B, VARIANT_Z1, VARIANT_Z2, VARIANT_Z3):
        controls[variant] = _run_control_history(
            problem, sphere, parameters, variant, zeta_parameters
        )
    shape = tuple(int(value) for value in problem["config"].grid_shape)
    spacing = tuple(
        1000.0 * float(value) for value in problem["config"].spacing[::-1]
    )
    comparisons = []
    for dynamic_variant, algebraic_variant in (
        (VARIANT_Z1, VARIANT_B),
        (VARIANT_Z3, VARIANT_Z2),
    ):
        dynamic_state, dynamic_melted = controls[dynamic_variant]
        algebraic_state, algebraic_melted = controls[algebraic_variant]
        melted = np.asarray(dynamic_melted, dtype=bool).reshape(shape) | np.asarray(
            algebraic_melted, dtype=bool
        ).reshape(shape)
        dynamic_solid = (
            np.asarray(solid_phase_indicator(dynamic_state.eta, np)).reshape(shape)
            >= SOLID_PHI_MIN
        ) & melted
        algebraic_solid = (
            np.asarray(solid_phase_indicator(algebraic_state.eta, np)).reshape(shape)
            >= SOLID_PHI_MIN
        ) & melted
        union = np.count_nonzero(dynamic_solid | algebraic_solid)
        iou = float(
            np.count_nonzero(dynamic_solid & algebraic_solid) / max(union, 1)
        )
        melted_count = max(int(np.count_nonzero(melted)), 1)
        dynamic_fraction = float(np.count_nonzero(dynamic_solid) / melted_count)
        algebraic_fraction = float(np.count_nonzero(algebraic_solid) / melted_count)
        fraction_delta = dynamic_fraction - algebraic_fraction
        front_offset = _front_offset_um(dynamic_solid, algebraic_solid, spacing)
        shifted = bool(
            iou < BASELINE_IOU_MIN
            or abs(fraction_delta) > BASELINE_TRACK_FRACTION_MAX_DELTA
            or front_offset is None
            or front_offset > BASELINE_FRONT_OFFSET_MAX_UM
        )
        comparisons.append(
            {
                "dynamic_variant": dynamic_variant,
                "algebraic_variant": algebraic_variant,
                "track_solid_mask_iou": iou,
                "dynamic_track_solid_fraction": dynamic_fraction,
                "algebraic_track_solid_fraction": algebraic_fraction,
                "track_solid_fraction_difference": fraction_delta,
                "symmetric_front_offset_um": front_offset,
                "baseline_shifted": shifted,
            }
        )
        np.savez_compressed(
            numpy_dir / f"baseline_{VARIANT_LABELS[dynamic_variant].lower()}.npz",
            dynamic_track_solid=dynamic_solid,
            algebraic_track_solid=algebraic_solid,
            ever_liquid=melted,
        )
    return {
        "comparisons": comparisons,
        "criteria": {
            "minimum_track_solid_mask_iou": BASELINE_IOU_MIN,
            "maximum_absolute_track_solid_fraction_difference": (
                BASELINE_TRACK_FRACTION_MAX_DELTA
            ),
            "maximum_symmetric_front_offset_um": BASELINE_FRONT_OFFSET_MAX_UM,
        },
        "baseline_shifted": bool(
            any(row["baseline_shifted"] for row in comparisons)
        ),
        "success_veto": False,
    }


def _run_full_population(
    problem,
    sphere,
    parameters,
    variant,
    zeta_parameters,
):
    initialize, step, stencil = _make_variant_stepper(
        problem, problem["bank"], sphere, variant, zeta_parameters
    )
    initialize_control, control_step = _make_control_stepper(
        problem, sphere, variant, zeta_parameters
    )
    temperature_at_step = problem["temperature_at_step"]
    thermal = problem["thermal_parameters"]
    model = problem["config"]
    initial_temperature = temperature_at_step(0, thermal)
    state = initialize(problem["initial_eta"], initial_temperature)
    control = initialize_control(problem["initial_eta"], initial_temperature)
    ever_liquid = jnp.zeros((state.eta.shape[0],), dtype=bool)
    false = jnp.zeros((stencil.num_padded_sites,), dtype=bool)
    implanted = false
    activated = false
    captured = false
    preempted = false
    event_step = jnp.full(
        (stencil.num_padded_sites,), -1, dtype=jnp.int32
    )
    event_temperature = jnp.full(
        (stencil.num_padded_sites,), jnp.nan, dtype=initial_temperature.dtype
    )

    @jax.jit
    def run_chunk(
        state_value,
        control_value,
        melted,
        activated_value,
        implanted_value,
        captured_value,
        preempted_value,
        first_step,
        first_temperature,
        step_start,
    ):
        def body(carry, offset):
            (
                values,
                control_values,
                melted_value,
                activated_once,
                implanted_once,
                captured_once,
                preempted_once,
                event_step_value,
                event_temperature_value,
            ) = carry
            current_step = step_start + offset + 1
            temperature = temperature_at_step(current_step, thermal)
            values, diagnostic = step(values, temperature, parameters)
            control_values = control_step(control_values, temperature, parameters)
            temperature_flat = jnp.reshape(temperature, (-1,))
            activated_now = diagnostic.activated_now
            implanted_now = diagnostic.implanted_now
            first_implant = implanted_now & (~implanted_once)
            site_temperature = temperature_flat[stencil.site_linear_indices]
            return (
                values,
                control_values,
                melted_value
                | (temperature_flat >= model.nucleation.liquidus_temperature),
                activated_once | activated_now,
                implanted_once | implanted_now,
                captured_once | diagnostic.captured_now,
                preempted_once | diagnostic.preempted_now,
                jnp.where(first_implant, current_step, event_step_value),
                jnp.where(
                    first_implant, site_temperature, event_temperature_value
                ),
            ), None

        return jax.lax.scan(
            body,
            (
                state_value,
                control_value,
                melted,
                activated_value,
                implanted_value,
                captured_value,
                preempted_value,
                first_step,
                first_temperature,
            ),
            jnp.arange(CHUNK, dtype=jnp.int32),
        )[0]

    for step_start in range(0, N_STEPS, CHUNK):
        (
            state,
            control,
            ever_liquid,
            activated,
            implanted,
            captured,
            preempted,
            event_step,
            event_temperature,
        ) = run_chunk(
            state,
            control,
            ever_liquid,
            activated,
            implanted,
            captured,
            preempted,
            event_step,
            event_temperature,
            jnp.asarray(step_start, dtype=jnp.int32),
        )
    return jax.device_get(
        (
            state,
            control,
            ever_liquid,
            activated,
            implanted,
            captured,
            preempted,
            event_step,
            event_temperature,
        )
    ), stencil


def _summarize_full_population(
    problem,
    variant,
    result,
    stencil,
    numpy_dir,
    reports_dir,
):
    (
        state,
        control,
        ever_liquid,
        activated,
        implanted,
        captured,
        preempted,
        event_step,
        event_temperature,
    ) = result
    shape = tuple(int(value) for value in problem["config"].grid_shape)
    eta = np.asarray(state.eta)
    control_eta = np.asarray(control.eta)
    melted = np.asarray(ever_liquid, dtype=bool).reshape(shape)
    implanted = np.asarray(implanted, dtype=bool)
    equiaxed, q, phi, dominant = _equiaxed_mask(
        eta, control_eta, implanted, stencil, shape
    )
    final_solid = phi >= SOLID_PHI_MIN
    track_solid = final_solid & melted
    columnar = _columnar_mask(final_solid, melted, equiaxed)
    equiaxed_track = equiaxed & track_solid
    topology, topology_rows = cet_topology_metrics(
        equiaxed_track,
        columnar,
        track_solid,
        tuple(
            1000.0 * float(value)
            for value in problem["config"].spacing[::-1]
        ),
    )
    count = stencil.num_sites
    prefix = f"seed00_{VARIANT_LABELS[variant].replace(' / ', '_').lower()}"
    np.savez_compressed(
        numpy_dir / f"{prefix}.npz",
        q=q.astype(np.float32),
        dominant=dominant.astype(np.int16),
        ever_liquid=melted,
        track_solid=track_solid,
        equiaxed=equiaxed_track,
        columnar=columnar,
        event_step=np.asarray(event_step[:count]),
        event_temperature_K=np.asarray(event_temperature[:count]),
        site_linear_indices=np.asarray(stencil.site_linear_indices[:count]),
    )
    _write_csv(reports_dir / f"{prefix}_cet_sections.csv", topology_rows)
    implanted_count = int(np.count_nonzero(implanted[:count]))
    track_count = max(int(np.count_nonzero(track_solid)), 1)
    return {
        "variant": variant,
        "variant_label": VARIANT_LABELS[variant],
        "activated_site_count": int(
            np.count_nonzero(np.asarray(activated, dtype=bool)[:count])
        ),
        "implanted_site_count": implanted_count,
        "captured_site_count": int(
            np.count_nonzero(np.asarray(captured, dtype=bool)[:count])
        ),
        "preempted_site_count": int(
            np.count_nonzero(np.asarray(preempted, dtype=bool)[:count])
        ),
        "event_temperature_mean_K": (
            float(np.nanmean(np.asarray(event_temperature[:count])[implanted[:count]]))
            if implanted_count
            else None
        ),
        "equiaxed_track_fraction": float(
            np.count_nonzero(equiaxed_track) / track_count
        ),
        "columnar_track_fraction": float(
            np.count_nonzero(columnar & track_solid) / track_count
        ),
        "finite": bool(np.all(np.isfinite(eta))),
        "q_max": float(np.max(q)),
        "cet": topology,
    }


def _run_conditional_population(
    problem,
    sphere,
    parameters,
    zeta_parameters,
    gates,
    numpy_dir,
    reports_dir,
):
    upgraded = [variant for variant, gate in gates.items() if gate["pass"]]
    if not upgraded:
        return {
            "executed": False,
            "reason": "no local single-nucleus gate passed",
            "cases": [],
            "comparisons": [],
        }
    baseline_for = {
        VARIANT_C: VARIANT_B,
        VARIANT_Z1: VARIANT_B,
        VARIANT_Z2: VARIANT_B,
        VARIANT_Z3: VARIANT_Z2,
    }
    variants = []
    for variant in upgraded:
        for required in (baseline_for[variant], variant):
            if required not in variants:
                variants.append(required)
    cases = []
    for variant in variants:
        result, stencil = _run_full_population(
            problem, sphere, parameters, variant, zeta_parameters
        )
        case = _summarize_full_population(
            problem,
            variant,
            result,
            stencil,
            numpy_dir,
            reports_dir,
        )
        cases.append(case)
        print(json.dumps({"population_case": case}), flush=True)
    by_variant = {row["variant"]: row for row in cases}
    comparisons = []
    for variant in upgraded:
        baseline = baseline_for[variant]
        comparisons.append(
            {
                "variant": variant,
                "baseline_variant": baseline,
                "strict_cet_pass": bool(by_variant[variant]["cet"]["pass"]),
                "baseline_strict_cet_pass": bool(
                    by_variant[baseline]["cet"]["pass"]
                ),
                "equiaxed_track_fraction_difference": (
                    by_variant[variant]["equiaxed_track_fraction"]
                    - by_variant[baseline]["equiaxed_track_fraction"]
                ),
                "cet_band_um_difference": (
                    by_variant[variant]["cet"]["maximum_passing_band_um"]
                    - by_variant[baseline]["cet"]["maximum_passing_band_um"]
                ),
            }
        )
    return {
        "executed": True,
        "bank_seed": 0,
        "n_steps": N_STEPS,
        "upgraded_variants": upgraded,
        "cases": cases,
        "comparisons": comparisons,
        "cet_variants": [
            row["variant"] for row in cases if row["cet"]["pass"]
        ],
    }


def _apply_local_gate(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["variant"], {})[row["site_panel_index"]] = row
    baseline = grouped[VARIANT_B]
    gates = {}
    for variant in (VARIANT_C, VARIANT_Z1, VARIANT_Z2, VARIANT_Z3):
        cases = grouped.get(variant, {})
        passes = []
        for site_id in sorted(baseline):
            row = cases.get(site_id)
            if row is None:
                passes.append(False)
                continue
            counts = row["descendant_visible_cell_count"]
            baseline_count = baseline[site_id]["descendant_visible_cell_count"]["500"]
            passes.append(
                bool(
                    row["terminal"] == "implanted"
                    and counts["500"] > 0
                    and counts["500"] >= counts["0"]
                    and counts["500"] > baseline_count
                )
            )
        gates[variant] = {
            "pass": bool(sum(passes) >= 2),
            "site_passes": passes,
            "passing_site_count": int(sum(passes)),
            "required_site_count": 2,
        }
    return gates


def _local_funnels(rows):
    funnels = {}
    for variant in LOCAL_VARIANTS:
        cases = [row for row in rows if row["variant"] == variant]
        funnels[variant] = {
            "site_count": len(cases),
            "activated_count": int(
                sum(row["activation_step"] >= 0 for row in cases)
            ),
            "implanted_count": int(
                sum(row["terminal"] == "implanted" for row in cases)
            ),
            "survived_to_500_count": int(
                sum(
                    row["descendant_visible_cell_count"]["500"] > 0
                    for row in cases
                )
            ),
            "captured_count": int(
                sum(row["terminal"] == "captured" for row in cases)
            ),
            "preempted_count": int(
                sum(row["terminal"] == "preempted" for row in cases)
            ),
            "unresolved_count": int(
                sum(row["terminal"] == "unresolved" for row in cases)
            ),
        }
    return funnels


def run_local(out_dir):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    reports = out_dir / "reports"
    numpy_dir = out_dir / "numpy"
    reports.mkdir(parents=True, exist_ok=True)
    numpy_dir.mkdir(parents=True, exist_ok=True)
    sphere = _sphere()
    parameters = _parameters()
    problem = build_compact_sphere_case0_problem(
        n_steps=N_STEPS,
        chunk=CHUNK,
        bank_seed=0,
        proposal_density_m3=PROPOSAL_DENSITY_M3,
        sphere_config=sphere,
    )
    started = time.perf_counter()
    sites, candidate_rows = select_sites(problem, sphere, parameters)
    (reports / "selected_sites.json").write_text(
        json.dumps({"sites": sites, "candidates": candidate_rows}, indent=2),
        encoding="utf-8",
    )
    cooling, solidus_crossing = _site_cooling_rate(problem, sites[1])
    calibration = calibrate_L_p(problem["config"], cooling)
    calibration["median_site_solidus_crossing_step"] = solidus_crossing
    (reports / "zeta_calibration.json").write_text(
        json.dumps(calibration, indent=2), encoding="utf-8"
    )
    m_p, kappa_p = compact_sphere_interface_parameters(INTERFACE_WIDTH_UM)
    selected_L_p = calibration["selected_L_p"] or 1.0
    zeta_parameters = IndependentZetaParameters(
        m_p=m_p,
        kappa_p=kappa_p,
        L_p=selected_L_p,
        gamma_p=1.0,
    )
    baseline_drift = (
        _baseline_drift(
            problem, sphere, parameters, zeta_parameters, numpy_dir
        )
        if calibration["pass"]
        else {
            "comparisons": [],
            "baseline_shifted": None,
            "success_veto": False,
            "skipped": "zeta L_p calibration failed",
        }
    )
    rows = []
    for site in sites:
        for variant in LOCAL_VARIANTS:
            if variant in (VARIANT_Z1, VARIANT_Z2, VARIANT_Z3) and not calibration[
                "pass"
            ]:
                continue
            row = _run_single_site(
                problem,
                site,
                variant,
                sphere,
                parameters,
                zeta_parameters,
                numpy_dir,
            )
            rows.append(row)
            print(json.dumps(row), flush=True)
    gates = _apply_local_gate(rows)
    funnels = _local_funnels(rows)
    population = _run_conditional_population(
        problem,
        sphere,
        parameters,
        zeta_parameters,
        gates,
        numpy_dir,
        reports,
    )
    report = {
        "task": "independent CET delayed-embryo and zeta single-site probes",
        "complete": True,
        "stage": "local_single_nucleus",
        "sites": sites,
        "variants": list(LOCAL_VARIANTS),
        "parameters": {
            "n_steps": N_STEPS,
            "post_steps": list(POST_STEPS),
            "proposal_density_m3": PROPOSAL_DENSITY_M3,
            "radius_um": RADIUS_UM,
            "interface_width_um": INTERFACE_WIDTH_UM,
            "kinetic_scale": KINETIC_SCALE,
            "ac_substeps": AC_SUBSTEPS,
            "m_g": parameters.m_g,
            "kappa_g": parameters.kappa_g,
            "L_p": calibration["selected_L_p"],
            "anisotropy_epsilon": 0.0,
        },
        "zeta_calibration_pass": calibration["pass"],
        "zeta_no_nucleation_baseline_drift": baseline_drift,
        "cases": rows,
        "local_funnels": funnels,
        "gates": gates,
        "population_upgrade_variants": [
            variant for variant, gate in gates.items() if gate["pass"]
        ],
        "population": population,
        "claim_boundary": (
            "A shifted dynamic-zeta no-nucleation baseline does not veto an "
            "operational strict-CET pass, but such a pass is not attributed "
            "uniquely to nucleus survival. Relative improvement without the "
            "four topology gates is not called CET."
        ),
        "elapsed_seconds": time.perf_counter() - started,
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
    }
    (reports / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    _write_csv(reports / "cases.csv", rows)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    arguments = parser.parse_args()
    run_local(arguments.out_dir)


if __name__ == "__main__":
    main()
