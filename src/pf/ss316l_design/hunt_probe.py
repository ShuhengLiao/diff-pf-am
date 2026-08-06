"""Isolated diagnostics for columnar-front versus implanted-nucleus competition."""
from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from math import erf, sqrt
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats

from src.pf.gaussian_nucleation.compact_sphere.bank import CompactSphereBank
from src.pf.gaussian_nucleation.compact_sphere.integrator import (
    make_subcycled_ac_integrator,
)
from src.pf.gaussian_nucleation.compact_sphere.solver import (
    make_compact_sphere_stepper,
)
from src.pf.gaussian_nucleation.compact_sphere.threshold import (
    compact_sphere_event_step,
    initialize_lifecycle,
    truncated_gaussian_undercooling,
)
from src.pf.independent_zeta.operational_cet import (
    substrate_connected_columnar_mask,
)
from src.pf.ss316l_design.lineage import (
    GRAIN_Q_MIN,
    implanted_sites,
    nucleus_owner_seed,
    owner_orientation_table,
    propagate_lineage,
)
from src.pf.ss316l_design.parameters import DT_S, LIQUIDUS_TEMPERATURE_K
from src.pf.ss316l_design.simulate import case_with_bank


PROBE_THRESHOLD_K = 12.0
PROBE_SITES_PER_GROUP = 4
PROBE_MINIMUM_SEPARATION_UM = 30.0
PROBE_MIN_DOMAIN_CELLS = 8
PROBE_SAMPLE_STRIDE_STEPS = 50
STABLE_X_MM = (0.10, 0.40)


@dataclass(frozen=True)
class FateThresholds:
    minimum_domain_cells: int = PROBE_MIN_DOMAIN_CELLS
    losing_peak_fraction: float = 0.25
    growing_initial_multiple: float = 2.0
    final_tail_peak_fraction: float = 0.90
    tail_steps: int = 200


def _normal_cdf(value):
    return 0.5 * (1.0 + erf(float(value) / sqrt(2.0)))


def threshold_uniform_for_undercooling(
    target_K,
    mean_K,
    std_K,
):
    """Return the fixed-bank uniform that maps to one truncated-normal value."""
    target = float(target_K)
    mean = float(mean_K)
    std = float(std_K)
    if std <= 0.0 or target < 0.0:
        raise ValueError("std_K must be positive and target_K nonnegative")
    lower = _normal_cdf(-mean / std)
    probability = _normal_cdf((target - mean) / std)
    uniform = (probability - lower) / (1.0 - lower)
    return float(np.clip(uniform, 0.0, 1.0))


def clone_bank(bank, *, threshold_K=None, orientation=None, site_ids=None):
    """Copy selected fixed sites while optionally freezing random attributes."""
    if site_ids is None:
        indices = np.arange(int(bank.accepted_count), dtype=np.int32)
    else:
        indices = np.asarray(site_ids, dtype=np.int32)
    if indices.ndim != 1 or np.any(indices < 0) or np.any(
        indices >= int(bank.accepted_count)
    ):
        raise ValueError("site_ids must index accepted bank sites")
    uniforms = np.asarray(bank.threshold_uniform)[indices]
    if threshold_K is not None:
        value = threshold_uniform_for_undercooling(
            threshold_K,
            12.0,
            6.0,
        )
        uniforms = np.full(indices.shape, value, dtype=np.float32)
    orientations = np.asarray(bank.orientations)[indices]
    if orientation is not None:
        orientations = np.full(indices.shape, int(orientation), dtype=np.int32)
    return CompactSphereBank(
        site_linear_indices=jnp.asarray(
            np.asarray(bank.site_linear_indices)[indices], dtype=jnp.int32
        ),
        threshold_uniform=jnp.asarray(uniforms, dtype=jnp.float32),
        orientations=jnp.asarray(orientations, dtype=jnp.int32),
        priority=jnp.asarray(
            np.asarray(bank.priority)[indices], dtype=jnp.float32
        ),
        proposal_count=int(indices.size),
        accepted_count=int(indices.size),
        proposal_density_m3=float(bank.proposal_density_m3),
        reference_proposal_density_m3=float(
            bank.reference_proposal_density_m3
        ),
        effective_density_m3=float(bank.effective_density_m3),
        minimum_center_spacing_um=float(bank.minimum_center_spacing_um),
    )


def _site_neighbor_indices(stencil, shape):
    linear = np.asarray(stencil.site_linear_indices, dtype=np.int32)
    z, y, x = np.unravel_index(linear, tuple(int(v) for v in shape))
    nz, ny, nx = (int(v) for v in shape)

    def flat(zz, yy, xx):
        return np.ravel_multi_index(
            (np.clip(zz, 0, nz - 1), np.clip(yy, 0, ny - 1), np.clip(xx, 0, nx - 1)),
            (nz, ny, nx),
        ).astype(np.int32)

    return tuple(
        jnp.asarray(value, dtype=jnp.int32)
        for value in (
            flat(z, y, x - 1),
            flat(z, y, x + 1),
            flat(z, y - 1, x),
            flat(z, y + 1, x),
            flat(z - 1, y, x),
            flat(z + 1, y, x),
        )
    )


def run_ghost_bank(case, *, n_steps=None):
    """Evolve without implantation while recording natural and 12 K site clocks."""
    model = case["config"]
    sphere = case["sphere_config"]
    natural_stencil = case["stencil"]
    cloned_case = case_with_bank(
        case,
        clone_bank(case["bank"], threshold_K=PROBE_THRESHOLD_K),
    )
    clone_stencil = cloned_case["stencil"]
    if natural_stencil.num_padded_sites != clone_stencil.num_padded_sites:
        raise RuntimeError("natural and cloned stencils must have matching shapes")
    n_steps = int(case["n_steps"] if n_steps is None else n_steps)
    integrate = make_subcycled_ac_integrator(model, sphere)
    natural_hard, natural_soft = initialize_lifecycle(
        natural_stencil, case["initial_eta"].dtype
    )
    clone_hard, clone_soft = initialize_lifecycle(
        clone_stencil, case["initial_eta"].dtype
    )
    natural_critical = truncated_gaussian_undercooling(
        natural_stencil.threshold_uniform,
        case["parameters"].mean_undercooling_K,
        case["parameters"].std_undercooling_K,
    )
    clone_critical = truncated_gaussian_undercooling(
        clone_stencil.threshold_uniform,
        case["parameters"].mean_undercooling_K,
        case["parameters"].std_undercooling_K,
    )
    previous = jnp.reshape(
        case["temperature_at_step"](0, case["power_W"]), (-1,)
    )
    size = natural_stencil.num_padded_sites
    minus_one = jnp.full((size,), -1, dtype=jnp.int32)
    clock_dtype = previous.dtype
    nan = jnp.full((size,), jnp.nan, dtype=clock_dtype)
    zeros = jnp.zeros((size,), dtype=clock_dtype)
    neighbors = _site_neighbor_indices(natural_stencil, model.grid_shape)
    hx, hy, hz = (float(value) * 1.0e-3 for value in model.spacing)

    def lifecycle_update(
        eta,
        temperature_previous,
        temperature,
        hard,
        soft,
        critical,
        stencil,
        event_step,
        q01_step,
        q05_step,
        exposure,
        support_q,
        event_g,
        event_r,
        event_gr,
        step_index,
    ):
        hard_next, soft_next, diagnostic = compact_sphere_event_step(
            eta,
            temperature_previous,
            temperature,
            hard,
            soft,
            critical,
            stencil,
            model,
            sphere,
        )
        site = stencil.site_linear_indices
        q_site = diagnostic.q[site]
        previous_site = temperature_previous[site]
        temperature_site = temperature[site]
        first_event = diagnostic.event_hard & (event_step < 0)
        event_step_next = jnp.where(first_event, step_index + 1, event_step)
        q01_now = (
            (event_step_next >= 0)
            & (q01_step < 0)
            & (q_site >= sphere.q_nucleation_max)
        )
        q05_now = (
            (event_step_next >= 0)
            & (q05_step < 0)
            & (q_site >= sphere.q_capture_min)
        )
        q01_next = jnp.where(q01_now, step_index + 1, q01_step)
        q05_next = jnp.where(q05_now, step_index + 1, q05_step)
        active = (event_step_next >= 0) & (q01_step < 0)
        overdrive = jnp.maximum(
            model.material.melting_temperature - temperature_site - critical,
            0.0,
        )
        exposure_next = exposure + active.astype(exposure.dtype) * overdrive * DT_S
        supported = jnp.where(
            stencil.target_valid,
            diagnostic.q[stencil.target_cell_indices],
            -jnp.inf,
        )
        maximum_support = jnp.max(supported, axis=1)
        support_q_next = jnp.where(first_event, maximum_support, support_q)
        xm, xp, ym, yp, zm, zp = neighbors
        gx = (temperature[xp] - temperature[xm]) / (2.0 * hx)
        gy = (temperature[yp] - temperature[ym]) / (2.0 * hy)
        gz = (temperature[zp] - temperature[zm]) / (2.0 * hz)
        gradient = jnp.sqrt(gx * gx + gy * gy + gz * gz)
        cooling_rate = (previous_site - temperature_site) / DT_S
        velocity = jnp.where(gradient > 0.0, cooling_rate / gradient, jnp.nan)
        ratio = jnp.where(velocity > 0.0, gradient / velocity, jnp.nan)
        event_g_next = jnp.where(first_event, gradient, event_g)
        event_r_next = jnp.where(first_event, velocity, event_r)
        event_gr_next = jnp.where(first_event, ratio, event_gr)
        return (
            hard_next,
            soft_next,
            event_step_next,
            q01_next,
            q05_next,
            exposure_next,
            support_q_next,
            event_g_next,
            event_r_next,
            event_gr_next,
        )

    def one_step(carry, step_index):
        (
            eta,
            temperature_previous,
            natural_hard_value,
            natural_soft_value,
            clone_hard_value,
            clone_soft_value,
            *arrays,
        ) = carry
        temperature = jnp.reshape(
            case["temperature_at_step"](step_index + 1, case["power_W"]),
            (-1,),
        )
        eta_next = integrate(
            eta,
            temperature_previous,
            temperature,
            case["parameters"],
        )
        natural = lifecycle_update(
            eta_next,
            temperature_previous,
            temperature,
            natural_hard_value,
            natural_soft_value,
            natural_critical,
            natural_stencil,
            *arrays[:8],
            step_index,
        )
        clone = lifecycle_update(
            eta_next,
            temperature_previous,
            temperature,
            clone_hard_value,
            clone_soft_value,
            clone_critical,
            clone_stencil,
            *arrays[8:],
            step_index,
        )
        return (
            eta_next,
            temperature,
            natural[0],
            natural[1],
            clone[0],
            clone[1],
            *natural[2:],
            *clone[2:],
        ), None

    lifecycle_arrays = (minus_one, minus_one, minus_one, zeros, nan, nan, nan, nan)
    initial = (
        case["initial_eta"],
        previous,
        natural_hard,
        natural_soft,
        clone_hard,
        clone_soft,
        *lifecycle_arrays,
        *lifecycle_arrays,
    )

    @jax.jit
    def run(value):
        return jax.lax.scan(
            one_step,
            value,
            jnp.arange(n_steps, dtype=jnp.int32),
        )[0]

    host = jax.device_get(run(initial))
    num_sites = natural_stencil.num_sites
    natural_offset = 6
    clone_offset = natural_offset + 8

    def unpack(offset, hard_index):
        hard = host[hard_index]
        values = [np.asarray(host[offset + i])[:num_sites] for i in range(8)]
        return {
            "event_step": values[0].astype(np.int32),
            "q01_step": values[1].astype(np.int32),
            "q05_step": values[2].astype(np.int32),
            "undercooling_exposure_K_s": values[3].astype(np.float64),
            "support_q_at_event": values[4].astype(np.float64),
            "event_G_K_per_m": values[5].astype(np.float64),
            "event_R_m_per_s": values[6].astype(np.float64),
            "event_G_over_R_K_s_per_m2": values[7].astype(np.float64),
            "captured": np.asarray(hard.captured)[:num_sites].astype(bool),
        }

    result = {
        "natural": unpack(natural_offset, 2),
        "clone12": unpack(clone_offset, 4),
        "critical_undercooling_natural_K": np.asarray(
            jax.device_get(natural_critical)
        )[:num_sites],
        "critical_undercooling_clone12_K": np.asarray(
            jax.device_get(clone_critical)
        )[:num_sites],
        "finite": bool(np.all(np.isfinite(np.asarray(host[0])))),
        "n_steps": n_steps,
    }
    for lifecycle in (result["natural"], result["clone12"]):
        event = lifecycle["event_step"]
        q01 = lifecycle["q01_step"]
        q05 = lifecycle["q05_step"]
        lifecycle["free_steps_q01"] = np.where(
            (event >= 0) & (q01 >= event), q01 - event, -1
        ).astype(np.int32)
        lifecycle["free_steps_q05"] = np.where(
            (event >= 0) & (q05 >= event), q05 - event, -1
        ).astype(np.int32)
    return result


def _site_rows(case, ghost, lifecycle_name):
    lifecycle = ghost[lifecycle_name]
    linear = np.asarray(case["bank"].site_linear_indices, dtype=np.int32)
    coordinates = np.asarray(case["centroids"])[linear]
    rows = []
    for site_id in range(int(case["bank"].accepted_count)):
        row = {
            "site_id": site_id,
            "linear_index": int(linear[site_id]),
            "x_mm": float(coordinates[site_id, 0]),
            "y_mm": float(coordinates[site_id, 1]),
            "z_mm": float(coordinates[site_id, 2]),
        }
        for key, values in lifecycle.items():
            row[key] = (
                bool(values[site_id])
                if np.asarray(values).dtype == bool
                else float(values[site_id])
                if np.asarray(values).dtype.kind == "f"
                else int(values[site_id])
            )
        rows.append(row)
    return rows


def ghost_site_rows(case, ghost):
    return {
        name: _site_rows(case, ghost, name)
        for name in ("natural", "clone12")
    }


def select_probe_sites(
    case,
    clone_rows,
    *,
    sites_per_group=PROBE_SITES_PER_GROUP,
    minimum_separation_um=PROBE_MINIMUM_SEPARATION_UM,
):
    """Preselect short/middle/long free-time sites without using outcomes."""
    stencil = case["stencil"]
    initial_orientation = np.asarray(case["initial_orientation_indices"])
    candidates = [
        row
        for row in clone_rows
        if row["event_step"] >= 0
        and row["q01_step"] > row["event_step"]
        and row["event_step"] + 500 <= int(case["n_steps"])
        and STABLE_X_MM[0] <= row["x_mm"] <= STABLE_X_MM[1]
        and np.isfinite(row["support_q_at_event"])
    ]
    if len(candidates) < 3 * int(sites_per_group):
        raise RuntimeError("not enough writable 12 K sites in the stable scan section")
    free = np.asarray([row["free_steps_q01"] for row in candidates], dtype=float)
    q20, q40, q60, q80 = np.quantile(free, (0.2, 0.4, 0.6, 0.8))

    def group_rows(name):
        if name == "short":
            values = [row for row in candidates if row["free_steps_q01"] <= q20]
            return sorted(values, key=lambda row: (row["free_steps_q01"], row["site_id"]))
        if name == "middle":
            values = [
                row
                for row in candidates
                if q40 <= row["free_steps_q01"] <= q60
            ]
            center = 0.5 * (q40 + q60)
            return sorted(values, key=lambda row: (abs(row["free_steps_q01"] - center), row["site_id"]))
        values = [row for row in candidates if row["free_steps_q01"] >= q80]
        return sorted(values, key=lambda row: (-row["free_steps_q01"], row["site_id"]))

    grouped = {name: group_rows(name) for name in ("short", "middle", "long")}
    target = np.asarray(stencil.target_cell_indices)
    target_valid = np.asarray(stencil.target_valid)
    best_orientation = None
    best_score = None
    for orientation in range(int(case["config"].num_orientations)):
        counts = []
        for name in ("short", "middle", "long"):
            count = 0
            for row in grouped[name]:
                site_id = int(row["site_id"])
                support = target[site_id][target_valid[site_id]]
                if not np.any(initial_orientation[support] == orientation):
                    count += 1
            counts.append(count)
        score = (min(counts), sum(counts), -orientation)
        if best_score is None or score > best_score:
            best_score = score
            best_orientation = orientation
    if best_score[0] < int(sites_per_group):
        raise RuntimeError("no common probe orientation is clean at enough sites")

    selected = []
    selected_xyz = []
    for name in ("short", "long", "middle"):
        count = 0
        for row in grouped[name]:
            site_id = int(row["site_id"])
            support = target[site_id][target_valid[site_id]]
            if np.any(initial_orientation[support] == best_orientation):
                continue
            xyz_um = 1000.0 * np.asarray(
                (row["x_mm"], row["y_mm"], row["z_mm"]), dtype=float
            )
            if selected_xyz and min(
                np.linalg.norm(xyz_um - other) for other in selected_xyz
            ) < float(minimum_separation_um):
                continue
            selected.append(
                {
                    **row,
                    "competition_group": name,
                    "probe_orientation": int(best_orientation),
                    "probe_threshold_K": PROBE_THRESHOLD_K,
                }
            )
            selected_xyz.append(xyz_um)
            count += 1
            if count == int(sites_per_group):
                break
        if count != int(sites_per_group):
            raise RuntimeError(
                f"could not select {sites_per_group} separated sites for {name}"
            )
    order = {"short": 0, "middle": 1, "long": 2}
    selected.sort(
        key=lambda row: (order[row["competition_group"]], row["free_steps_q01"], row["site_id"])
    )
    for probe_id, row in enumerate(selected):
        row["probe_id"] = probe_id
    return selected


def _sample_steps(n_steps, stride):
    values = list(range(int(stride), int(n_steps) + 1, int(stride)))
    if not values or values[-1] != int(n_steps):
        values.append(int(n_steps))
    return np.asarray(values, dtype=np.int32)


def run_selected_lineage(case, *, sample_stride=PROBE_SAMPLE_STRIDE_STEPS):
    """Run a sparse implanted bank and retain compact owner-volume histories."""
    model = case["config"]
    stencil = case["stencil"]
    initialize, step = make_compact_sphere_stepper(
        model, case["bank"], case["sphere_config"]
    )
    initial_temperature = jnp.reshape(
        case["temperature_at_step"](0, case["power_W"]), (-1,)
    )
    state = initialize(case["initial_eta"], initial_temperature)
    owner_orientation, site_owner_ids, maximum_initial_owner = owner_orientation_table(
        case["grain_ids"], case["initial_orientation_indices"], stencil
    )
    cells = int(case["initial_eta"].shape[0])
    site_shape = (stencil.num_padded_sites,)
    sample_steps = _sample_steps(case["n_steps"], sample_stride)
    samples = int(sample_steps.size)
    history_shape = (samples, stencil.num_padded_sites)
    carry = (
        state,
        jnp.asarray(case["grain_ids"], dtype=jnp.int32),
        jnp.zeros((cells,), dtype=bool),
        jnp.ones((cells,), dtype=bool),
        jnp.zeros((cells,), dtype=bool),
        jnp.zeros(site_shape, dtype=bool),
        jnp.full(site_shape, -1, dtype=jnp.int32),
        jnp.zeros(site_shape, dtype=jnp.int32),
        jnp.zeros(site_shape, dtype=jnp.int32),
        jnp.zeros(history_shape, dtype=jnp.int32),
        jnp.zeros(history_shape, dtype=case["initial_eta"].dtype),
        jnp.zeros(history_shape, dtype=initial_temperature.dtype),
        jnp.asarray(0, dtype=jnp.int32),
    )
    sample_steps_jax = jnp.asarray(sample_steps)

    def one_step(value, step_index):
        (
            state_value,
            owner,
            ambiguous,
            previous_solid,
            ever_liquid,
            implanted,
            event_step,
            written_cells,
            initial_owner_cells,
            count_history,
            q_history,
            temperature_history,
            sample_index,
        ) = value
        temperature = jnp.reshape(
            case["temperature_at_step"](step_index + 1, case["power_W"]),
            (-1,),
        )
        state_next, diagnostics = step(
            state_value, temperature, case["parameters"]
        )
        q = jnp.sum(state_next.eta**2, axis=1)
        dominant = jnp.argmax(state_next.eta, axis=1).astype(jnp.int32)
        reset = temperature >= LIQUIDUS_TEMPERATURE_K
        current_solid = (q >= GRAIN_Q_MIN) & ~reset
        owner_next, ambiguous_next = propagate_lineage(
            owner,
            ambiguous,
            owner_orientation,
            dominant,
            previous_solid,
            current_solid,
            reset,
            model.grid_shape,
        )
        seed = nucleus_owner_seed(
            diagnostics.threshold.event_hard,
            diagnostics.implantation.write_hard,
            diagnostics.implantation.q_after,
            stencil,
            site_owner_ids,
        )
        seeded = seed > 0
        owner_next = jnp.where(seeded, seed, owner_next)
        ambiguous_next = jnp.where(seeded, False, ambiguous_next)
        implanted_now = implanted_sites(
            diagnostics.threshold.event_hard,
            diagnostics.implantation.write_hard,
            stencil,
        )
        first_event = diagnostics.threshold.event_hard & (event_step < 0)
        event_step_next = jnp.where(first_event, step_index + 1, event_step)
        per_site_written = jnp.sum(
            diagnostics.implantation.write_hard[stencil.target_cell_indices]
            & stencil.target_valid,
            axis=1,
        ).astype(jnp.int32)
        written_next = jnp.where(first_event, per_site_written, written_cells)
        seed_counts = jnp.bincount(
            seed,
            length=int(owner_orientation.shape[0]),
        )[site_owner_ids].astype(jnp.int32)
        initial_next = jnp.where(first_event, seed_counts, initial_owner_cells)
        safe_index = jnp.minimum(sample_index, samples - 1)
        should_sample = (sample_index < samples) & (
            step_index + 1 == sample_steps_jax[safe_index]
        )

        def record(histories):
            counts_value, q_value, temperature_value, index_value = histories
            owner_counts = jnp.bincount(
                owner_next,
                length=int(owner_orientation.shape[0]),
            )[site_owner_ids].astype(jnp.int32)
            counts_value = counts_value.at[index_value].set(owner_counts)
            q_value = q_value.at[index_value].set(q[stencil.site_linear_indices])
            temperature_value = temperature_value.at[index_value].set(
                temperature[stencil.site_linear_indices]
            )
            return counts_value, q_value, temperature_value, index_value + 1

        count_history, q_history, temperature_history, sample_index = jax.lax.cond(
            should_sample,
            record,
            lambda histories: histories,
            (count_history, q_history, temperature_history, sample_index),
        )
        return (
            state_next,
            owner_next,
            ambiguous_next,
            current_solid,
            ever_liquid | reset,
            implanted | implanted_now,
            event_step_next,
            written_next,
            initial_next,
            count_history,
            q_history,
            temperature_history,
            sample_index,
        ), None

    @jax.jit
    def run(value):
        return jax.lax.scan(
            one_step,
            value,
            jnp.arange(int(case["n_steps"]), dtype=jnp.int32),
        )[0]

    host = jax.device_get(run(carry))
    num_sites = stencil.num_sites
    final_counts = np.bincount(
        np.asarray(host[1]).clip(min=0),
        minlength=int(owner_orientation.shape[0]),
    )[np.asarray(site_owner_ids)[:num_sites]]
    return {
        "sample_steps": sample_steps,
        "owner_counts": np.asarray(host[9])[:, :num_sites],
        "q_site": np.asarray(host[10])[:, :num_sites],
        "temperature_site_K": np.asarray(host[11])[:, :num_sites],
        "event_step": np.asarray(host[6])[:num_sites],
        "written_support_cells": np.asarray(host[7])[:num_sites],
        "initial_owner_cells": np.asarray(host[8])[:num_sites],
        "implanted": np.asarray(host[5])[:num_sites],
        "final_owner_cells": final_counts.astype(np.int32),
        "finite": bool(np.all(np.isfinite(np.asarray(host[0].eta)))),
        "maximum_initial_owner": int(maximum_initial_owner),
        "final_owner": np.asarray(host[1], dtype=np.int32),
        "final_ambiguous": np.asarray(host[2], dtype=bool),
        "ever_liquid": np.asarray(host[4], dtype=bool),
        "final_q": np.sum(np.asarray(host[0].eta) ** 2, axis=1).astype(np.float32),
        "final_temperature_K": np.asarray(host[0].temperature_prev, dtype=np.float32),
    }


def classify_volume_history(
    sample_steps,
    owner_counts,
    event_step,
    initial_owner_cells,
    final_owner_cells,
    *,
    thresholds=FateThresholds(),
):
    sample_steps = np.asarray(sample_steps, dtype=np.int32)
    values = np.asarray(owner_counts, dtype=np.int32)
    event = int(event_step)
    initial = int(initial_owner_cells)
    final = int(final_owner_cells)
    after = values[sample_steps >= max(event, 0)] if event >= 0 else np.empty(0, dtype=int)
    peak = int(max([initial, final, *after.tolist()])) if event >= 0 else 0
    initial_denominator = max(initial, 1)
    peak_denominator = max(peak, 1)
    tail = values[sample_steps >= max(int(sample_steps[-1]) - thresholds.tail_steps, 0)]
    tail_peak = int(max([final, *tail.tolist()])) if tail.size else final
    final_to_initial = final / initial_denominator
    final_to_peak = final / peak_denominator
    losing = bool(
        event >= 0
        and initial > 0
        and (
            final < thresholds.minimum_domain_cells
            or final_to_peak < thresholds.losing_peak_fraction
        )
    )
    growing = bool(
        event >= 0
        and initial > 0
        and final >= thresholds.minimum_domain_cells
        and final_to_initial >= thresholds.growing_initial_multiple
        and final >= thresholds.final_tail_peak_fraction * max(tail_peak, 1)
    )
    fate = "shrunk" if losing else "grew" if growing else "intermediate"
    return {
        "fate": fate,
        "initial_owner_cells": initial,
        "peak_owner_cells": peak,
        "final_owner_cells": final,
        "final_to_initial": float(final_to_initial),
        "final_to_peak": float(final_to_peak),
        "tail_peak_owner_cells": tail_peak,
    }


def summarize_selected_run(selection_rows, result, confirmation_rows=()):
    rows = []
    for probe_id, selected in enumerate(selection_rows):
        fate = classify_volume_history(
            result["sample_steps"],
            result["owner_counts"][:, probe_id],
            result["event_step"][probe_id],
            result["initial_owner_cells"][probe_id],
            result["final_owner_cells"][probe_id],
        )
        rows.append(
            {
                **selected,
                "actual_event_step": int(result["event_step"][probe_id]),
                "implanted": bool(result["implanted"][probe_id]),
                "written_support_cells": int(result["written_support_cells"][probe_id]),
                **fate,
            }
        )
    groups = {}
    for name in ("short", "middle", "long"):
        selected = [row for row in rows if row["competition_group"] == name]
        groups[name] = {
            "site_count": len(selected),
            "implanted_count": sum(bool(row["implanted"]) for row in selected),
            "shrunk_count": sum(row["fate"] == "shrunk" for row in selected),
            "grew_count": sum(row["fate"] == "grew" for row in selected),
            "median_final_to_initial": float(
                np.median([row["final_to_initial"] for row in selected])
            ),
        }
    finite_rows = [
        row
        for row in rows
        if np.isfinite(row["final_to_initial"]) and row["free_steps_q01"] >= 0
    ]
    correlation = stats.spearmanr(
        [row["free_steps_q01"] for row in finite_rows],
        [row["final_to_initial"] for row in finite_rows],
    )
    confirmation_rows = list(confirmation_rows)
    confirmations_pass = bool(confirmation_rows) and all(
        row["confirmed"] for row in confirmation_rows
    )
    required_short = int(np.ceil(0.75 * groups["short"]["site_count"]))
    required_long = int(np.ceil(0.75 * groups["long"]["site_count"]))
    sparse_pattern_pass = bool(
        groups["short"]["shrunk_count"] >= required_short
        and groups["long"]["grew_count"] >= required_long
        and float(correlation.statistic) >= 0.6
    )
    capability_pass = bool(sparse_pattern_pass and confirmations_pass)
    return {
        "rows": rows,
        "summary": {
            "capability_pass": capability_pass,
            "sparse_pattern_pass": sparse_pattern_pass,
            "groups": groups,
            "required_short_shrunk": required_short,
            "required_long_grew": required_long,
            "spearman_free_steps_vs_final_ratio": float(correlation.statistic),
            "spearman_pvalue": float(correlation.pvalue),
            "confirmations_pass": confirmations_pass,
            "confirmation_count": len(confirmation_rows),
        },
    }


def confirmation_site_ids(selection_rows):
    short = sorted(
        (row for row in selection_rows if row["competition_group"] == "short"),
        key=lambda row: row["free_steps_q01"],
    )[:2]
    long = sorted(
        (row for row in selection_rows if row["competition_group"] == "long"),
        key=lambda row: -row["free_steps_q01"],
    )[:2]
    return short + long


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in fields} for row in rows)


def write_json(path, value):
    def safe(item):
        if isinstance(item, dict):
            return {str(key): safe(val) for key, val in item.items()}
        if isinstance(item, (list, tuple)):
            return [safe(val) for val in item]
        if isinstance(item, np.ndarray):
            return safe(item.tolist())
        if isinstance(item, (np.integer,)):
            return int(item)
        if isinstance(item, (np.floating, float)):
            number = float(item)
            return number if np.isfinite(number) else None
        if isinstance(item, (np.bool_, bool)):
            return bool(item)
        return item

    Path(path).write_text(
        json.dumps(safe(value), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def save_compact_selected_arrays(path, result):
    np.savez_compressed(
        path,
        sample_steps=result["sample_steps"],
        owner_counts=result["owner_counts"],
        q_site=result["q_site"],
        temperature_site_K=result["temperature_site_K"],
        event_step=result["event_step"],
        written_support_cells=result["written_support_cells"],
        initial_owner_cells=result["initial_owner_cells"],
        final_owner_cells=result["final_owner_cells"],
        implanted=result["implanted"].astype(np.uint8),
    )


def compact_lineage_slices(case, result):
    shape = tuple(int(value) for value in case["config"].grid_shape)
    owner = result["final_owner"].reshape(shape)
    ambiguous = result["final_ambiguous"].reshape(shape)
    q = result["final_q"].reshape(shape)
    temperature = result["final_temperature_K"].reshape(shape)
    maximum = int(result["maximum_initial_owner"])
    solid = (q >= GRAIN_Q_MIN) & (temperature < LIQUIDUS_TEMPERATURE_K)
    lineage = np.zeros(shape, dtype=np.uint8)
    lineage[solid & ~ambiguous & (owner > 0) & (owner <= maximum)] = 1
    lineage[solid & ~ambiguous & (owner > maximum)] = 2
    lineage[solid & (ambiguous | (owner == 0))] = 3
    y_indices = np.linspace(0, shape[1] - 1, 5).round().astype(np.int32)
    x_indices = np.linspace(
        int(round(STABLE_X_MM[0] / case["config"].spacing[0])),
        int(round(STABLE_X_MM[1] / case["config"].spacing[0])),
        5,
    ).clip(0, shape[2] - 1).astype(np.int32)
    return {
        "xz": lineage[:, y_indices, :].astype(np.uint8),
        "yz": np.stack([lineage[:, :, index] for index in x_indices]).astype(np.uint8),
        "y_indices": y_indices,
        "x_indices": x_indices,
    }


def analyze_existing_population(case, ghost, result_dir):
    """Join an existing full-lineage population result to natural ghost clocks."""
    result_dir = Path(result_dir)
    report = json.loads(
        (result_dir / "reports" / "report.json").read_text(encoding="utf-8")
    )
    if not (
        float(report["power_W"]) == float(case["power_W"])
        and float(report["scan_velocity_mm_per_s"])
        == float(case["scan_velocity_mm_per_s"])
        and float(report["density_m3"]) == float(case["bank"].proposal_density_m3)
    ):
        raise ValueError("existing population result does not match the probe case")
    arrays = np.load(result_dir / "numpy" / "final_lineage.npz")
    owner = np.asarray(arrays["owner"], dtype=np.int32).reshape(-1)
    ambiguous = np.asarray(arrays["ambiguous"], dtype=bool).reshape(-1)
    ever = np.asarray(arrays["ever_liquid"], dtype=bool).reshape(-1)
    final_solid = np.asarray(arrays["final_solid"], dtype=bool).reshape(-1)
    with (result_dir / "reports" / "lifecycle.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        lifecycle = list(csv.DictReader(stream))
    maximum = int(report["maximum_initial_owner"])
    site_owner_ids = maximum + 1 + np.arange(len(lifecycle), dtype=np.int32)
    counts = np.bincount(
        owner.clip(min=0), minlength=int(site_owner_ids[-1]) + 1
    )[site_owner_ids]
    natural_rows = ghost_site_rows(case, ghost)["natural"]
    linear = np.asarray(case["bank"].site_linear_indices, dtype=np.int32)
    coordinates = np.asarray(case["centroids"])[linear]
    site_rows = []
    for site_id, row in enumerate(lifecycle):
        written = int(row["written_support_cells"])
        final = int(counts[site_id])
        ratio = final / max(written, 1)
        site_rows.append(
            {
                **natural_rows[site_id],
                "raw_event": row["raw_event"].lower() == "true",
                "implanted": row["implanted"].lower() == "true",
                "written_support_cells": written,
                "final_owner_cells": final,
                "final_to_written": float(ratio),
                "large_final_domain": bool(final >= PROBE_MIN_DOMAIN_CELLS),
                "shrunk": bool(
                    row["implanted"].lower() == "true"
                    and (final < PROBE_MIN_DOMAIN_CELLS or ratio < 0.25)
                ),
                "grew": bool(
                    row["implanted"].lower() == "true"
                    and final >= PROBE_MIN_DOMAIN_CELLS
                    and ratio >= 2.0
                ),
                "x_mm": float(coordinates[site_id, 0]),
                "y_mm": float(coordinates[site_id, 1]),
                "z_mm": float(coordinates[site_id, 2]),
            }
        )
    shape = tuple(int(value) for value in case["config"].grid_shape)
    owner_3d = owner.reshape(shape)
    ambiguous_3d = ambiguous.reshape(shape)
    ever_3d = ever.reshape(shape)
    solid_3d = final_solid.reshape(shape)
    tracked = solid_3d & ever_3d
    equiaxed = tracked & ~ambiguous_3d & (owner_3d > maximum)
    unowned = tracked & (ambiguous_3d | (owner_3d == 0))
    columnar = substrate_connected_columnar_mask(
        solid_3d, ever_3d, equiaxed | unowned
    ) & tracked & ~equiaxed & ~unowned
    spacing_x = float(case["config"].spacing[0])
    x_centers = (np.arange(shape[2]) + 0.5) * spacing_x
    x_mask = (x_centers >= STABLE_X_MM[0]) & (x_centers <= STABLE_X_MM[1])
    spacing_z_um = 1000.0 * float(case["config"].spacing[2])
    bin_cells = max(1, int(round(10.0 / spacing_z_um)))
    bin_rows = []
    for start in range(0, shape[0], bin_cells):
        stop = min(shape[0], start + bin_cells)
        region = np.zeros(shape, dtype=bool)
        region[start:stop, :, x_mask] = True
        track = tracked & region
        count = int(np.count_nonzero(track))
        center_low = start * spacing_z_um
        center_high = stop * spacing_z_um
        sites = [
            row
            for row in site_rows
            if row["implanted"]
            and STABLE_X_MM[0] <= row["x_mm"] <= STABLE_X_MM[1]
            and center_low <= 1000.0 * row["z_mm"] < center_high
        ]
        large = sum(bool(row["large_final_domain"]) for row in sites)
        grew = sum(bool(row["grew"]) for row in sites)
        ratios = [row["final_to_written"] for row in sites]
        columnar_share = float(np.count_nonzero(columnar & region) / max(count, 1))
        equiaxed_share = float(np.count_nonzero(equiaxed & region) / max(count, 1))
        ambiguous_share = float(np.count_nonzero(unowned & region) / max(count, 1))
        bin_rows.append(
            {
                "z_low_um": float(center_low),
                "z_high_um": float(center_high),
                "tracked_cells": count,
                "implanted_site_count": len(sites),
                "large_final_site_count": large,
                "grew_site_count": grew,
                "median_final_to_written": float(np.median(ratios)) if ratios else np.nan,
                "source_columnar_share": columnar_share,
                "nucleated_lineage_share": equiaxed_share,
                "ambiguous_share": ambiguous_share,
                "operational_columnar_only": bool(
                    len(sites) >= 3
                    and large == 0
                    and columnar_share >= 0.95
                ),
                "growth_region": bool(
                    len(sites) >= 3
                    and grew >= int(np.ceil(0.5 * len(sites)))
                    and np.median(ratios) >= 2.0
                ),
            }
        )
    implanted_rows = [row for row in site_rows if row["implanted"]]
    return {
        "site_rows": site_rows,
        "bin_rows": bin_rows,
        "summary": {
            "implanted_count": len(implanted_rows),
            "shrunk_count": sum(bool(row["shrunk"]) for row in implanted_rows),
            "grew_count": sum(bool(row["grew"]) for row in implanted_rows),
            "large_final_domain_count": sum(
                bool(row["large_final_domain"]) for row in implanted_rows
            ),
            "columnar_only_bin_count": sum(
                bool(row["operational_columnar_only"]) for row in bin_rows
            ),
            "growth_bin_count": sum(bool(row["growth_region"]) for row in bin_rows),
        },
    }
