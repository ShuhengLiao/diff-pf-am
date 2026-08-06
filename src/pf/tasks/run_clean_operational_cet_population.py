"""Run clean algebraic-zeta AC+nucleation with explicit grain lineage."""
import argparse
import csv
import json
from pathlib import Path
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from src.neper_mesh import parse_tesr
from src.pf.gaussian_nucleation.compact_sphere.ambbench_case0 import (
    build_compact_sphere_case0_problem,
)
from src.pf.gaussian_nucleation.compact_sphere.threshold import (
    truncated_gaussian_undercooling,
)
from src.pf.independent_zeta.liquid_memory import (
    GRAIN_Q_MIN,
    erase_fully_liquid_orientation,
    propagate_epitaxial_owners,
    update_fully_liquid_history,
)
from src.pf.independent_zeta.model import (
    IndependentZetaState,
    algebraic_phase,
    make_independent_zeta_integrator,
)
from src.pf.independent_zeta.operational_cet import (
    substrate_connected_columnar_mask,
)
from src.pf.independent_zeta.overlapping_compact import (
    apply_overlapping_compact_spheres,
    build_overlap_permitting_bank,
    build_overlap_permitting_stencil,
    overlapping_nucleus_owner_seed,
)
from src.pf.tasks.run_compact_sphere_cet_domain_threshold_sweep import (
    cet_topology_metrics,
)
from src.pf.tasks.run_independent_cet_probes import (
    CHUNK,
    N_STEPS,
    PROPOSAL_DENSITY_M3,
)
from src.pf.tasks.run_yang2021_radius12_cet_gate import (
    Q_WRITE_MAX,
    _exact_problem,
    _radius12_sphere,
)
from src.pf.tasks.run_yang_survival_existence_probes import (
    YANG_PHASE_BETA,
    yang_interface_decision,
)


FRAME_STRIDE = 250
KINETIC_SCALE = 4.0
RELEASE_ZETA_MIN = 0.5


class LineagePopulationState(NamedTuple):
    eta: jax.Array
    zeta: jax.Array
    temperature_prev: jax.Array
    ever_thermally_molten: jax.Array
    fired: jax.Array
    captured: jax.Array
    owner: jax.Array
    previous_solid: jax.Array
    orphan_ever: jax.Array


def _write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _safe_fraction(numerator, denominator):
    return float(int(numerator) / max(int(denominator), 1))


def _owner_contract(problem, stencil):
    shape = tuple(int(value) for value in problem["config"].grid_shape)
    cells = int(np.prod(shape))
    grid, grain_ids = parse_tesr("data/neper/full1/raster.tesr")
    if tuple(reversed(grid)) != shape or grain_ids.shape != (cells,):
        raise RuntimeError("Neper owner field does not match the Case-0 grid")
    initial_orientation = np.asarray(
        problem["initial_orientation_indices"], dtype=np.int32
    )
    maximum_original_owner = int(np.max(grain_ids))
    owner_orientation = np.full(
        (maximum_original_owner + 1 + stencil.num_padded_sites,),
        -1,
        dtype=np.int32,
    )
    owner_orientation[grain_ids] = initial_orientation
    if not np.array_equal(
        owner_orientation[grain_ids], initial_orientation
    ):
        raise RuntimeError("one Neper owner maps to multiple orientations")
    site_owner_ids = (
        maximum_original_owner
        + 1
        + np.arange(stencil.num_padded_sites, dtype=np.int32)
    )
    owner_orientation[site_owner_ids] = np.asarray(
        stencil.orientations, dtype=np.int32
    )
    return (
        jnp.asarray(grain_ids, dtype=jnp.int32),
        jnp.asarray(owner_orientation, dtype=jnp.int32),
        jnp.asarray(site_owner_ids, dtype=jnp.int32),
        maximum_original_owner,
    )


def run(
    out_dir,
    n_steps=N_STEPS,
    frame_stride=FRAME_STRIDE,
    proposal_density_m3=PROPOSAL_DENSITY_M3,
):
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
    reports_dir = out_dir / "reports"
    numpy_dir = out_dir / "numpy"
    reports_dir.mkdir(parents=True, exist_ok=True)
    numpy_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    sphere = _radius12_sphere()._replace(q_write_max=Q_WRITE_MAX)
    problem = build_compact_sphere_case0_problem(
        n_steps=int(n_steps),
        chunk=min(CHUNK, int(n_steps)),
        bank_seed=0,
        proposal_density_m3=0.0,
        sphere_config=sphere,
        case="full1",
        n_grains=64000,
    )
    problem = dict(problem)
    problem, parameters, zeta_parameters, coefficients = _exact_problem(problem)
    parameters = parameters._replace(kinetic_scale=KINETIC_SCALE)
    model = problem["config"]._replace(anisotropy_epsilon=0.0)
    problem["config"] = model
    if parameters.anisotropy_epsilon not in (None, 0.0):
        raise RuntimeError("operational AC+nucleation probe must be isotropic")

    bank = build_overlap_permitting_bank(
        model,
        sphere,
        problem["initial_orientation_indices"],
        float(proposal_density_m3),
        seed=0,
    )
    stencil = build_overlap_permitting_stencil(model, bank, sphere)
    initial_owner, owner_orientation, site_owner_ids, maximum_original_owner = (
        _owner_contract(problem, stencil)
    )
    if int(np.max(np.asarray(site_owner_ids))) > np.iinfo(np.uint16).max:
        raise RuntimeError("owner ids no longer fit the saved uint16 contract")

    integrate = make_independent_zeta_integrator(
        model,
        sphere,
        1609.0,
        dynamic=False,
        phase_beta=YANG_PHASE_BETA,
    )
    critical = truncated_gaussian_undercooling(
        stencil.threshold_uniform, 12.0, 6.0
    )
    temperature_at_step = problem["temperature_at_step"]
    thermal = problem["thermal_parameters"]
    initial_temperature = temperature_at_step(0, thermal)
    temperature_flat = jnp.reshape(initial_temperature, (-1,))
    zeta_initial = algebraic_phase(
        temperature_flat, 1609.0, beta=YANG_PHASE_BETA
    ).astype(problem["initial_eta"].dtype)
    false_site = jnp.zeros((stencil.num_padded_sites,), dtype=bool)
    cells = int(problem["initial_eta"].shape[0])
    treatment = LineagePopulationState(
        eta=problem["initial_eta"],
        zeta=zeta_initial,
        temperature_prev=temperature_flat,
        ever_thermally_molten=false_site,
        fired=false_site,
        captured=false_site,
        owner=initial_owner,
        previous_solid=jnp.ones((cells,), dtype=bool),
        orphan_ever=jnp.zeros((cells,), dtype=bool),
    )
    control = IndependentZetaState(
        eta=problem["initial_eta"],
        zeta=zeta_initial,
        temperature_prev=temperature_flat,
    )
    above = jnp.zeros((cells,), dtype=bool)
    fully_liquid = jnp.zeros((cells,), dtype=bool)
    event_step = jnp.full(
        (stencil.num_padded_sites,), -1, dtype=jnp.int32
    )
    event_temperature = jnp.full(
        (stencil.num_padded_sites,), jnp.nan, dtype=temperature_flat.dtype
    )
    shape = tuple(int(value) for value in model.grid_shape)
    spacing_zyx_um = tuple(
        1000.0 * float(value) for value in model.spacing[::-1]
    )

    @jax.jit
    def run_chunk(
        treatment_value,
        control_value,
        above_value,
        fully_liquid_value,
        event_step_value,
        event_temperature_value,
        step_start,
        count,
    ):
        def body(carry, offset):
            (
                current,
                current_control,
                current_above,
                current_fully_liquid,
                first_step,
                first_temperature,
            ) = carry
            next_temperature = temperature_at_step(
                step_start + offset + 1, thermal
            )
            eta_ac, zeta_next = integrate(
                current.eta,
                current.zeta,
                current.temperature_prev,
                next_temperature,
                parameters,
                zeta_parameters,
            )
            control_eta, control_zeta = integrate(
                current_control.eta,
                current_control.zeta,
                current_control.temperature_prev,
                next_temperature,
                parameters,
                zeta_parameters,
            )
            temperature = jnp.reshape(next_temperature, (-1,))
            above_next, fully_liquid_next = update_fully_liquid_history(
                zeta_next,
                temperature,
                current_above,
                current_fully_liquid,
                model.nucleation.liquidus_temperature,
            )
            eta_ac, held_zero = erase_fully_liquid_orientation(
                eta_ac,
                zeta_next,
                fully_liquid_next,
                release_zeta_min=RELEASE_ZETA_MIN,
            )
            control_eta, _ = erase_fully_liquid_orientation(
                control_eta,
                control_zeta,
                fully_liquid_next,
                release_zeta_min=RELEASE_ZETA_MIN,
            )
            q_before = jnp.sum(eta_ac**2, axis=1)
            dominant_before = jnp.argmax(eta_ac, axis=1).astype(jnp.int32)
            solid_before = q_before >= GRAIN_Q_MIN
            owner_ac, _, orphan_ac = propagate_epitaxial_owners(
                current.owner,
                owner_orientation,
                dominant_before,
                current.previous_solid,
                solid_before,
                held_zero,
                shape,
            )
            previous_site_temperature = current.temperature_prev[
                stencil.site_linear_indices
            ]
            site_temperature = temperature[stencil.site_linear_indices]
            ever_molten, event, captured_now = yang_interface_decision(
                q_before[stencil.site_linear_indices],
                previous_site_temperature,
                site_temperature,
                stencil.site_valid,
                current.ever_thermally_molten,
                current.fired,
                current.captured,
                critical,
                jnp.asarray(
                    model.nucleation.liquidus_temperature, eta_ac.dtype
                ),
            )
            eta_next, implantation = apply_overlapping_compact_spheres(
                eta_ac, event, stencil, sphere
            )
            q_after = jnp.sum(eta_next**2, axis=1)
            dominant_after = jnp.argmax(eta_next, axis=1).astype(jnp.int32)
            solid_after = q_after >= GRAIN_Q_MIN
            nucleus_seed = overlapping_nucleus_owner_seed(
                event,
                stencil,
                implantation.write_hard,
                dominant_after,
                site_owner_ids,
            )
            nucleus_seed = jnp.where(solid_after, nucleus_seed, 0)
            owner_next = jnp.where(nucleus_seed > 0, nucleus_seed, owner_ac)
            orphan_next = (
                current.orphan_ever
                | orphan_ac
                | (solid_after & ~solid_before & (owner_next == 0))
            )
            first_event = event & (first_step < 0)
            return (
                LineagePopulationState(
                    eta=eta_next,
                    zeta=zeta_next,
                    temperature_prev=temperature,
                    ever_thermally_molten=ever_molten,
                    fired=current.fired | event,
                    captured=current.captured | captured_now,
                    owner=owner_next,
                    previous_solid=solid_after,
                    orphan_ever=orphan_next,
                ),
                IndependentZetaState(
                    eta=control_eta,
                    zeta=control_zeta,
                    temperature_prev=temperature,
                ),
                above_next,
                fully_liquid_next,
                jnp.where(first_event, step_start + offset + 1, first_step),
                jnp.where(
                    first_event, site_temperature, first_temperature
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
            (
                treatment_value,
                control_value,
                above_value,
                fully_liquid_value,
                event_step_value,
                event_temperature_value,
            ),
            offsets,
        )[0]

    frame_steps = []
    dominant_frames = []
    owner_frames = []
    solid_frames = []
    fully_liquid_frames = []
    frame_rows = []

    def capture(completed):
        eta, owner_host, fully_host, fired_host = jax.device_get(
            (
                treatment.eta,
                treatment.owner,
                fully_liquid,
                treatment.fired,
            )
        )
        eta = np.asarray(eta)
        q = np.sum(eta**2, axis=1).reshape(shape)
        solid = q >= GRAIN_Q_MIN
        dominant = np.argmax(eta, axis=1).reshape(shape)
        owner_field = np.asarray(owner_host, dtype=np.int32).reshape(shape)
        fully = np.asarray(fully_host, dtype=bool).reshape(shape)
        track = solid & fully
        equiaxed = track & (owner_field > maximum_original_owner)
        original = track & (owner_field > 0) & (
            owner_field <= maximum_original_owner
        )
        frame_steps.append(int(completed))
        dominant_frames.append(dominant.astype(np.uint8))
        owner_frames.append(owner_field.astype(np.uint16))
        solid_frames.append(solid)
        fully_liquid_frames.append(fully)
        frame_rows.append(
            {
                "step": int(completed),
                "time_us": float(completed * model.dt * 1.0e6),
                "fired_site_count": int(
                    np.count_nonzero(np.asarray(fired_host)[: stencil.num_sites])
                ),
                "track_solid_cell_count": int(np.count_nonzero(track)),
                "original_owner_fraction": _safe_fraction(
                    np.count_nonzero(original), np.count_nonzero(track)
                ),
                "nucleus_owner_fraction": _safe_fraction(
                    np.count_nonzero(equiaxed), np.count_nonzero(track)
                ),
                "unowned_fraction": _safe_fraction(
                    np.count_nonzero(track & (owner_field == 0)),
                    np.count_nonzero(track),
                ),
            }
        )
        print(json.dumps(frame_rows[-1]), flush=True)

    capture(0)
    for step_start in range(0, int(n_steps), CHUNK):
        count = min(CHUNK, int(n_steps) - step_start)
        (
            treatment,
            control,
            above,
            fully_liquid,
            event_step,
            event_temperature,
        ) = run_chunk(
            treatment,
            control,
            above,
            fully_liquid,
            event_step,
            event_temperature,
            jnp.asarray(step_start, dtype=jnp.int32),
            jnp.asarray(count, dtype=jnp.int32),
        )
        completed = step_start + count
        if completed % int(frame_stride) == 0 or completed == int(n_steps):
            capture(completed)

    (
        eta,
        zeta,
        owner_host,
        orphan_host,
        fired_host,
        captured_host,
        control_eta,
        fully_host,
        event_step_host,
        event_temperature_host,
    ) = jax.device_get(
        (
            treatment.eta,
            treatment.zeta,
            treatment.owner,
            treatment.orphan_ever,
            treatment.fired,
            treatment.captured,
            control.eta,
            fully_liquid,
            event_step,
            event_temperature,
        )
    )
    eta = np.asarray(eta)
    control_eta = np.asarray(control_eta)
    q = np.sum(eta**2, axis=1).reshape(shape)
    control_q = np.sum(control_eta**2, axis=1).reshape(shape)
    solid = q >= GRAIN_Q_MIN
    control_solid = control_q >= GRAIN_Q_MIN
    fully = np.asarray(fully_host, dtype=bool).reshape(shape)
    owner_field = np.asarray(owner_host, dtype=np.int32).reshape(shape)
    orphan_field = np.asarray(orphan_host, dtype=bool).reshape(shape)
    track_solid = solid & fully
    control_track_solid = control_solid & fully
    equiaxed = track_solid & (owner_field > maximum_original_owner)
    original_lineage = (
        track_solid
        & (owner_field > 0)
        & (owner_field <= maximum_original_owner)
    )
    geometrically_connected = substrate_connected_columnar_mask(
        solid, fully, equiaxed
    )
    columnar = original_lineage & geometrically_connected
    topology, section_rows = cet_topology_metrics(
        equiaxed,
        columnar,
        track_solid,
        spacing_zyx_um,
    )
    union = track_solid | control_track_solid
    intersection = track_solid & control_track_solid
    solid_iou = _safe_fraction(
        np.count_nonzero(intersection), np.count_nonzero(union)
    )
    track_fraction = _safe_fraction(
        np.count_nonzero(track_solid), np.count_nonzero(fully)
    )
    control_track_fraction = _safe_fraction(
        np.count_nonzero(control_track_solid), np.count_nonzero(fully)
    )
    baseline_shifted = bool(
        solid_iou < 0.95
        or abs(track_fraction - control_track_fraction) > 0.02
    )
    fired = np.asarray(fired_host, dtype=bool)[: stencil.num_sites]
    captured = np.asarray(captured_host, dtype=bool)[: stencil.num_sites]
    actual_site_owner_ids = np.asarray(site_owner_ids)[: stencil.num_sites]
    surviving_owner_ids = np.unique(owner_field[equiaxed])
    checks = {
        "maximum_equiaxed_share": bool(
            topology["maximum_equiaxed_share"] >= 0.5
        ),
        "equiaxed_y_span_fraction": bool(
            topology["maximum_equiaxed_y_span_fraction"] >= 0.8
        ),
        "columnar_z_reach_fraction": bool(
            topology["minimum_columnar_z_reach_fraction"] <= 0.8
        ),
        "sustained_cet_band_um": bool(
            topology["maximum_passing_band_um"] >= 20.0
        ),
    }
    report = {
        "task": "clean algebraic-zeta operational lineage CET population",
        "complete": True,
        "independent_probe": True,
        "default_solver_modified": False,
        "hard_forward_only": True,
        "nucleation_enabled": True,
        "anisotropy_epsilon": 0.0,
        "dynamic_zeta": False,
        "temperature_only_zeta": {
            "center_temperature_K": 1609.0,
            "phase_beta": YANG_PHASE_BETA,
        },
        "kinetic_scale": KINETIC_SCALE,
        "release_zeta_min": RELEASE_ZETA_MIN,
        "fixed_parameters": {
            "yang2021_coefficients": coefficients,
            "radius_um": float(sphere.radius_um),
            "interface_width_um": float(sphere.interface_width_um),
            "ac_substeps": int(sphere.ac_substeps),
            "q_write_max": float(sphere.q_write_max),
            "proposal_density_m3": float(proposal_density_m3),
            "bank_seed": 0,
            "accepted_site_count": int(stencil.num_sites),
        },
        "lineage_contract": {
            "original_owner_interval": [1, maximum_original_owner],
            "nucleus_owner_minimum": maximum_original_owner + 1,
            "fully_liquid_erases_original_owner": True,
            "partial_melt_retains_original_owner": True,
            "overlap_changes_eta_by_continuous_normalized_mixture": True,
            "owner_winner_changes_eta": False,
        },
        "population": {
            "fired_site_count": int(np.count_nonzero(fired)),
            "captured_site_count": int(np.count_nonzero(captured)),
            "unresolved_site_count": int(
                stencil.num_sites - np.count_nonzero(fired | captured)
            ),
            "surviving_nucleus_owner_count": int(surviving_owner_ids.size),
            "track_solid_fraction": track_fraction,
            "control_track_solid_fraction": control_track_fraction,
            "treatment_control_track_solid_iou": solid_iou,
            "baseline_shifted": baseline_shifted,
            "original_owner_track_fraction": _safe_fraction(
                np.count_nonzero(original_lineage),
                np.count_nonzero(track_solid),
            ),
            "nucleus_owner_track_fraction": _safe_fraction(
                np.count_nonzero(equiaxed), np.count_nonzero(track_solid)
            ),
            "unowned_track_fraction": _safe_fraction(
                np.count_nonzero(track_solid & (owner_field == 0)),
                np.count_nonzero(track_solid),
            ),
            "historical_orphan_track_fraction": _safe_fraction(
                np.count_nonzero(track_solid & orphan_field),
                np.count_nonzero(track_solid),
            ),
        },
        "operational_cet": {
            "strict_four_metric_checks": checks,
            "topology": topology,
            "operational_success": bool(topology["pass"]),
        },
        "finite": bool(
            np.all(np.isfinite(eta))
            and np.all(np.isfinite(control_eta))
            and np.all(np.isfinite(np.asarray(zeta)))
        ),
        "n_steps": int(n_steps),
        "frame_stride": int(frame_stride),
        "elapsed_seconds": float(time.perf_counter() - started),
        "devices": [str(device) for device in jax.devices()],
    }
    np.savez_compressed(
        numpy_dir / "seed00_clean_operational_lineage_cet.npz",
        frame_steps=np.asarray(frame_steps, dtype=np.int32),
        dominant=np.stack(dominant_frames),
        owner=np.stack(owner_frames),
        solid=np.stack(solid_frames),
        fully_liquid=np.stack(fully_liquid_frames),
        final_q=q.astype(np.float32),
        final_control_q=control_q.astype(np.float32),
        final_track_solid=track_solid,
        final_control_track_solid=control_track_solid,
        final_equiaxed=equiaxed,
        final_original_lineage=original_lineage,
        final_operational_columnar=columnar,
        fired=fired,
        captured=captured,
        event_step=np.asarray(event_step_host)[: stencil.num_sites],
        event_temperature_K=np.asarray(event_temperature_host)[
            : stencil.num_sites
        ],
        site_linear_indices=np.asarray(stencil.site_linear_indices)[
            : stencil.num_sites
        ],
        site_orientations=np.asarray(stencil.orientations)[: stencil.num_sites],
        site_owner_ids=actual_site_owner_ids,
    )
    _write_csv(reports_dir / "frame_metrics.csv", frame_rows)
    _write_csv(reports_dir / "cet_sections.csv", section_rows)
    (reports_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"final_report": report}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-steps", type=int, default=N_STEPS)
    parser.add_argument("--frame-stride", type=int, default=FRAME_STRIDE)
    parser.add_argument(
        "--proposal-density-m3", type=float, default=PROPOSAL_DENSITY_M3
    )
    arguments = parser.parse_args()
    run(
        arguments.out_dir,
        n_steps=arguments.n_steps,
        frame_stride=arguments.frame_stride,
        proposal_density_m3=arguments.proposal_density_m3,
    )


if __name__ == "__main__":
    main()
