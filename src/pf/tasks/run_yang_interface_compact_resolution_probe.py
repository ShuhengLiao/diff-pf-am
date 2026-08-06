"""Compare D3 embryo decay at 2 um and 1 um local resolution."""
import argparse
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy import ndimage

from src.pf.gaussian_nucleation.compact_sphere.ambbench_case0 import (
    build_compact_sphere_case0_problem,
)
from src.pf.gaussian_nucleation.compact_sphere.config import (
    compact_sphere_interface_parameters,
)
from src.pf.gaussian_nucleation.compact_sphere.implantation import (
    apply_compact_spheres,
)
from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    build_compact_sphere_stencil,
)
from src.pf.independent_zeta.model import (
    IndependentZetaParameters,
    make_independent_zeta_integrator,
    stable_lp_upper_bound,
)
from src.pf.tasks.diagnose_yang_interface_compact_decay import (
    COMPONENT_NAMES,
    FINE_STEPS,
    _metric_function,
)
from src.pf.tasks.run_independent_cet_probes import (
    CHUNK,
    INTERFACE_WIDTH_UM,
    N_STEPS,
    PROPOSAL_DENSITY_M3,
    _descendant_mask,
    _one_site_bank,
    _parameters,
    _sphere,
)
from src.pf.tasks.run_yang_survival_existence_probes import (
    INTERFACE_Q_MAX,
    YANG_GAMMA_P,
    YANG_MG_OVER_MP,
    YANG_PHASE_BETA,
    _make_control_stepper,
)


PATCH_CELLS_2UM = 25
CASES = (
    ("dx2um_sub4", 2.0, 4),
    ("dx2um_sub16", 2.0, 16),
    ("dx1um_sub16", 1.0, 16),
)


def refine_by_two(values):
    """Linearly refine a cell-centered odd grid while preserving endpoints."""
    values = np.asarray(values)
    shape = values.shape[:3]
    coordinates = np.meshgrid(
        *(np.linspace(0.0, size - 1, 2 * size - 1) for size in shape),
        indexing="ij",
    )
    if values.ndim == 3:
        return ndimage.map_coordinates(values, coordinates, order=1, mode="nearest")
    channels = [
        ndimage.map_coordinates(
            values[..., channel], coordinates, order=1, mode="nearest"
        )
        for channel in range(values.shape[3])
    ]
    return np.stack(channels, axis=3)


def _extract_patch(values, center, cells):
    half = cells // 2
    slices = tuple(slice(index - half, index + half + 1) for index in center)
    return values[slices]


def _control_at_event(problem, sphere, parameters, zeta_parameters, event_step):
    initialize, step = _make_control_stepper(
        problem["config"],
        sphere,
        1609.0,
        YANG_PHASE_BETA,
        zeta_parameters,
    )
    temperature_at_step = problem["temperature_at_step"]
    thermal = problem["thermal_parameters"]
    state = initialize(
        problem["initial_eta"], temperature_at_step(0, thermal)
    )

    @jax.jit
    def run_chunk(state_value, step_start, count):
        def body(carry, offset):
            def active(values):
                temperature = temperature_at_step(
                    step_start + offset + 1, thermal
                )
                return step(values, temperature, parameters)

            return jax.lax.cond(
                offset < count, active, lambda values: values, carry
            ), None

        return jax.lax.scan(
            body,
            state_value,
            jnp.arange(CHUNK, dtype=jnp.int32),
        )[0]

    current = 0
    while current < event_step:
        count = min(CHUNK, event_step - current)
        state = run_chunk(
            state,
            jnp.asarray(current, dtype=jnp.int32),
            jnp.asarray(count, dtype=jnp.int32),
        )
        current += count
    return state


def _local_bank(problem, site, local_shape):
    bank = _one_site_bank(problem["bank"], site["site_id"])
    center = tuple(size // 2 for size in local_shape)
    linear = np.ravel_multi_index(center, local_shape)
    return bank._replace(site_linear_indices=jnp.asarray([linear], dtype=jnp.int32))


def _run_local_case(
    name,
    dx_um,
    substeps,
    problem,
    site,
    eta_2um,
    zeta_2um,
    temperature_patches_2um,
    parameters,
    zeta_parameters,
    numpy_dir,
):
    if dx_um == 2.0:
        eta_initial = eta_2um
        zeta_initial = zeta_2um
        temperature_patches = temperature_patches_2um
    else:
        eta_initial = refine_by_two(eta_2um)
        zeta_initial = refine_by_two(zeta_2um)
        temperature_patches = [
            refine_by_two(values) for values in temperature_patches_2um
        ]
    local_shape = eta_initial.shape[:3]
    model = problem["config"]._replace(
        grid_shape=local_shape,
        spacing=(dx_um / 1000.0,) * 3,
    )
    sphere = _sphere()._replace(
        ac_substeps=int(substeps), q_write_max=INTERFACE_Q_MAX
    )
    stability_upper_bound = stable_lp_upper_bound(
        model,
        sphere,
        zeta_parameters.m_p,
        zeta_parameters.kappa_p,
        parameters.m_g,
        gamma_p=zeta_parameters.gamma_p,
        safety=0.5,
    )
    if zeta_parameters.L_p > stability_upper_bound * (1.0 + 1.0e-6):
        raise RuntimeError(
            f"{name} L_p exceeds the explicit stability bound"
        )
    bank = _local_bank(problem, site, local_shape)
    stencil = build_compact_sphere_stencil(model, bank, sphere)
    eta_background = jnp.asarray(
        eta_initial.reshape((-1, eta_initial.shape[3])), dtype=jnp.float32
    )
    zeta_background = jnp.asarray(zeta_initial.reshape(-1), dtype=jnp.float32)
    event = stencil.site_valid
    eta_treatment, _, implantation = apply_compact_spheres(
        eta_background,
        event,
        jnp.zeros_like(event, dtype=eta_background.dtype),
        stencil,
        sphere,
    )
    support = (implantation.event_weight > 0.0) & implantation.write_hard
    eta_control = eta_background
    zeta_treatment = zeta_background
    zeta_control = zeta_background
    temperature_previous = jnp.asarray(
        temperature_patches[0].reshape(-1), dtype=jnp.float32
    )
    integrate = make_independent_zeta_integrator(
        model,
        sphere,
        1609.0,
        dynamic=True,
        phase_beta=YANG_PHASE_BETA,
    )

    @jax.jit
    def advance(
        eta_value,
        zeta_value,
        control_eta_value,
        control_zeta_value,
        previous_temperature,
        next_temperature,
    ):
        eta_next, zeta_next = integrate(
            eta_value,
            zeta_value,
            previous_temperature,
            next_temperature,
            parameters,
            zeta_parameters,
        )
        control_eta_next, control_zeta_next = integrate(
            control_eta_value,
            control_zeta_value,
            previous_temperature,
            next_temperature,
            parameters,
            zeta_parameters,
        )
        return eta_next, zeta_next, control_eta_next, control_zeta_next

    orientation = int(site["orientation"])
    metric_fn = _metric_function(model, parameters, orientation)
    selected_rows = []
    selected_fields = []
    for relative in range(max(FINE_STEPS) + 1):
        temperature = jnp.asarray(
            temperature_patches[relative].reshape(-1), dtype=jnp.float32
        )
        if relative in FINE_STEPS:
            values = jax.device_get(
                metric_fn(
                    eta_treatment,
                    zeta_treatment,
                    eta_control,
                    zeta_control,
                    temperature,
                    support,
                )
            )
            eta_host, zeta_host, control_host, support_host = jax.device_get(
                (eta_treatment, zeta_treatment, eta_control, support)
            )
            descendant, q, control_q, _ = _descendant_mask(
                eta_host,
                control_host,
                support_host,
                orientation,
                local_shape,
            )
            cell_volume_um3 = dx_um**3
            row = {
                "case": name,
                "relative_step": relative,
                "time_after_implant_us": (
                    relative * float(model.dt) * 1.0e6
                ),
                "descendant_cell_count": int(np.count_nonzero(descendant)),
                "descendant_volume_um3": float(
                    np.count_nonzero(descendant) * cell_volume_um3
                ),
                **{
                    key: (
                        bool(np.asarray(value))
                        if key == "finite"
                        else int(np.asarray(value))
                        if key == "local_visible_cell_count"
                        else float(np.asarray(value))
                    )
                    for key, value in values.items()
                },
            }
            selected_rows.append(row)
            center_y = local_shape[1] // 2
            eta_field = np.asarray(eta_host).reshape(local_shape + (-1,))
            selected_fields.append(
                (
                    eta_field[:, center_y, :, orientation].astype(np.float32),
                    q[:, center_y, :].astype(np.float32),
                    control_q[:, center_y, :].astype(np.float32),
                    np.asarray(zeta_host)
                    .reshape(local_shape)[:, center_y, :]
                    .astype(np.float32),
                    descendant[:, center_y, :],
                )
            )
        if relative == max(FINE_STEPS):
            break
        next_temperature = jnp.asarray(
            temperature_patches[relative + 1].reshape(-1), dtype=jnp.float32
        )
        (
            eta_treatment,
            zeta_treatment,
            eta_control,
            zeta_control,
        ) = advance(
            eta_treatment,
            zeta_treatment,
            eta_control,
            zeta_control,
            temperature_previous,
            next_temperature,
        )
        temperature_previous = next_temperature

    arrays = list(zip(*selected_fields))
    np.savez_compressed(
        numpy_dir / f"{name}.npz",
        relative_steps=np.asarray(FINE_STEPS, dtype=np.int32),
        target_eta_xz=np.asarray(arrays[0], dtype=np.float32),
        q_xz=np.asarray(arrays[1], dtype=np.float32),
        control_q_xz=np.asarray(arrays[2], dtype=np.float32),
        zeta_xz=np.asarray(arrays[3], dtype=np.float32),
        descendant_xz=np.asarray(arrays[4], dtype=bool),
        written_support=np.asarray(jax.device_get(support), dtype=bool),
    )
    initial_volume = selected_rows[0]["descendant_volume_um3"]
    final_volume = selected_rows[-1]["descendant_volume_um3"]
    return {
        "case": name,
        "dx_um": float(dx_um),
        "ac_substeps": int(substeps),
        "stability_upper_bound": float(stability_upper_bound),
        "effective_L_p": float(zeta_parameters.L_p),
        "grid_shape": list(local_shape),
        "physical_extent_um": [float((size - 1) * dx_um) for size in local_shape],
        "written_cell_count": int(
            np.count_nonzero(np.asarray(jax.device_get(support)))
        ),
        "written_volume_um3": float(
            np.count_nonzero(np.asarray(jax.device_get(support))) * dx_um**3
        ),
        "initial_descendant_volume_um3": initial_volume,
        "final_descendant_volume_um3": final_volume,
        "survived_to_50": bool(final_volume > 0.0),
        "nonshrinking_to_50": bool(final_volume >= initial_volume),
        "selected_rows": selected_rows,
    }


def run(out_dir, source_report):
    out_dir = Path(out_dir)
    source_report = Path(source_report)
    if out_dir.exists():
        live_log = out_dir / "logs" / "run.log"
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
    source = json.loads(source_report.read_text(encoding="utf-8"))
    site = source["site"]
    event_step = int(source["event_step"])
    L_p = float(source["effective_L_p"])
    sphere = _sphere()
    parameters = _parameters()
    problem = build_compact_sphere_case0_problem(
        n_steps=N_STEPS,
        chunk=CHUNK,
        bank_seed=0,
        proposal_density_m3=PROPOSAL_DENSITY_M3,
        sphere_config=sphere,
    )
    m_g, kappa_g = compact_sphere_interface_parameters(INTERFACE_WIDTH_UM)
    zeta_parameters = IndependentZetaParameters(
        m_p=m_g / YANG_MG_OVER_MP,
        kappa_p=kappa_g,
        L_p=L_p,
        gamma_p=YANG_GAMMA_P,
    )
    control = _control_at_event(
        problem, sphere, parameters, zeta_parameters, event_step
    )
    full_shape = tuple(int(value) for value in problem["config"].grid_shape)
    center = tuple(int(value) for value in site["coordinate_zyx"])
    half = PATCH_CELLS_2UM // 2
    slices = tuple(slice(index - half, index + half + 1) for index in center)
    eta_field = control.eta.reshape(full_shape + (-1,))
    zeta_field = control.zeta.reshape(full_shape)
    eta_2um, zeta_2um = jax.device_get(
        (eta_field[slices], zeta_field[slices])
    )
    temperature_at_step = problem["temperature_at_step"]
    thermal = problem["thermal_parameters"]
    temperature_patches_2um = []
    for relative in range(max(FINE_STEPS) + 1):
        field = temperature_at_step(event_step + relative, thermal).reshape(
            full_shape
        )
        temperature_patches_2um.append(
            np.asarray(jax.device_get(field[slices]), dtype=np.float32)
        )
    cases = [
        _run_local_case(
            name,
            dx_um,
            substeps,
            problem,
            site,
            np.asarray(eta_2um),
            np.asarray(zeta_2um),
            temperature_patches_2um,
            parameters,
            zeta_parameters,
            numpy_dir,
        )
        for name, dx_um, substeps in CASES
    ]
    by_name = {case["case"]: case for case in cases}
    temporal_control_difference_um3 = (
        by_name["dx2um_sub16"]["final_descendant_volume_um3"]
        - by_name["dx2um_sub4"]["final_descendant_volume_um3"]
    )
    spatial_refinement_difference_um3 = (
        by_name["dx1um_sub16"]["final_descendant_volume_um3"]
        - by_name["dx2um_sub16"]["final_descendant_volume_um3"]
    )
    report = {
        "task": "D3 fixed-8-um local spatial-resolution probe",
        "complete": True,
        "source_report": str(source_report),
        "site": site,
        "event_step": event_step,
        "effective_L_p": L_p,
        "physical_radius_um": float(sphere.radius_um),
        "physical_interface_width_um": float(sphere.interface_width_um),
        "cases": cases,
        "temporal_control_final_volume_difference_um3": (
            temporal_control_difference_um3
        ),
        "spatial_refinement_final_volume_difference_um3": (
            spatial_refinement_difference_um3
        ),
        "one_um_survival_pass": bool(
            by_name["dx1um_sub16"]["survived_to_50"]
            and by_name["dx1um_sub16"]["nonshrinking_to_50"]
        ),
        "soft_backward_executed": False,
        "elapsed_seconds": time.perf_counter() - started,
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
    }
    (reports_dir / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--source-report", type=Path, required=True)
    arguments = parser.parse_args()
    run(arguments.out_dir, arguments.source_report)


if __name__ == "__main__":
    main()
