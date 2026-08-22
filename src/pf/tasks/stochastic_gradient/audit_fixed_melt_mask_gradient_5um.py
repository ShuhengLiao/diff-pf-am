"""Audit fixed melt-mask steering at the late beta10 Adam states.

Figure contract:
    Core conclusion: determine whether a fixed thermal melt-mask term restores
        a useful southeast q-gradient at update 79 and whether that direction
        lowers the true hard morphology loss at finite radius.
    Evidence: normalized q-gradient directions at u79 and loss values at
        u57/u79/u95.
    Archetype: compact quantitative diagnostic; Python/matplotlib, PNG only.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.pf.gaussian_nucleation.hard_v2.backward_solver import (
    make_hard_v2_backward_forward,
)
from src.pf.gaussian_nucleation.hard_v2.solver import make_hard_v2_forward
from src.pf.ss316l_design.roi_vgg_design import (
    LIQUIDUS_TEMPERATURE_K,
    configure_vgg_target,
    melt_soft_mask,
    roi_bounding_box,
    roi_soft_boundary,
)
from src.pf.tasks.stochastic_gradient.audit_beta10_late_gradient_5um import (
    _auxiliary,
    component_closure,
    cosine,
    load_trajectory,
)
from src.pf.tasks.stochastic_gradient.audit_hard_v2_zero_gradient_layers_5um import (
    NONZERO_TOLERANCE,
    _run_compiled,
    _same_primal,
    _validate_result,
)
from src.pf.tasks.stochastic_gradient.audit_morphology_terminal_gradient_beta_5um import (
    normalizers_from_initial,
)
from src.pf.tasks.stochastic_gradient.hard_v2_real_target_vgg_induction_long import (
    _hard_maximum_xz,
    _track_xz,
    center_xz_artificial_boundary_mask,
    make_center_xz_thermal_monitor,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_backward_comparison_5um import (
    MEAN_UNDERCOOLING_K,
    POC_N_STEPS,
    Q_OCC_MAX,
    STD_UNDERCOOLING_K,
    _eta_xz,
    _hard_result_valid,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_event_time_poc_5um import (
    REMAT_CHUNK_STEPS,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_real_target_vgg_induction_20step_5um import (
    EXPECTED_BANK_SHA256,
    common_fixed_roi,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
    CAPACITY,
    INITIAL_PROCESS,
    TARGET_PROCESS,
    _boundary_image,
    _boundary_mse,
    _hard_record,
    process_from_q,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_beta10_50step_5um import (
    BOUNDARY_BETA,
    EXPECTED_NORMALIZERS,
)
from src.pf.vgg_design import vgg_bridge


DIAGNOSTIC_UPDATES = (57, 79, 95)
PROBE_RADII = (0.02, 0.05, 0.10)
LAMBDA_MASK = 0.5
MELT_GUARD_TOLERANCE = 1.0e-12
IMAGE_REPRODUCTION_RTOL = 1.0e-5
IMAGE_REPRODUCTION_ATOL = 1.0e-6
GRADIENT_REPRODUCTION_RTOL = 1.0e-3
GRADIENT_REPRODUCTION_ATOL = 1.0e-11
CSV_NAME = "fixed_melt_mask_gradient_audit_5um.csv"
PROBE_CSV_NAME = "fixed_melt_mask_hard_forward_probe_5um.csv"
FIGURE_NAME = "fixed_melt_mask_gradient_audit_5um.png"

CSV_FIELDS = (
    "update",
    "qP",
    "qv",
    "P",
    "v",
    "style_hat",
    "content_hat",
    "boundary_hat",
    "L_image",
    "mask_hat",
    "L_total",
    "guard",
    "style_qP",
    "style_qv",
    "style_q_norm",
    "content_qP",
    "content_qv",
    "content_q_norm",
    "boundary_qP",
    "boundary_qv",
    "boundary_q_norm",
    "image_qP",
    "image_qv",
    "image_q_norm",
    "mask_qP",
    "mask_qv",
    "mask_q_norm",
    "weighted_mask_norm",
    "new_total_qP",
    "new_total_qv",
    "new_total_q_norm",
    "cos_mask_image",
    "cos_mask_style",
    "cos_mask_content",
    "cos_mask_boundary",
    "cos_mask_descent_SE",
    "cos_new_descent_SE",
)

PROBE_FIELDS = (
    "radius",
    "qP",
    "qv",
    "P",
    "v",
    "style_hat",
    "content_hat",
    "boundary_hat",
    "L_image",
    "mask_hat",
    "L_total",
    "guard",
    "software_valid",
    "improves_L_image",
)


def melt_mask_mse(candidate, target):
    """Return the mean-square difference between equal-shaped melt masks."""
    left = jnp.asarray(candidate)
    right = jnp.asarray(target, dtype=left.dtype)
    if left.shape != right.shape or left.ndim != 2:
        raise ValueError("melt masks must share one two-dimensional shape")
    return jnp.mean((left - right) ** 2)


def normalized_mask_loss(candidate, target, initial_scale):
    """Normalize mask MSE by the frozen Initial-to-Target value."""
    scale = jnp.asarray(initial_scale, dtype=jnp.asarray(candidate).dtype)
    return melt_mask_mse(candidate, target) / scale


def compose_gradients(style, content, boundary, mask):
    """Compose the frozen image and image-plus-mask q-gradients."""
    components = {
        "style": np.asarray(style, dtype=np.float64),
        "content": np.asarray(content, dtype=np.float64),
        "boundary": np.asarray(boundary, dtype=np.float64),
        "mask": np.asarray(mask, dtype=np.float64),
    }
    if any(value.shape != (2,) for value in components.values()):
        raise ValueError("all q-gradients must have shape (2,)")
    if not all(np.all(np.isfinite(value)) for value in components.values()):
        raise FloatingPointError("all q-gradients must be finite")
    image = (
        0.5 * components["style"]
        + 0.5 * components["content"]
        + components["boundary"]
    )
    new_total = image + LAMBDA_MASK * components["mask"]
    return {**components, "image": image, "new_total": new_total}


def direction_diagnostics(gradients):
    """Return the requested mask/image cosines and southeast direction tests."""
    mask = np.asarray(gradients["mask"], dtype=np.float64)
    new_total = np.asarray(gradients["new_total"], dtype=np.float64)
    d_se = np.asarray((1.0, -1.0), dtype=np.float64) / np.sqrt(2.0)
    mask_descent = -mask
    new_descent = -new_total
    return {
        "cos_mask_image": cosine(mask, gradients["image"]),
        "cos_mask_style": cosine(mask, gradients["style"]),
        "cos_mask_content": cosine(mask, gradients["content"]),
        "cos_mask_boundary": cosine(mask, gradients["boundary"]),
        "cos_mask_descent_SE": cosine(mask_descent, d_se),
        "cos_new_descent_SE": cosine(new_descent, d_se),
        "mask_descent_is_SE": bool(mask_descent[0] > 0.0 and mask_descent[1] < 0.0),
        "new_descent_is_SE": bool(new_descent[0] > 0.0 and new_descent[1] < 0.0),
    }


def should_run_probes(new_total_gradient):
    """Probe any finite nonzero new descent direction that points southeast."""
    gradient = np.asarray(new_total_gradient, dtype=np.float64)
    if gradient.shape != (2,) or not np.all(np.isfinite(gradient)):
        return False
    norm = float(np.linalg.norm(gradient))
    descent = -gradient
    return bool(
        norm > NONZERO_TOLERANCE and descent[0] > 0.0 and descent[1] < 0.0
    )


def fixed_probe_candidates(center_q, new_total_gradient):
    """Construct the three prescribed q-space candidates along -g_new."""
    center = np.asarray(center_q, dtype=np.float64)
    gradient = np.asarray(new_total_gradient, dtype=np.float64)
    if center.shape != (2,) or not np.all(np.isfinite(center)):
        raise ValueError("center_q must be one finite q vector")
    if not should_run_probes(gradient):
        raise ValueError("new total gradient is not a finite southeast descent")
    direction = -gradient / np.linalg.norm(gradient)
    return [
        {
            "radius": radius,
            "direction": direction.copy(),
            "q": np.asarray(center + radius * direction, dtype=np.float32),
        }
        for radius in PROBE_RADII
    ]


def steering_is_promising(u79_row, directions, probe_rows):
    """Apply the frozen Stage V2-4R scientific verdict."""
    mask_dominates = float(u79_row["weighted_mask_norm"]) >= float(
        u79_row["image_q_norm"]
    )
    hard_improves = any(
        bool(row["software_valid"])
        and abs(float(row["guard"])) <= MELT_GUARD_TOLERANCE
        and bool(row["improves_L_image"])
        for row in probe_rows
    )
    return bool(
        mask_dominates
        and directions["mask_descent_is_SE"]
        and directions["new_descent_is_SE"]
        and hard_improves
    )


def _prepare_output(output_dir):
    output = Path(output_dir).resolve()
    reports = output / "reports"
    figures = output / "figures"
    logs = output / "logs"
    for directory in (reports, figures):
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"output directory is not empty: {directory}")
    reports.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    return reports, figures


def _write_csv(path, fields, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _mask_crop(maximum_temperature_xz, bounding_box):
    z0, z1, x0, x1 = (int(value) for value in bounding_box)
    return melt_soft_mask(maximum_temperature_xz)[z0:z1, x0:x1]


def _mask_hat_host(maximum_temperature_xz, target_mask, mask_scale, bounding_box):
    current = _mask_crop(jnp.asarray(maximum_temperature_xz), bounding_box)
    return float(normalized_mask_loss(current, target_mask, mask_scale))


def _finite_cosine(value):
    return "" if value is None else float(value)


def _gradient_fields(name, gradient):
    values = np.asarray(gradient, dtype=np.float64)
    return {
        f"{name}_qP": float(values[0]),
        f"{name}_qv": float(values[1]),
        f"{name}_q_norm": float(np.linalg.norm(values)),
    }


def _style_axis(axis):
    axis.grid(False)
    axis.tick_params(
        direction="in",
        width=0.88,
        length=3.0,
        top=False,
        right=False,
        colors="#202124",
    )
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("#202124")
        spine.set_linewidth(0.88)


def _unit(values):
    vector = np.asarray(values, dtype=np.float64)
    norm = np.linalg.norm(vector)
    if norm <= NONZERO_TOLERANCE:
        raise ValueError("cannot display a zero gradient direction")
    return vector / norm


def _save_figure(path, rows):
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Liberation Sans",
                "Arial",
                "Helvetica",
                "DejaVu Sans",
                "sans-serif",
            ],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Liberation Sans",
            "mathtext.it": "Liberation Sans:italic",
            "mathtext.bf": "Liberation Sans:bold",
            "font.size": 8.0,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.0,
            "axes.grid": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )
    by_update = {int(row["update"]): row for row in rows}
    u79 = by_update[79]
    origin = np.asarray((u79["qP"], u79["qv"]), dtype=np.float64)
    vectors = (
        (
            "Image",
            -np.asarray((u79["image_qP"], u79["image_qv"])),
            "#4D4D4D",
        ),
        (
            "Mask",
            -np.asarray((u79["mask_qP"], u79["mask_qv"])),
            "#0F4D92",
        ),
        (
            "Combined",
            -np.asarray((u79["new_total_qP"], u79["new_total_qv"])),
            "#B64342",
        ),
        ("SE", np.asarray((1.0, -1.0)), "#42949E"),
    )

    figure, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    display_length = 0.075
    for label, vector, color in vectors:
        direction = _unit(vector)
        axes[0].quiver(
            origin[0],
            origin[1],
            display_length * direction[0],
            display_length * direction[1],
            angles="xy",
            scale_units="xy",
            scale=1.0,
            width=0.012,
            headwidth=4.0,
            headlength=5.0,
            color=color,
            label=label,
        )
    axes[0].scatter(*origin, s=18.0, color="#202124", zorder=3)
    axes[0].set_xlim(origin[0] - 0.09, origin[0] + 0.09)
    axes[0].set_ylim(origin[1] - 0.09, origin[1] + 0.09)
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].set_xlabel(r"$q_P$")
    axes[0].set_ylabel(r"$q_v$")
    axes[0].legend(loc="upper left", frameon=False)

    updates = np.asarray(DIAGNOSTIC_UPDATES, dtype=np.int32)
    image = np.asarray([by_update[u]["L_image"] for u in updates])
    mask = np.asarray([by_update[u]["mask_hat"] for u in updates])
    axes[1].plot(
        updates,
        image,
        color="#202124",
        marker="o",
        linewidth=1.4,
        markersize=4.0,
        label=r"$L_{image}$",
    )
    axes[1].plot(
        updates,
        mask,
        color="#0F4D92",
        marker="s",
        linewidth=1.4,
        markersize=4.0,
        label=r"$\hat{L}_{mask}$",
    )
    axes[1].set_xticks(updates)
    axes[1].set_xlabel("Update")
    axes[1].set_ylabel("Normalized loss")
    axes[1].legend(loc="best", frameon=False)
    for axis in axes:
        _style_axis(axis)
    figure.subplots_adjust(left=0.10, right=0.98, bottom=0.20, top=0.96, wspace=0.34)
    figure.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def run(
    output_dir,
    tesr_path,
    segment_0000_0050,
    segment_0050_0100,
    n_steps=POC_N_STEPS,
):
    from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import build_poc_problem

    reports, figures = _prepare_output(output_dir)
    _, available_states = load_trajectory(
        segment_0000_0050, segment_0050_0100
    )
    by_update = {int(state["update"]): state for state in available_states}
    states = [by_update[update] for update in DIAGNOSTIC_UPDATES]

    problem = build_poc_problem(tesr_path)
    shape = tuple(int(value) for value in problem["shape_zyx"])
    spacing_um = tuple(1000.0 * float(value) for value in problem["config"].spacing)
    if spacing_um != (5.0, 5.0, 5.0):
        raise RuntimeError(f"fixed mask audit requires 5 um, got {spacing_um}")
    if problem["bank_sha256"] != EXPECTED_BANK_SHA256:
        raise RuntimeError("candidate bank changed")
    liquidus = float(problem["config"].nucleation.liquidus_temperature)
    if not np.isclose(liquidus, LIQUIDUS_TEMPERATURE_K):
        raise RuntimeError("melt-mask and hard-V2 liquidus temperatures differ")
    parameters = problem["parameters"]._replace(
        mean_undercooling_K=MEAN_UNDERCOOLING_K,
        std_undercooling_K=STD_UNDERCOOLING_K,
    )

    hard_forward = make_hard_v2_forward(
        problem, n_steps=n_steps, capacity=CAPACITY, q_occ_max=Q_OCC_MAX
    )
    hard_compiled = jax.jit(lambda process: hard_forward(process, parameters)).lower(
        jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)
    ).compile()
    initial_device, _ = _run_compiled(
        hard_compiled, jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)
    )
    target_device, _ = _run_compiled(
        hard_compiled, jnp.asarray(TARGET_PROCESS, dtype=jnp.float32)
    )
    initial, target = jax.device_get((initial_device, target_device))
    _validate_result(initial, hard=True)
    _validate_result(target, hard=True)
    hard_states = {}
    for state in states:
        result_device, _ = _run_compiled(
            hard_compiled, jnp.asarray(state["process"], dtype=jnp.float32)
        )
        result = jax.device_get(result_device)
        _validate_result(result, hard=True)
        hard_states[int(state["update"])] = result

    initial_melted, initial_solid = _track_xz(initial, shape, liquidus)
    target_melted, target_solid = _track_xz(target, shape, liquidus)
    fixed_roi = common_fixed_roi(
        initial_melted, initial_solid, target_melted, target_solid
    )
    bounding_box = roi_bounding_box(fixed_roi, padding=1)
    initial_boundary = _boundary_image(
        initial["eta"], shape, fixed_roi, bounding_box, boundary_beta=BOUNDARY_BETA
    )
    target_boundary = _boundary_image(
        target["eta"], shape, fixed_roi, bounding_box, boundary_beta=BOUNDARY_BETA
    )
    configure_vgg_target(target_boundary, device="cpu")
    initial_components = vgg_bridge.components_np(initial_boundary[None, ...])
    normalizers = normalizers_from_initial(
        initial_components, _boundary_mse(initial_boundary, target_boundary)
    )
    if not np.allclose(
        normalizers,
        np.asarray(EXPECTED_NORMALIZERS),
        rtol=1.0e-5,
        atol=1.0e-6,
    ):
        raise RuntimeError("beta10 normalizers changed")

    thermal_monitor = make_center_xz_thermal_monitor(problem, n_steps)
    thermal_compiled = jax.jit(thermal_monitor).lower(
        jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)
    ).compile()
    initial_thermal_device, _ = _run_compiled(
        thermal_compiled, jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)
    )
    target_thermal_device, _ = _run_compiled(
        thermal_compiled, jnp.asarray(TARGET_PROCESS, dtype=jnp.float32)
    )
    (initial_maximum, initial_guard), (target_maximum, target_guard) = jax.device_get(
        (initial_thermal_device, target_thermal_device)
    )
    if not np.allclose(
        initial_maximum,
        _hard_maximum_xz(initial, shape),
        rtol=1.0e-5,
        atol=1.0e-3,
    ) or not np.allclose(
        target_maximum,
        _hard_maximum_xz(target, shape),
        rtol=1.0e-5,
        atol=1.0e-3,
    ):
        raise RuntimeError("thermal monitor does not reproduce hard peak temperature")
    initial_mask = _mask_crop(jnp.asarray(initial_maximum), bounding_box)
    target_mask = _mask_crop(jnp.asarray(target_maximum), bounding_box)
    mask_scale = float(melt_mask_mse(initial_mask, target_mask))
    if not np.isfinite(mask_scale) or mask_scale <= 0.0:
        raise RuntimeError("Initial-to-Target mask MSE must be positive and finite")
    initial_mask_hat = float(normalized_mask_loss(initial_mask, target_mask, mask_scale))
    target_mask_hat = float(normalized_mask_loss(target_mask, target_mask, mask_scale))
    if not np.isclose(initial_mask_hat, 1.0, rtol=1.0e-6, atol=1.0e-7):
        raise RuntimeError("Initial mask normalization is not one")
    if not np.isclose(target_mask_hat, 0.0, rtol=0.0, atol=1.0e-8):
        raise RuntimeError("Target mask normalization is not zero")
    if abs(float(initial_guard)) > MELT_GUARD_TOLERANCE:
        raise RuntimeError("Initial guard is nonzero")
    print(
        json.dumps(
            {
                "event": "mask_endpoint_gate",
                "mask_M0": mask_scale,
                "initial_mask_hat": initial_mask_hat,
                "target_mask_hat": target_mask_hat,
                "initial_guard": float(initial_guard),
                "target_guard_diagnostic_only": float(target_guard),
                "bounding_box": bounding_box,
            }
        ),
        flush=True,
    )

    production_forward = make_hard_v2_backward_forward(
        problem,
        n_steps=n_steps,
        capacity=CAPACITY,
        backward_kind="time_only",
        q_occ_max=Q_OCC_MAX,
        remat_chunk_steps=REMAT_CHUNK_STEPS,
        remat_mode="two_level",
        pf_integrator="custom_vjp",
        fixed_pf_parameters=parameters,
    )
    fixed_roi_device = jax.lax.stop_gradient(
        jnp.asarray(fixed_roi, dtype=jnp.float32)
    )
    target_boundary_device = jax.lax.stop_gradient(
        jnp.asarray(target_boundary, dtype=jnp.float32)
    )
    target_mask_device = jax.lax.stop_gradient(
        jnp.asarray(target_mask, dtype=jnp.float32)
    )
    mask_scale_device = jax.lax.stop_gradient(
        jnp.asarray(mask_scale, dtype=jnp.float32)
    )
    style_weights = jnp.asarray((1.0 / normalizers[0], 0.0), dtype=jnp.float32)
    content_weights = jnp.asarray((0.0, 1.0 / normalizers[1]), dtype=jnp.float32)
    total_weights = jnp.asarray(
        (0.5 / normalizers[0], 0.5 / normalizers[1]), dtype=jnp.float32
    )
    zero_weights = jnp.zeros((2,), dtype=jnp.float32)
    boundary_scale = jnp.asarray(normalizers[2], dtype=jnp.float32)

    def render(eta):
        return roi_soft_boundary(
            _eta_xz(eta, shape),
            fixed_roi_device,
            bounding_box,
            beta=BOUNDARY_BETA,
        )

    def vgg_component(eta, weights):
        value, _ = vgg_bridge.weighted_vgg_loss_with_aux(
            render(eta)[None, ...], weights
        )
        return value

    def boundary_component(eta):
        boundary = render(eta)
        return jnp.mean((boundary - target_boundary_device) ** 2) / boundary_scale

    def image_objective(q, weights, boundary_weight):
        result = production_forward(process_from_q(q), parameters)
        value = vgg_component(result["eta"], weights)
        value += boundary_weight * boundary_component(result["eta"])
        return value, _auxiliary(result, value)

    def mask_objective(q):
        maximum, guard = thermal_monitor(process_from_q(q))
        current = _mask_crop(maximum, bounding_box)
        value = normalized_mask_loss(current, target_mask_device, mask_scale_device)
        return value, {"guard": guard, "mask_raw": melt_mask_mse(current, target_mask_device)}

    q0 = jnp.zeros((2,), dtype=jnp.float32)
    image_compiled = jax.jit(
        jax.value_and_grad(image_objective, has_aux=True)
    ).lower(q0, style_weights, jnp.asarray(0.0, dtype=jnp.float32)).compile()
    mask_compiled = jax.jit(
        jax.value_and_grad(mask_objective, has_aux=True)
    ).lower(q0).compile()
    component_arguments = {
        "style": (style_weights, jnp.asarray(0.0, dtype=jnp.float32)),
        "content": (content_weights, jnp.asarray(0.0, dtype=jnp.float32)),
        "boundary": (zero_weights, jnp.asarray(1.0, dtype=jnp.float32)),
        "image": (total_weights, jnp.asarray(1.0, dtype=jnp.float32)),
    }

    boundary_mask = center_xz_artificial_boundary_mask(shape)
    rows = []
    direction_by_update = {}
    gradients_by_update = {}
    for state in states:
        update = int(state["update"])
        q = jnp.asarray(state["q"], dtype=jnp.float32)
        image_values = {}
        image_gradients = {}
        for name, (weights, boundary_weight) in component_arguments.items():
            result, _ = _run_compiled(
                image_compiled, q, weights, boundary_weight
            )
            (value, gradient_device) = result
            loss_device, auxiliary_device = value
            loss, auxiliary, gradient = jax.device_get(
                (loss_device, auxiliary_device, gradient_device)
            )
            _validate_result(auxiliary, hard=False)
            _same_primal(hard_states[update], ((name, auxiliary),))
            image_values[name] = float(loss)
            image_gradients[name] = np.asarray(gradient, dtype=np.float64)
        closure = component_closure(
            image_gradients["style"],
            image_gradients["content"],
            image_gradients["boundary"],
            image_gradients["image"],
        )
        if not closure["passed"]:
            raise RuntimeError(f"update {update} image gradient closure failed")
        expected_image_value = (
            0.5 * image_values["style"]
            + 0.5 * image_values["content"]
            + image_values["boundary"]
        )
        if not np.isclose(
            image_values["image"],
            expected_image_value,
            rtol=IMAGE_REPRODUCTION_RTOL,
            atol=IMAGE_REPRODUCTION_ATOL,
        ):
            raise RuntimeError(f"update {update} image primal closure failed")
        if not np.isclose(
            image_values["image"],
            state["image_loss"],
            rtol=IMAGE_REPRODUCTION_RTOL,
            atol=IMAGE_REPRODUCTION_ATOL,
        ):
            raise RuntimeError(f"update {update} image loss changed")
        if not np.allclose(
            image_gradients["image"],
            state["gradient"],
            rtol=GRADIENT_REPRODUCTION_RTOL,
            atol=GRADIENT_REPRODUCTION_ATOL,
        ):
            raise RuntimeError(f"update {update} image gradient changed")

        mask_result, _ = _run_compiled(mask_compiled, q)
        (mask_value, mask_gradient_device) = mask_result
        (mask_hat_device, mask_aux_device) = mask_value
        mask_hat, mask_aux, mask_gradient = jax.device_get(
            (mask_hat_device, mask_aux_device, mask_gradient_device)
        )
        if abs(float(mask_aux["guard"])) > MELT_GUARD_TOLERANCE:
            raise RuntimeError(f"update {update} thermal guard is nonzero")

        gradients = compose_gradients(
            image_gradients["style"],
            image_gradients["content"],
            image_gradients["boundary"],
            mask_gradient,
        )
        if np.linalg.norm(
            gradients["image"] - image_gradients["image"]
        ) > float(closure["limit"]):
            raise RuntimeError(f"update {update} composed image gradient changed")
        directions = direction_diagnostics(gradients)
        hard_record = _hard_record(
            state["q"],
            hard_states[update],
            fixed_roi=fixed_roi,
            bounding_box=bounding_box,
            target_boundary=target_boundary,
            normalizers=normalizers,
            shape=shape,
            spacing_um=spacing_um,
            boundary_mask=boundary_mask,
            boundary_beta=BOUNDARY_BETA,
        )
        if not hard_record["software_valid"]:
            raise RuntimeError(f"update {update} hard result is invalid")
        hard_mask_hat = _mask_hat_host(
            _hard_maximum_xz(hard_states[update], shape),
            target_mask,
            mask_scale,
            bounding_box,
        )
        if not np.isclose(
            hard_mask_hat,
            float(mask_hat),
            rtol=1.0e-5,
            atol=1.0e-6,
        ):
            raise RuntimeError(f"update {update} hard/thermal mask loss differs")
        row = {
            "update": update,
            "qP": float(state["q"][0]),
            "qv": float(state["q"][1]),
            "P": float(state["process"][0]),
            "v": float(state["process"][1]),
            "style_hat": image_values["style"],
            "content_hat": image_values["content"],
            "boundary_hat": image_values["boundary"],
            "L_image": image_values["image"],
            "mask_hat": float(mask_hat),
            "L_total": float(
                image_values["image"]
                + LAMBDA_MASK * float(mask_hat)
                + float(mask_aux["guard"])
            ),
            "guard": float(mask_aux["guard"]),
            **_gradient_fields("style", gradients["style"]),
            **_gradient_fields("content", gradients["content"]),
            **_gradient_fields("boundary", gradients["boundary"]),
            **_gradient_fields("image", gradients["image"]),
            **_gradient_fields("mask", gradients["mask"]),
            "weighted_mask_norm": float(
                LAMBDA_MASK * np.linalg.norm(gradients["mask"])
            ),
            **_gradient_fields("new_total", gradients["new_total"]),
            "cos_mask_image": _finite_cosine(directions["cos_mask_image"]),
            "cos_mask_style": _finite_cosine(directions["cos_mask_style"]),
            "cos_mask_content": _finite_cosine(directions["cos_mask_content"]),
            "cos_mask_boundary": _finite_cosine(directions["cos_mask_boundary"]),
            "cos_mask_descent_SE": _finite_cosine(
                directions["cos_mask_descent_SE"]
            ),
            "cos_new_descent_SE": _finite_cosine(
                directions["cos_new_descent_SE"]
            ),
        }
        rows.append(row)
        gradients_by_update[update] = gradients
        direction_by_update[update] = directions
        print(json.dumps({"event": "gradient_state", **row}), flush=True)

    u79_row = next(row for row in rows if int(row["update"]) == 79)
    u79_state = next(state for state in states if int(state["update"]) == 79)
    probe_rows = []
    if should_run_probes(gradients_by_update[79]["new_total"]):
        for candidate in fixed_probe_candidates(
            u79_state["q"], gradients_by_update[79]["new_total"]
        ):
            q = candidate["q"]
            result_device, _ = _run_compiled(
                hard_compiled, jnp.asarray(process_from_q(q), dtype=jnp.float32)
            )
            hard_result = jax.device_get(result_device)
            valid = bool(_hard_result_valid(hard_result))
            if not valid:
                raise RuntimeError(f"r={candidate['radius']} hard probe is invalid")
            record = _hard_record(
                q,
                hard_result,
                fixed_roi=fixed_roi,
                bounding_box=bounding_box,
                target_boundary=target_boundary,
                normalizers=normalizers,
                shape=shape,
                spacing_um=spacing_um,
                boundary_mask=boundary_mask,
                boundary_beta=BOUNDARY_BETA,
            )
            mask_hat = _mask_hat_host(
                _hard_maximum_xz(hard_result, shape),
                target_mask,
                mask_scale,
                bounding_box,
            )
            guard = float(record["melt_guard"])
            row = {
                "radius": float(candidate["radius"]),
                "qP": float(q[0]),
                "qv": float(q[1]),
                "P": float(record["process"][0]),
                "v": float(record["process"][1]),
                "style_hat": float(record["normalized_style"]),
                "content_hat": float(record["normalized_content"]),
                "boundary_hat": float(record["normalized_boundary"]),
                "L_image": float(record["image_loss"]),
                "mask_hat": mask_hat,
                "L_total": float(record["image_loss"] + LAMBDA_MASK * mask_hat + guard),
                "guard": guard,
                "software_valid": bool(record["software_valid"]),
                "improves_L_image": bool(
                    record["software_valid"]
                    and abs(guard) <= MELT_GUARD_TOLERANCE
                    and float(record["image_loss"]) < float(u79_row["L_image"])
                ),
            }
            probe_rows.append(row)
            print(json.dumps({"event": "hard_probe", **row}), flush=True)

    main_csv = reports / CSV_NAME
    _write_csv(main_csv, CSV_FIELDS, rows)
    probe_csv = None
    if probe_rows:
        probe_csv = reports / PROBE_CSV_NAME
        _write_csv(probe_csv, PROBE_FIELDS, probe_rows)
    figure_path = figures / FIGURE_NAME
    _save_figure(figure_path, rows)
    verdict = (
        "PROMISING"
        if steering_is_promising(
            u79_row, direction_by_update[79], probe_rows
        )
        else "NOT PROMISING"
    )
    print(
        json.dumps(
            {
                "event": "complete",
                "verdict": verdict,
                "u79_mask_hat": u79_row["mask_hat"],
                "u79_image_gradient_norm": u79_row["image_q_norm"],
                "u79_weighted_mask_gradient_norm": u79_row["weighted_mask_norm"],
                "u79_new_gradient_norm": u79_row["new_total_q_norm"],
                "u79_mask_descent_is_SE": direction_by_update[79][
                    "mask_descent_is_SE"
                ],
                "u79_new_descent_is_SE": direction_by_update[79][
                    "new_descent_is_SE"
                ],
                "hard_probe_improved": any(
                    bool(row["improves_L_image"]) for row in probe_rows
                ),
                "csv": str(main_csv),
                "probe_csv": "" if probe_csv is None else str(probe_csv),
                "figure": str(figure_path),
            }
        ),
        flush=True,
    )
    return {"rows": rows, "probe_rows": probe_rows, "verdict": verdict}


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tesr-path", required=True)
    parser.add_argument("--segment-0000-0050", required=True)
    parser.add_argument("--segment-0050-0100", required=True)
    parser.add_argument("--n-steps", type=int, default=POC_N_STEPS)
    return parser.parse_args()


def main():
    args = _parse_args()
    run(
        args.output_dir,
        args.tesr_path,
        args.segment_0000_0050,
        args.segment_0050_0100,
        n_steps=args.n_steps,
    )


if __name__ == "__main__":
    main()
