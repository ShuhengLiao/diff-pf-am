"""Audit 5 um morphology terminal gradients across four boundary betas.

Figure contract:
- Figure A is the image-plate evidence that softening preserves grain structure.
- Figure B is the quantitative evidence that terminal sensitivity is restored.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from src.pf.gaussian_nucleation.hard_v2.backward_solver import (
    make_hard_v2_backward_forward,
)
from src.pf.gaussian_nucleation.hard_v2.solver import make_hard_v2_forward
from src.pf.ss316l_design.roi_vgg_design import (
    configure_vgg_target,
    roi_bounding_box,
    roi_soft_boundary,
)
from src.pf.tasks.stochastic_gradient.audit_hard_v2_zero_gradient_layers_5um import (
    DIAGNOSTIC_UPDATES,
    NONZERO_TOLERANCE,
    _load_states,
    _run_compiled,
    _same_primal,
    _validate_result,
    _vector_statistics,
)
from src.pf.tasks.stochastic_gradient.hard_v2_real_target_vgg_induction_long import (
    _track_xz,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_backward_comparison_5um import (
    MEAN_UNDERCOOLING_K,
    POC_N_STEPS,
    Q_OCC_MAX,
    STD_UNDERCOOLING_K,
    _eta_xz,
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
    _boundary_mse,
    process_from_q,
)
from src.pf.vgg_design import vgg_bridge


BETAS = (100.0, 50.0, 25.0, 10.0)
Q_GRADIENT_UPDATES = frozenset((0, 2, 20, 53))
CSV_NAME = "morphology_terminal_gradient_beta_audit_5um.csv"
SOFT_BOUNDARY_FIGURE = "beta_soft_boundary_comparison.png"
TERMINAL_GRADIENT_FIGURE = "beta_terminal_gradient_comparison.png"
TARGET_LOSS_TOLERANCE = 1.0e-6
INITIAL_LOSS_RTOL = 1.0e-5
COMPONENT_RTOL = 1.0e-5
COMPONENT_ATOL = 1.0e-6
BASELINE_GRADIENT = np.asarray(
    (-12.973691940307617, 41.81319046020508), dtype=np.float64
)
BASELINE_ETA_NORMS = {
    0: 0.9435519313873868,
    1: 3.8371743428493965e-14,
    2: 9.18800355175438e-39,
}

CSV_FIELDS = (
    "beta",
    "update",
    "qP",
    "qv",
    "P",
    "v",
    "S0",
    "C0",
    "B0",
    "initial_L_image",
    "target_L_image",
    "style_hat",
    "content_hat",
    "boundary_hat",
    "L_image",
    "style_eta_grad_norm",
    "style_eta_grad_max",
    "content_eta_grad_norm",
    "content_eta_grad_max",
    "boundary_eta_grad_norm",
    "boundary_eta_grad_max",
    "total_eta_grad_norm",
    "total_eta_grad_max",
    "component_closure_residual_norm",
    "component_closure_passed",
    "q_gradient_computed",
    "gradient_qP",
    "gradient_qv",
    "gradient_q_norm",
    "numeric_beta_candidate",
)


def normalizers_from_initial(initial_components, boundary0):
    values = np.asarray(
        (
            initial_components["style"],
            initial_components["content"],
            boundary0,
        ),
        dtype=np.float64,
    )
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise RuntimeError("beta-specific morphology normalizers are invalid")
    return values


def component_gradient_closure(style, content, boundary, total):
    reconstructed = (
        0.5 * np.asarray(style, dtype=np.float64)
        + 0.5 * np.asarray(content, dtype=np.float64)
        + np.asarray(boundary, dtype=np.float64)
    )
    observed = np.asarray(total, dtype=np.float64)
    residual = reconstructed - observed
    return {
        "residual_norm": float(np.linalg.norm(residual.reshape(-1))),
        "passed": bool(
            np.allclose(
                reconstructed,
                observed,
                rtol=COMPONENT_RTOL,
                atol=COMPONENT_ATOL,
            )
        ),
    }


def beta_numeric_candidate(rows, beta):
    selected = {
        int(row["update"]): row
        for row in rows
        if float(row["beta"]) == float(beta)
    }
    if set(selected) != set(DIAGNOSTIC_UPDATES):
        return False
    reference = selected[0]
    initial_loss = float(reference["initial_L_image"])
    target_loss = float(reference["target_L_image"])
    if not (
        target_loss <= TARGET_LOSS_TOLERANCE
        and np.isclose(
            initial_loss, 2.0, rtol=INITIAL_LOSS_RTOL, atol=TARGET_LOSS_TOLERANCE
        )
        and target_loss < float(selected[20]["L_image"]) < initial_loss
        and target_loss < float(selected[53]["L_image"]) < initial_loss
        and float(selected[53]["L_image"]) <= 0.9 * initial_loss
    ):
        return False
    for update in (2, 20, 53):
        row = selected[update]
        if not (
            bool(row["q_gradient_computed"])
            and float(row["total_eta_grad_norm"]) > NONZERO_TOLERANCE
            and float(row["gradient_q_norm"]) > NONZERO_TOLERANCE
        ):
            return False
    return True


def largest_numeric_beta(rows):
    for beta in (50.0, 25.0, 10.0):
        if beta_numeric_candidate(rows, beta):
            return beta
    return None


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


def _write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _plot_style():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.fallback": "stix",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7.0,
            "axes.labelsize": 7.5,
            "axes.titlesize": 7.5,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.5,
            "axes.grid": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _apply_relative_frames(figure, axes):
    figure.canvas.draw()
    for axis in np.asarray(axes, dtype=object).reshape(-1):
        bounds = axis.get_window_extent().transformed(
            figure.dpi_scale_trans.inverted()
        )
        width = max(0.6, 0.011 * min(bounds.width, bounds.height) * 72.0)
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_color("#222222")
            spine.set_linewidth(width)
        axis.tick_params(
            axis="both",
            which="major",
            direction="in",
            top=False,
            right=False,
            width=width,
            length=max(2.4, 3.2 * width),
            color="#222222",
        )


def _save_boundary_figure(path, boundaries, extent):
    _plot_style()
    columns = (
        ("initial", "Initial"),
        ("update_2", "Update 2"),
        ("update_20", "Update 20"),
        ("update_53", "Update 53"),
        ("target", "Target"),
    )
    figure, axes = plt.subplots(
        len(BETAS),
        len(columns),
        figsize=(7.204724, 4.724409),
        sharex=True,
        sharey=True,
        constrained_layout=False,
    )
    for row_index, beta in enumerate(BETAS):
        for column_index, (key, label) in enumerate(columns):
            axis = axes[row_index, column_index]
            axis.imshow(
                boundaries[beta][key],
                origin="lower",
                cmap="gray_r",
                vmin=0.0,
                vmax=1.0,
                interpolation="nearest",
                extent=extent,
                aspect="equal",
            )
            if row_index == 0:
                axis.set_title(label, pad=3.0)
            if column_index == 0:
                axis.set_ylabel(rf"$\beta={beta:g}$", labelpad=12.0)
            if row_index != len(BETAS) - 1:
                axis.tick_params(labelbottom=False)
            if column_index != 0:
                axis.tick_params(labelleft=False)
    figure.supxlabel(r"$x$ ($\mu$m)", y=0.025)
    figure.supylabel(r"$z$ ($\mu$m)", x=0.015)
    figure.subplots_adjust(
        left=0.095,
        right=0.995,
        bottom=0.12,
        top=0.94,
        wspace=0.05,
        hspace=0.08,
    )
    _apply_relative_frames(figure, axes)
    figure.savefig(path, dpi=400)
    plt.close(figure)


def _save_terminal_gradient_figure(path, rows):
    _plot_style()
    colors = {
        100.0: "#303030",
        50.0: "#355C8A",
        25.0: "#2A8C82",
        10.0: "#C06C3B",
    }
    markers = {100.0: "o", 50.0: "s", 25.0: "^", 10.0: "D"}
    positions = np.arange(len(DIAGNOSTIC_UPDATES), dtype=np.float64)
    floor = float(np.nextafter(np.float32(0.0), np.float32(1.0)))
    figure, axis = plt.subplots(figsize=(4.330709, 3.149606))
    for beta in BETAS:
        by_update = {
            int(row["update"]): row
            for row in rows
            if float(row["beta"]) == beta
        }
        values = np.asarray(
            [float(by_update[update]["total_eta_grad_norm"]) for update in DIAGNOSTIC_UPDATES],
            dtype=np.float64,
        )
        axis.plot(
            positions,
            np.maximum(values, floor),
            color=colors[beta],
            marker=markers[beta],
            markersize=4.0,
            linewidth=1.35,
            label=rf"$\beta={beta:g}$",
        )
    axis.set_yscale("log")
    axis.set_xticks(positions, [str(value) for value in DIAGNOSTIC_UPDATES])
    axis.set_xlabel("Update")
    axis.set_ylabel(r"$\|\partial L_{\mathrm{image}}/\partial \eta\|_2$")
    axis.legend(loc="best", frameon=False, handlelength=2.0)
    axis.grid(False)
    figure.subplots_adjust(left=0.21, right=0.97, bottom=0.2, top=0.97)
    _apply_relative_frames(figure, (axis,))
    figure.savefig(path, dpi=400)
    plt.close(figure)


def _baseline_quantity_gate(observed, reference):
    left = float(observed)
    right = float(reference)
    if left <= 0.0 or right <= 0.0:
        return False
    return abs(np.log10(left) - np.log10(right)) <= 0.35


def run(output_dir, tesr_path, trajectory, n_steps=POC_N_STEPS):
    from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import build_poc_problem

    reports, figures = _prepare_output(output_dir)
    states = _load_states(trajectory)
    problem = build_poc_problem(tesr_path)
    shape = tuple(int(value) for value in problem["shape_zyx"])
    spacing_um = tuple(1000.0 * float(value) for value in problem["config"].spacing)
    if spacing_um != (5.0, 5.0, 5.0):
        raise RuntimeError(f"beta audit requires 5 um, got {spacing_um}")
    if problem["bank_sha256"] != EXPECTED_BANK_SHA256:
        raise RuntimeError("candidate bank changed")
    parameters = problem["parameters"]._replace(
        mean_undercooling_K=MEAN_UNDERCOOLING_K,
        std_undercooling_K=STD_UNDERCOOLING_K,
    )
    hard_forward = make_hard_v2_forward(
        problem, n_steps=n_steps, capacity=CAPACITY, q_occ_max=Q_OCC_MAX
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
    _same_primal(initial, (("update 0", hard_states[0]),))

    liquidus = float(problem["config"].nucleation.liquidus_temperature)
    initial_melted, initial_solid = _track_xz(initial, shape, liquidus)
    target_melted, target_solid = _track_xz(target, shape, liquidus)
    fixed_roi = common_fixed_roi(
        initial_melted, initial_solid, target_melted, target_solid
    )
    bounding_box = roi_bounding_box(fixed_roi, padding=1)
    fixed_roi_device = jax.lax.stop_gradient(
        jnp.asarray(fixed_roi, dtype=jnp.float32)
    )

    def render(eta, beta):
        return roi_soft_boundary(
            _eta_xz(eta, shape),
            fixed_roi_device,
            bounding_box,
            beta=beta,
        )

    def vgg_component(eta, beta, weights):
        value, _ = vgg_bridge.weighted_vgg_loss_with_aux(
            render(eta, beta)[None, ...], weights
        )
        return value

    def boundary_component(eta, beta, target_boundary, boundary_scale):
        boundary = render(eta, beta)
        return jnp.mean((boundary - target_boundary) ** 2) / boundary_scale

    def total_image_loss(eta, beta, weights, target_boundary, boundary_scale):
        weighted_vgg = vgg_component(eta, beta, weights)
        return weighted_vgg + boundary_component(
            eta, beta, target_boundary, boundary_scale
        )

    def q_objective(q, beta, weights, target_boundary, boundary_scale):
        result = production_forward(process_from_q(q), parameters)
        image_loss = total_image_loss(
            result["eta"], beta, weights, target_boundary, boundary_scale
        )
        auxiliary = {
            "eta": result["eta"],
            "state": result["state"],
            "blocked": result["blocked"],
            "exact_opportunity_count": result["exact_opportunity_count"],
            "guard_only_opportunity_count": result["guard_only_opportunity_count"],
            "overflow_count": result["overflow_count"],
            "invalid_time_count": result["invalid_time_count"],
            "ordering_error_count": result["ordering_error_count"],
            "maximum_opportunities": result["maximum_opportunities"],
            "finite": result["finite"],
            "image_loss": image_loss,
        }
        return image_loss, auxiliary

    initial_eta = np.asarray(initial["eta"], dtype=np.float32)
    target_eta = np.asarray(target["eta"], dtype=np.float32)
    beta100_target = np.asarray(
        render(jnp.asarray(target_eta), jnp.asarray(100.0, dtype=jnp.float32)),
        dtype=np.float32,
    )
    beta100_initial = np.asarray(
        render(jnp.asarray(initial_eta), jnp.asarray(100.0, dtype=jnp.float32)),
        dtype=np.float32,
    )
    configure_vgg_target(beta100_target, device="cpu")
    beta100_initial_components = vgg_bridge.components_np(
        beta100_initial[None, ...]
    )
    beta100_normalizers = normalizers_from_initial(
        beta100_initial_components,
        _boundary_mse(beta100_initial, beta100_target),
    )
    eta_template = jnp.asarray(initial_eta)
    beta_template = jnp.asarray(100.0, dtype=jnp.float32)
    target_template = jnp.asarray(beta100_target)
    style_template = jnp.asarray(
        (1.0 / beta100_normalizers[0], 0.0), dtype=jnp.float32
    )
    total_template = jnp.asarray(
        (
            0.5 / beta100_normalizers[0],
            0.5 / beta100_normalizers[1],
        ),
        dtype=jnp.float32,
    )
    boundary_template = jnp.asarray(beta100_normalizers[2], dtype=jnp.float32)
    vgg_compiled = jax.jit(jax.value_and_grad(vgg_component)).lower(
        eta_template, beta_template, style_template
    ).compile()
    boundary_compiled = jax.jit(jax.value_and_grad(boundary_component)).lower(
        eta_template, beta_template, target_template, boundary_template
    ).compile()
    total_compiled = jax.jit(jax.value_and_grad(total_image_loss)).lower(
        eta_template,
        beta_template,
        total_template,
        target_template,
        boundary_template,
    ).compile()
    q0 = jnp.zeros((2,), dtype=jnp.float32)
    q_compiled = jax.jit(
        jax.value_and_grad(q_objective, has_aux=True)
    ).lower(
        q0,
        beta_template,
        total_template,
        target_template,
        boundary_template,
    ).compile()

    rows = []
    boundary_images = {}
    for beta in BETAS:
        beta_device = jnp.asarray(beta, dtype=jnp.float32)
        target_boundary = np.asarray(
            render(jnp.asarray(target_eta), beta_device), dtype=np.float32
        )
        initial_boundary = np.asarray(
            render(jnp.asarray(initial_eta), beta_device), dtype=np.float32
        )
        configure_vgg_target(target_boundary, device="cpu")
        initial_components = vgg_bridge.components_np(initial_boundary[None, ...])
        target_components = vgg_bridge.components_np(target_boundary[None, ...])
        normalizers = normalizers_from_initial(
            initial_components, _boundary_mse(initial_boundary, target_boundary)
        )
        initial_loss = 2.0
        target_loss = float(
            0.5 * float(target_components["style"]) / normalizers[0]
            + 0.5 * float(target_components["content"]) / normalizers[1]
        )
        if target_loss > TARGET_LOSS_TOLERANCE:
            raise RuntimeError(f"beta={beta:g} target self-loss changed")

        style_weights = jnp.asarray(
            (1.0 / normalizers[0], 0.0), dtype=jnp.float32
        )
        content_weights = jnp.asarray(
            (0.0, 1.0 / normalizers[1]), dtype=jnp.float32
        )
        total_weights = jnp.asarray(
            (0.5 / normalizers[0], 0.5 / normalizers[1]), dtype=jnp.float32
        )
        target_boundary_device = jnp.asarray(target_boundary, dtype=jnp.float32)
        boundary_scale = jnp.asarray(normalizers[2], dtype=jnp.float32)
        boundary_images[beta] = {
            "initial": initial_boundary,
            "update_2": np.asarray(
                render(jnp.asarray(hard_states[2]["eta"]), beta_device),
                dtype=np.float32,
            ),
            "update_20": np.asarray(
                render(jnp.asarray(hard_states[20]["eta"]), beta_device),
                dtype=np.float32,
            ),
            "update_53": np.asarray(
                render(jnp.asarray(hard_states[53]["eta"]), beta_device),
                dtype=np.float32,
            ),
            "target": target_boundary,
        }

        beta_rows = []
        for state in states:
            update = int(state["update"])
            eta_device = jnp.asarray(hard_states[update]["eta"], dtype=jnp.float32)
            style_result, _ = _run_compiled(
                vgg_compiled, eta_device, beta_device, style_weights
            )
            content_result, _ = _run_compiled(
                vgg_compiled, eta_device, beta_device, content_weights
            )
            boundary_result, _ = _run_compiled(
                boundary_compiled,
                eta_device,
                beta_device,
                target_boundary_device,
                boundary_scale,
            )
            total_result, _ = _run_compiled(
                total_compiled,
                eta_device,
                beta_device,
                total_weights,
                target_boundary_device,
                boundary_scale,
            )
            style_value, style_gradient = jax.device_get(style_result)
            content_value, content_gradient = jax.device_get(content_result)
            boundary_value, boundary_gradient = jax.device_get(boundary_result)
            total_value, total_gradient = jax.device_get(total_result)
            for name, values in (
                ("style", style_gradient),
                ("content", content_gradient),
                ("boundary", boundary_gradient),
                ("total", total_gradient),
            ):
                if not np.all(np.isfinite(np.asarray(values))):
                    raise FloatingPointError(
                        f"beta={beta:g} update={update} {name} gradient is non-finite"
                    )
            expected_total = (
                0.5 * float(style_value)
                + 0.5 * float(content_value)
                + float(boundary_value)
            )
            if not np.isclose(
                float(total_value), expected_total, rtol=COMPONENT_RTOL, atol=COMPONENT_ATOL
            ):
                raise RuntimeError(
                    f"beta={beta:g} update={update} component primal closure failed"
                )
            closure = component_gradient_closure(
                style_gradient, content_gradient, boundary_gradient, total_gradient
            )
            if not closure["passed"]:
                raise RuntimeError(
                    f"beta={beta:g} update={update} component gradient closure failed"
                )
            style_stats = _vector_statistics(style_gradient)
            content_stats = _vector_statistics(content_gradient)
            boundary_stats = _vector_statistics(boundary_gradient)
            total_stats = _vector_statistics(total_gradient)

            q_computed = update in Q_GRADIENT_UPDATES
            gradient = None
            if q_computed:
                q_result, _ = _run_compiled(
                    q_compiled,
                    jnp.asarray(state["q"], dtype=jnp.float32),
                    beta_device,
                    total_weights,
                    target_boundary_device,
                    boundary_scale,
                )
                (q_value, q_gradient_device) = q_result
                q_loss_device, q_aux_device = q_value
                q_loss, q_aux, gradient = jax.device_get(
                    (q_loss_device, q_aux_device, q_gradient_device)
                )
                _validate_result(q_aux, hard=False)
                _same_primal(
                    hard_states[update],
                    ((f"beta={beta:g} production", q_aux),),
                )
                if not np.isclose(
                    float(q_loss),
                    float(total_value),
                    rtol=COMPONENT_RTOL,
                    atol=COMPONENT_ATOL,
                ):
                    raise RuntimeError(
                        f"beta={beta:g} update={update} q primal differs"
                    )
                gradient = np.asarray(gradient, dtype=np.float64)
                if not np.all(np.isfinite(gradient)):
                    raise FloatingPointError(
                        f"beta={beta:g} update={update} q gradient is non-finite"
                    )

            row = {
                "beta": beta,
                "update": update,
                "qP": float(state["q"][0]),
                "qv": float(state["q"][1]),
                "P": float(state["process"][0]),
                "v": float(state["process"][1]),
                "S0": float(normalizers[0]),
                "C0": float(normalizers[1]),
                "B0": float(normalizers[2]),
                "initial_L_image": initial_loss,
                "target_L_image": target_loss,
                "style_hat": float(style_value),
                "content_hat": float(content_value),
                "boundary_hat": float(boundary_value),
                "L_image": float(total_value),
                "style_eta_grad_norm": style_stats["norm"],
                "style_eta_grad_max": style_stats["max"],
                "content_eta_grad_norm": content_stats["norm"],
                "content_eta_grad_max": content_stats["max"],
                "boundary_eta_grad_norm": boundary_stats["norm"],
                "boundary_eta_grad_max": boundary_stats["max"],
                "total_eta_grad_norm": total_stats["norm"],
                "total_eta_grad_max": total_stats["max"],
                "component_closure_residual_norm": closure["residual_norm"],
                "component_closure_passed": closure["passed"],
                "q_gradient_computed": q_computed,
                "gradient_qP": "" if gradient is None else float(gradient[0]),
                "gradient_qv": "" if gradient is None else float(gradient[1]),
                "gradient_q_norm": ""
                if gradient is None
                else float(np.linalg.norm(gradient)),
                "numeric_beta_candidate": False,
            }
            beta_rows.append(row)
            print(json.dumps({"event": "audit_state", **row}), flush=True)

        if beta == 100.0:
            by_update = {int(row["update"]): row for row in beta_rows}
            if not np.isclose(
                float(by_update[0]["total_eta_grad_norm"]),
                BASELINE_ETA_NORMS[0],
                rtol=1.0e-5,
                atol=1.0e-6,
            ):
                raise RuntimeError("beta100 update 0 terminal baseline changed")
            for update in (1, 2):
                if not _baseline_quantity_gate(
                    by_update[update]["total_eta_grad_norm"],
                    BASELINE_ETA_NORMS[update],
                ):
                    raise RuntimeError(
                        f"beta100 update {update} terminal baseline changed"
                    )
            gradient = np.asarray(
                (by_update[0]["gradient_qP"], by_update[0]["gradient_qv"]),
                dtype=np.float64,
            )
            if not np.allclose(
                gradient, BASELINE_GRADIENT, rtol=1.0e-5, atol=1.0e-6
            ):
                raise RuntimeError("beta100 update 0 q-gradient baseline changed")
            for state in states:
                row = by_update[int(state["update"])]
                if not np.isclose(
                    float(row["L_image"]),
                    float(state["image_loss"]),
                    rtol=1.0e-5,
                    atol=1.0e-6,
                ):
                    raise RuntimeError(
                        f"beta100 update {state['update']} image loss changed"
                    )
            print(json.dumps({"event": "beta100_gate", "passed": True}), flush=True)
        rows.extend(beta_rows)

    candidates = {
        beta: beta_numeric_candidate(rows, beta) for beta in BETAS
    }
    for row in rows:
        row["numeric_beta_candidate"] = candidates[float(row["beta"])]
    selected = largest_numeric_beta(rows)
    _write_csv(reports / CSV_NAME, rows)
    z0, z1, x0, x1 = bounding_box
    extent = (
        x0 * spacing_um[2],
        x1 * spacing_um[2],
        z0 * spacing_um[0],
        z1 * spacing_um[0],
    )
    _save_boundary_figure(
        figures / SOFT_BOUNDARY_FIGURE, boundary_images, extent
    )
    _save_terminal_gradient_figure(
        figures / TERMINAL_GRADIENT_FIGURE, rows
    )
    print(
        json.dumps(
            {
                "event": "complete",
                "row_count": len(rows),
                "numeric_candidates": candidates,
                "largest_numeric_beta": selected,
                "csv": str(reports / CSV_NAME),
                "figures": [
                    str(figures / SOFT_BOUNDARY_FIGURE),
                    str(figures / TERMINAL_GRADIENT_FIGURE),
                ],
            }
        ),
        flush=True,
    )
    return rows


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tesr", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-steps", type=int, default=POC_N_STEPS)
    return parser.parse_args()


def main():
    arguments = _parse_args()
    run(
        arguments.output_dir,
        arguments.tesr,
        arguments.trajectory,
        n_steps=arguments.n_steps,
    )


if __name__ == "__main__":
    main()
