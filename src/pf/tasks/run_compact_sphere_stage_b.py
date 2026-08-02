"""Select a resolved interface width and a surviving compact-sphere radius."""
import argparse
import csv
import json
from math import ceil, prod
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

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
from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    build_compact_sphere_stencil,
)
from src.pf.gaussian_nucleation.config import (
    GaussianMaterialConfig,
    GaussianModelConfig,
    GaussianNucleationConfig,
)


INTERFACE_WIDTHS_UM = (4.0, 6.0, 8.0)
RADII_UM = (5.0, 8.0, 10.0, 14.0, 18.0)
UNDERCOOLINGS_K = (4.0, 8.0, 12.0, 20.0)
SPACINGS_UM = (1.0, 2.0)
DT = 2e-7
N_STEPS = 2000


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _manual_bank(center, cells, orientation=1):
    return CompactSphereBank(
        site_linear_indices=jnp.asarray([center], dtype=jnp.int32),
        threshold_uniform=jnp.asarray([0.5]),
        orientations=jnp.asarray([orientation], dtype=jnp.int32),
        priority=jnp.asarray([0.0]),
        proposal_count=1,
        accepted_count=1,
        proposal_density_m3=0.0,
        reference_proposal_density_m3=0.0,
        effective_density_m3=0.0,
        minimum_center_spacing_um=0.0,
    )


def _make_case(spacing_um, radius_um, interface_width_um):
    half_width_um = radius_um + 0.5 * interface_width_um + 16.0
    count = int(2 * ceil(half_width_um / spacing_um) + 1)
    shape = (count, count, count)
    spacing_mm = spacing_um / 1000.0
    model = GaussianModelConfig(
        grid_shape=shape,
        spacing=(spacing_mm, spacing_mm, spacing_mm),
        dt=DT,
        num_orientations=2,
        material=GaussianMaterialConfig(melting_temperature=1533.0),
        nucleation=GaussianNucleationConfig(
            liquidus_temperature=1609.0,
            solidus_temperature=1533.0,
        ),
        anisotropy_epsilon=0.0,
    )
    sphere = CompactSphereConfig(
        radius_um=radius_um,
        interface_width_um=interface_width_um,
        ac_substeps=4,
        site_chunk_size=1,
    )
    center_coordinate = tuple(value // 2 for value in shape)
    center = int(np.ravel_multi_index(center_coordinate, shape))
    stencil = build_compact_sphere_stencil(
        model,
        _manual_bank(center, int(prod(shape))),
        sphere,
    )
    eta_liquid = jnp.zeros((int(prod(shape)), 2), dtype=jnp.float32)
    event_hard = jnp.asarray([True])
    event_soft = jnp.asarray([0.0], dtype=jnp.float32)
    initial_eta, _, diagnostic = apply_compact_spheres(
        eta_liquid, event_hard, event_soft, stencil, sphere
    )
    return model, sphere, center, initial_eta, diagnostic.event_weight


def _run_case(model, sphere, initial_eta, temperature_K, parameters):
    integrate = make_subcycled_ac_integrator(model, sphere)
    temperature = jnp.full(
        (initial_eta.shape[0],), temperature_K, dtype=initial_eta.dtype
    )

    @jax.jit
    def evolve(values):
        def step(_, carry):
            return integrate(
                carry, temperature, temperature, parameters
            )

        return jax.lax.fori_loop(0, N_STEPS, step, values)

    return evolve(initial_eta)


def _row(spacing_um, radius_um, width_um, undercooling_K):
    model, sphere, center, initial_eta, event_weight = _make_case(
        spacing_um, radius_um, width_um
    )
    m_g, kappa_g = compact_sphere_interface_parameters(width_um)
    parameters = CompactSphereParameters(
        m_g=m_g,
        kappa_g=kappa_g,
        kinetic_scale=1.0,
        anisotropy_epsilon=0.0,
    )
    final_eta = _run_case(
        model,
        sphere,
        initial_eta,
        1533.0 - undercooling_K,
        parameters,
    )
    initial_host, final_host, weight_host = jax.device_get(
        (initial_eta, final_eta, event_weight)
    )
    initial_q = np.sum(np.asarray(initial_host) ** 2, axis=1)
    final_q = np.sum(np.asarray(final_host) ** 2, axis=1)
    initial_visible = initial_q >= 0.5
    final_visible = final_q >= 0.5
    initial_volume = int(np.count_nonzero(initial_visible)) * spacing_um**3
    final_volume = int(np.count_nonzero(final_visible)) * spacing_um**3
    volume_ratio = final_volume / max(initial_volume, spacing_um**3)
    initial_mass = float(np.sum(np.asarray(initial_host)[:, 1] ** 2))
    final_mass = float(np.sum(np.asarray(final_host)[:, 1] ** 2))
    finite = bool(np.all(np.isfinite(final_host)))
    q_max = float(np.max(final_q))
    center_visible = bool(final_q[center] >= 0.5)
    survived = bool(
        finite
        and q_max <= 1.0 + 1e-5
        and center_visible
        and volume_ratio >= 0.5
        and final_mass >= initial_mass * (1.0 - 1e-5)
    )
    return {
        "spacing_um": spacing_um,
        "interface_width_um": width_um,
        "radius_um": radius_um,
        "undercooling_K": undercooling_K,
        "m_g": m_g,
        "kappa_g": kappa_g,
        "grid_cells": int(final_q.size),
        "initial_support_cell_count": int(
            np.count_nonzero(np.asarray(weight_host) > 0.0)
        ),
        "initial_visible_volume_um3": initial_volume,
        "final_visible_volume_um3": final_volume,
        "final_to_initial_volume_ratio": volume_ratio,
        "initial_new_orientation_mass": initial_mass,
        "final_new_orientation_mass": final_mass,
        "center_visible": center_visible,
        "q_max": q_max,
        "finite": finite,
        "survived": survived,
    }


def _select(rows):
    width_summaries = []
    for width in INTERFACE_WIDTHS_UM:
        classification_matches = True
        relative_differences = []
        for radius in RADII_UM:
            for undercooling in UNDERCOOLINGS_K:
                pair = [
                    row
                    for row in rows
                    if row["interface_width_um"] == width
                    and row["radius_um"] == radius
                    and row["undercooling_K"] == undercooling
                ]
                pair.sort(key=lambda row: row["spacing_um"])
                classification_matches &= (
                    pair[0]["survived"] == pair[1]["survived"]
                )
                denominator = max(
                    abs(pair[0]["final_to_initial_volume_ratio"]),
                    abs(pair[1]["final_to_initial_volume_ratio"]),
                    1e-12,
                )
                relative_differences.append(
                    abs(
                        pair[0]["final_to_initial_volume_ratio"]
                        - pair[1]["final_to_initial_volume_ratio"]
                    )
                    / denominator
                )
        median_difference = float(np.median(relative_differences))
        eligible = bool(classification_matches and median_difference <= 0.15)
        width_summaries.append(
            {
                "interface_width_um": width,
                "classification_matches": bool(classification_matches),
                "median_grid_relative_difference": median_difference,
                "eligible": eligible,
            }
        )
    eligible_widths = [
        row["interface_width_um"]
        for row in width_summaries
        if row["eligible"]
    ]
    selected_width = min(eligible_widths) if eligible_widths else None
    eligible_radii = []
    if selected_width is not None:
        for radius in RADII_UM:
            pair = [
                row
                for row in rows
                if row["interface_width_um"] == selected_width
                and row["radius_um"] == radius
                and row["undercooling_K"] == 12.0
            ]
            if len(pair) == 2 and all(row["survived"] for row in pair):
                eligible_radii.append(radius)
    selected_radius = min(eligible_radii) if eligible_radii else None
    return width_summaries, selected_width, selected_radius


def _plot(rows, output_base):
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 8,
            "axes.linewidth": 0.88,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "xtick.direction": "in",
            "ytick.direction": "in",
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.45), sharey=True)
    colors = {1.0: "#2F6B8A", 2.0: "#D9824B"}
    for axis, width in zip(axes, INTERFACE_WIDTHS_UM):
        for spacing in SPACINGS_UM:
            critical = []
            for undercooling in UNDERCOOLINGS_K:
                stable = [
                    row["radius_um"]
                    for row in rows
                    if row["interface_width_um"] == width
                    and row["spacing_um"] == spacing
                    and row["undercooling_K"] == undercooling
                    and row["survived"]
                ]
                critical.append(min(stable) if stable else np.nan)
            axis.plot(
                UNDERCOOLINGS_K,
                critical,
                marker="o",
                linewidth=1.5,
                markersize=4.5,
                color=colors[spacing],
                label=f"{spacing:.0f} µm",
            )
        axis.set_xlabel("Undercooling (K)")
        axis.set_xticks(UNDERCOOLINGS_K)
        axis.set_yticks(RADII_UM)
        axis.grid(False)
        for spine in axis.spines.values():
            spine.set_color("#222222")
            spine.set_linewidth(0.88)
        axis.tick_params(top=False, right=False, width=0.8)
        axis.text(
            0.05,
            0.95,
            f"$W$ = {width:.0f} µm",
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=8,
        )
    axes[0].set_ylabel("Critical radius (µm)")
    axes[-1].legend(frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(output_base.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def run(out_dir):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    reports = out_dir / "reports"
    figures = out_dir / "figures"
    reports.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    rows = []
    for width in INTERFACE_WIDTHS_UM:
        for radius in RADII_UM:
            for spacing in SPACINGS_UM:
                for undercooling in UNDERCOOLINGS_K:
                    row = _row(spacing, radius, width, undercooling)
                    rows.append(row)
                    print(json.dumps(row), flush=True)
    width_summaries, selected_width, selected_radius = _select(rows)
    report = {
        "stage": "B",
        "model": "uniform-liquid compact-sphere survival",
        "pass": selected_width is not None and selected_radius is not None,
        "selected_interface_width_um": selected_width,
        "selected_radius_um": selected_radius,
        "width_summaries": width_summaries,
        "scan": {
            "interface_widths_um": INTERFACE_WIDTHS_UM,
            "radii_um": RADII_UM,
            "undercoolings_K": UNDERCOOLINGS_K,
            "spacings_um": SPACINGS_UM,
            "dt_s": DT,
            "n_steps": N_STEPS,
            "physical_time_us": DT * N_STEPS * 1e6,
        },
        "elapsed_seconds": time.perf_counter() - started,
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
    }
    _write_csv(reports / "survival_rows.csv", rows)
    (reports / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    _plot(rows, figures / "compact_sphere_critical_radius")
    print(json.dumps(report, indent=2), flush=True)
    if not report["pass"]:
        raise SystemExit(2)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    run(parser.parse_args().out_dir)


if __name__ == "__main__":
    main()
