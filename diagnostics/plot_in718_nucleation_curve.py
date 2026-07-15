"""Plot the Scheme-A IN718-like CNT rate and per-cell nucleation probability."""
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from src.pf.calibration.ambbench_case0 import (
    LIQUIDUS_TEMPERATURE,
    SOLIDUS_TEMPERATURE,
    model_config,
)
from src.pf.calibration.vgg_soft_objective import BASE_PARAMETERS
from src.pf.nucleation.common import nucleation_intensity


OUT_DIR = Path("data/local_results/pf/cnt_liquidus_scheme_a")


def main():
    jax.config.update("jax_enable_x64", True)
    config = model_config()
    undercooling = jnp.linspace(0.0, 300.0, 30001)
    temperature = LIQUIDUS_TEMPERATURE - undercooling
    intensity, _ = nucleation_intensity(
        temperature, BASE_PARAMETERS, config
    )

    undercooling = np.asarray(undercooling)
    intensity = np.asarray(intensity)
    probability = -np.expm1(-intensity)
    spacing_m = np.asarray(config.spacing) * 1e-3
    cell_time_measure = config.dt * np.prod(spacing_m)
    effective_rate = intensity / (
        BASE_PARAMETERS.rate_scale * cell_time_measure
    )

    peak_index = int(np.argmax(probability))
    peak_undercooling = float(undercooling[peak_index])
    peak_probability = float(probability[peak_index])
    candidate_undercooling = LIQUIDUS_TEMPERATURE - SOLIDUS_TEMPERATURE
    candidate_probability = float(
        np.interp(candidate_undercooling, undercooling, probability)
    )

    figure_dir = OUT_DIR / "figures"
    report_dir = OUT_DIR / "reports"
    figure_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(8.0, 7.2), sharex=True)
    axes[0].plot(undercooling, probability, color="#2563eb", linewidth=2.2)
    axes[0].set_ylabel(r"Nucleation probability $P_n$")
    axes[0].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    axes[0].annotate(
        rf"peak: $\Delta T={peak_undercooling:.2f}$ K"
        f"\n$P_n={peak_probability:.3e}$",
        xy=(peak_undercooling, peak_probability),
        xytext=(82, 0.78 * peak_probability),
        arrowprops={"arrowstyle": "->", "color": "#b45309"},
        color="#92400e",
    )

    axes[1].plot(
        undercooling,
        effective_rate / 1e20,
        color="#0f766e",
        linewidth=2.2,
    )
    axes[1].set_xlabel(r"Undercooling $\Delta T=T_l-T$ (K)")
    axes[1].set_ylabel(r"Effective CNT rate $J$ ($10^{20}$)")

    for axis in axes:
        axis.axvline(15.0, color="#6b7280", linestyle=":", linewidth=1.5)
        axis.axvline(
            peak_undercooling,
            color="#d97706",
            linestyle="--",
            linewidth=1.5,
        )
        axis.axvline(
            candidate_undercooling,
            color="#dc2626",
            linestyle="-.",
            linewidth=1.5,
        )
        axis.axvspan(
            candidate_undercooling,
            undercooling[-1],
            color="#dc2626",
            alpha=0.055,
        )
        axis.grid(alpha=0.25)
        axis.set_xlim(0.0, undercooling[-1])

    axes[0].text(
        15.0, axes[0].get_ylim()[1] * 0.97, "15 K", ha="center", va="top"
    )
    axes[0].text(
        candidate_undercooling,
        axes[0].get_ylim()[1] * 0.97,
        "candidate starts at 76 K",
        ha="left",
        va="top",
        color="#b91c1c",
    )
    fig.suptitle("IN718-like CNT nucleation curve — Scheme A")
    fig.text(
        0.5,
        0.01,
        rf"$T_l={LIQUIDUS_TEMPERATURE:.0f}$ K, "
        rf"$\Delta t={config.dt:.1e}$ s, "
        rf"$\Delta x={spacing_m[0] * 1e6:.0f}$ $\mu$m, "
        rf"rate scale $={BASE_PARAMETERS.rate_scale:g}$",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.96))

    figure_path = figure_dir / "in718_cnt_nucleation_curve.png"
    report_path = report_dir / "in718_cnt_nucleation_curve.txt"
    fig.savefig(figure_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    report_path.write_text(
        "\n".join(
            [
                f"liquidus_temperature_K={LIQUIDUS_TEMPERATURE:.9g}",
                f"solidus_temperature_K={SOLIDUS_TEMPERATURE:.9g}",
                f"peak_undercooling_K={peak_undercooling:.9g}",
                f"peak_temperature_K={LIQUIDUS_TEMPERATURE - peak_undercooling:.9g}",
                f"peak_probability_per_cell_step={peak_probability:.12g}",
                f"candidate_start_undercooling_K={candidate_undercooling:.9g}",
                f"candidate_start_probability_per_cell_step={candidate_probability:.12g}",
                f"candidate_start_to_peak_ratio={candidate_probability / peak_probability:.12g}",
                f"rate_scale={BASE_PARAMETERS.rate_scale:.12g}",
                f"dt_s={config.dt:.12g}",
                f"cell_volume_m3={np.prod(spacing_m):.12g}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"saved {figure_path}")
    print(f"saved {report_path}")
    print(
        f"peak dT={peak_undercooling:.2f} K, "
        f"Pn={peak_probability:.6e}; "
        f"Pn(76 K)/Pn_peak={candidate_probability / peak_probability:.4f}"
    )


if __name__ == "__main__":
    main()
