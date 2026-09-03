"""Focused tests for the Mozaffar ReLU versus smaller-step tanh diagnostic."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.tasks.stochastic_gradient import (
    mozaffar_time_control_0_700_2um as controller_module,
)
from src.pf.tasks.stochastic_gradient import (
    plot_mozaffar_relu_vs_tanh_lr001_2um as plotter,
)
from src.pf.tasks.stochastic_gradient import (
    run_hard_v2_mlp_time_control_50step_2um as common,
)
from src.pf.tasks.stochastic_gradient import (
    run_mozaffar_relu_vs_tanh_lr001_5step_2um as runner,
)


def test_relu_and_tanh_mappings_are_exact_and_relu_is_not_clipped():
    raw = jnp.asarray((-0.5, 0.0, 0.25, 1.5), dtype=jnp.float32)
    relu = controller_module.make_controller(0.25, mapping="direct_relu")
    tanh = controller_module.make_controller(0.25, mapping="bounded_tanh")
    np.testing.assert_array_equal(
        np.asarray(relu.mapped_power(raw)),
        700.0 * np.maximum(np.asarray(raw), 0.0),
    )
    np.testing.assert_allclose(
        np.asarray(tanh.mapped_power(raw)),
        350.0 * (1.0 + np.tanh(np.asarray(raw))),
        rtol=2.0e-7,
        atol=2.0e-5,
    )
    assert float(relu.mapped_power(raw)[-1]) == 1050.0
    assert relu.POWER_MAX_W is None
    assert tanh.POWER_MAX_W == 700.0

    derivative = jax.grad(lambda value: relu.mapped_power(value))
    assert float(derivative(jnp.asarray(-0.25, dtype=jnp.float32))) == 0.0
    assert float(derivative(jnp.asarray(0.25, dtype=jnp.float32))) == 700.0


def test_mapping_change_does_not_change_initial_parameters():
    relu = controller_module.make_controller(0.25, mapping="direct_relu")
    tanh = controller_module.make_controller(0.25, mapping="bounded_tanh")
    relu_parameters = relu.initialize_mlp_parameters()["P"]
    tanh_parameters = tanh.initialize_mlp_parameters()["P"]
    for name in controller_module.PARAMETER_NAMES:
        np.testing.assert_array_equal(relu_parameters[name], tanh_parameters[name])

    tau = relu.normalized_time_grid(134, midpoint=True)
    relu_curves = relu.control_curves({"P": relu_parameters}, tau, tau)
    fields = relu.control_record_fields(relu_curves)
    assert fields["raw_negative_bin_count"] == 46
    assert fields["P_zero_bin_count"] == 46
    assert fields["raw_min"] < 0.0 < fields["raw_max"]


def test_runner_locks_cases_and_disables_morphology_retention(
    monkeypatch, tmp_path
):
    observed = []
    monkeypatch.setattr(
        runner.native_normalizers,
        "load_native_normalizers",
        lambda path: np.asarray((27.35407257080078, 37.7912483215332)),
    )
    monkeypatch.setattr(runner, "preflight", lambda *args: None)
    monkeypatch.setattr(runner.common, "configure_global_fp32", lambda: None)

    def fake_run(initial_tesr, output_dir, **kwargs):
        observed.append((initial_tesr, output_dir, kwargs))
        return "done"

    monkeypatch.setattr(runner.common, "run", fake_run)
    for case_name in runner.CASE_CONFIGS:
        arguments = argparse.Namespace(
            case=case_name,
            initial_tesr=tmp_path / "seed2.tesr",
            target_archive=tmp_path / "target.npz",
            reference_archive=tmp_path / "reference.npz",
            native_normalizers=tmp_path / "normalizers.npz",
            output_dir=tmp_path / case_name,
            source_commit="abc123",
        )
        assert runner.run(arguments) == "done"

    relu = observed[0][2]
    tanh = observed[1][2]
    assert relu["learning_rate"] == 0.1
    assert tanh["learning_rate"] == 0.01
    assert relu["controller_module"].CONTROL_PARAMETERIZATION == "direct_relu"
    assert tanh["controller_module"].CONTROL_PARAMETERIZATION == "bounded_tanh"
    assert relu["controller_module"].ALPHA == tanh["controller_module"].ALPHA == 0.25
    for key in relu:
        if key in ("learning_rate", "controller_module"):
            continue
        if key == "vgg_normalizers":
            np.testing.assert_array_equal(relu[key], tanh[key])
        else:
            assert relu[key] == tanh[key]
    assert relu["retain_morphology_states"] is False
    assert tanh["retain_morphology_states"] is False
    assert common.N_UPDATES == 5
    fields = common._csv_fields_for_controller(relu["controller_module"])
    for name in relu["controller_module"].EXTRA_CSV_FIELDS:
        assert fields.count(name) == 1


def _configuration(case_name):
    case = plotter.CASES[case_name]
    return {
        "control_parameterization": case["mapping"],
        "power_bounds_W": [0.0, None if case_name == "relu_lr01" else 700.0],
        "physical_mapping": case["mapping"],
        "comparison_role": case_name,
        "activation": "tanh_hidden",
        "controller_initialization": {
            "global_strength_alpha": 0.25,
            "master_seed": 1,
        },
        "fixed_velocity_mm_per_s": 700.0,
        "normalizer_reference_process": [190.0, 700.0],
        "target_process": "500-to-100",
        "target_archive": "/target.npz",
        "scalar_reference_archive": "/reference.npz",
        "fixed_bbox_z0_z1_x0_x1": [0, 50, 4, 253],
        "vgg_preprocessing": "native",
        "style_content_weights": [0.5, 1.5],
        "Adam": {
            "learning_rate": case["learning_rate"],
            "beta1": 0.9,
            "beta2": 0.999,
            "epsilon": 1.0e-8,
            "fresh_updates": 5,
        },
        "precision": "global_fp32",
        "backward_kind": "time_only",
        "exact_event_time_ad": True,
        "local_fire_st": False,
        "remat": {
            "mode": "three_level",
            "chunk_steps": 320,
            "inner_steps": 32,
            "chunks_per_block": 64,
        },
        "active_grid": {"size": 134, "definition": "midpoint"},
        "thermal_time_grid": {"n_steps": 14167, "dt_s": 2.0e-7},
        "normalizers": {
            "S0": 27.35407257080078,
            "C0": 37.7912483215332,
            "B0": 0.2472218011256763,
        },
        "retain_morphology_states": False,
    }


def _write_synthetic_run(root, case_name):
    (root / "reports").mkdir(parents=True)
    (root / "numpy").mkdir()
    summary = {
        "complete": True,
        "software_valid": True,
        "history_row_count": 6,
        "best_update": 2,
        "configuration": _configuration(case_name),
    }
    (root / "reports" / "summary.json").write_text(
        json.dumps(summary), encoding="utf-8"
    )
    fieldnames = (
        "update",
        "L_VGG",
        "raw_min",
        "raw_mean",
        "raw_max",
        "P_min",
        "P_mean",
        "P_max",
        "P_std",
        "P_peak_to_peak",
        "P_front_mean",
        "P_back_mean",
        "P_front_minus_back",
        "raw_negative_bin_count",
        "P_zero_bin_count",
        "controller_gradient_norm",
    )
    with (root / "reports" / "trajectory.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for update in range(6):
            writer.writerow(
                {
                    "update": update,
                    "L_VGG": 2.0 - 0.08 * update + 0.02 * update**2,
                    "raw_min": -0.4 + 0.02 * update,
                    "raw_mean": 0.05 + 0.01 * update,
                    "raw_max": 0.3 + 0.03 * update,
                    "P_min": 0.0 if case_name == "relu_lr01" else 200.0,
                    "P_mean": 100.0 + 30.0 * update,
                    "P_max": 220.0 + 40.0 * update,
                    "P_std": 40.0 + 5.0 * update,
                    "P_peak_to_peak": 100.0 + 10.0 * update,
                    "P_front_mean": 80.0 + 35.0 * update,
                    "P_back_mean": 120.0 + 25.0 * update,
                    "P_front_minus_back": -40.0 + 10.0 * update,
                    "raw_negative_bin_count": 46 - update,
                    "P_zero_bin_count": 46 - update if case_name == "relu_lr01" else 0,
                    "controller_gradient_norm": "" if update == 5 else 1.0 + update,
                }
            )
    tau = np.linspace(0.0, 1.0, 257, dtype=np.float32)
    history = np.stack(
        [100.0 + 30.0 * update + (30.0 + update) * (0.5 - tau) for update in range(6)]
    ).astype(np.float32)
    target = np.where(tau < 0.5, 500.0, 100.0).astype(np.float32)
    np.savez_compressed(
        root / "numpy" / "control_curves.npz",
        updates=np.arange(6, dtype=np.int32),
        tau_visual=tau,
        P_history=history,
        target_P_visual=target,
    )


def test_archive_only_plotter_generates_six_pngs_and_summary(
    monkeypatch, tmp_path
):
    relu = tmp_path / "relu"
    tanh = tmp_path / "tanh"
    comparison = tmp_path / "comparison" / "figures"
    _write_synthetic_run(relu, "relu_lr01")
    _write_synthetic_run(tanh, "tanh_lr001")

    def fast_save(figure, path):
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination, dpi=30, facecolor="white")
        plotter.plt.close(figure)

    monkeypatch.setattr(plotter, "_save_png", fast_save)
    outputs = plotter.render_all(relu, tanh, comparison)
    pngs = [path for path in outputs.values() if path.suffix == ".png"]
    assert len(pngs) == 6
    assert all(path.stat().st_size > 0 for path in pngs)
    report = json.loads(outputs["comparison_summary"].read_text(encoding="utf-8"))
    assert set(report) == {"relu_lr01", "tanh_lr001"}
    assert report["relu_lr01"]["max_gradient_norm_u0_u4"] == 5.0
