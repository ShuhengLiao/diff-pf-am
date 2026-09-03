"""Focused tests for the Mozaffar-alpha Native-VGG A/B workflow."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from src.pf.tasks.stochastic_gradient import (
    analyze_controller_function_space_ablation_2um as repository_controller,
)
from src.pf.tasks.stochastic_gradient import (
    mozaffar_time_control_0_700_2um as controller_module,
)
from src.pf.tasks.stochastic_gradient import (
    plot_mozaffar_alpha_ab_high_low_2um as ab_plotter,
)
from src.pf.tasks.stochastic_gradient import (
    plot_mozaffar_alpha_native_high_low_2um as run_plotter,
)
from src.pf.tasks.stochastic_gradient import (
    prepare_native_vgg_500_100_normalizers_2um as normalizer_tool,
)
from src.pf.tasks.stochastic_gradient import (
    run_hard_v2_mlp_time_control_50step_2um as common,
)
from src.pf.tasks.stochastic_gradient import (
    run_mozaffar_alpha_native_high_low_10step_2um as runner,
)


def test_alpha_controller_reproduces_repo_seed_and_only_scales_initialization():
    base = repository_controller.initialize_mozaffar_repo_parameters(seed=1)
    quarter = controller_module.make_controller(0.25)
    full = controller_module.make_controller(1.0)
    quarter_parameters = quarter.initialize_mlp_parameters()["P"]
    full_parameters = full.initialize_mlp_parameters()["P"]
    for name in controller_module.PARAMETER_NAMES:
        np.testing.assert_array_equal(full_parameters[name], base[name])
        np.testing.assert_array_equal(
            quarter_parameters[name], np.asarray(base[name]) * np.float32(0.25)
        )

    tau = quarter.normalized_time_grid(134, midpoint=True)
    quarter_raw = np.asarray(quarter.apply_mlp(quarter_parameters, tau))
    expected = repository_controller.apply_mozaffar_repo(
        quarter_parameters, jnp.asarray(tau, dtype=jnp.float32)
    )["preactivation"]
    np.testing.assert_array_equal(quarter_raw, expected)


def test_0700_mapping_is_exact_finite_and_bounded():
    for alpha in (0.25, 1.0):
        controller = controller_module.make_controller(alpha)
        parameters = controller.initialize_mlp_parameters()
        tau = controller.normalized_time_grid(134, midpoint=True)
        raw = np.asarray(controller.apply_mlp(parameters["P"], tau))
        power = np.asarray(controller.active_power_schedule(parameters, tau))
        np.testing.assert_allclose(
            power,
            350.0 * (1.0 + np.tanh(raw)),
            rtol=2.0e-7,
            atol=2.0e-5,
        )
        assert np.all(np.isfinite(power))
        assert np.min(power) >= 0.0
        assert np.max(power) <= 700.0
    with pytest.raises(ValueError, match="0.25 or 1.0"):
        controller_module.make_controller(0.5)


def test_parameter_history_retains_raw_active_and_visual_curves(tmp_path):
    controller = controller_module.make_controller(0.25)
    parameters = controller.initialize_mlp_parameters()
    host = controller.parameters_to_host(parameters)
    path = tmp_path / "controller_params_history.npz"
    controller.save_parameter_history(path, (host, host))
    with np.load(path, allow_pickle=False) as archive:
        assert archive["raw_active_history"].shape == (2, 134)
        assert archive["raw_visual_history"].shape == (2, 257)
        assert np.all(np.isfinite(archive["raw_active_history"]))
        assert np.all(np.isfinite(archive["raw_visual_history"]))


def test_native_preprocessing_skips_resize_and_current_default_is_unchanged(
    monkeypatch,
):
    torch = pytest.importorskip("torch")
    from src.pf.vgg_design import vgg_bridge

    boundary = torch.linspace(0.0, 1.0, 101 * 499).reshape(1, 101, 499)
    default = vgg_bridge._prepare_images(
        torch, boundary, (128, 880), "cpu", vertical_flip=True
    )
    explicit = vgg_bridge._prepare_images(
        torch,
        boundary,
        (128, 880),
        "cpu",
        vertical_flip=True,
        preprocessing="current",
    )
    assert torch.equal(default, explicit)

    def forbidden(*args, **kwargs):
        raise AssertionError("Native preprocessing must not interpolate")

    monkeypatch.setattr(torch.nn.functional, "interpolate", forbidden)
    native = vgg_bridge._prepare_images(
        torch,
        boundary,
        (128, 880),
        "cpu",
        vertical_flip=True,
        preprocessing="native",
    )
    assert tuple(native.shape) == (1, 3, 101, 499)


def _write_normalizer_inputs(target_path, reference_path):
    target_boundary = np.linspace(0.0, 1.0, 101 * 499, dtype=np.float32).reshape(
        101, 499
    )
    np.savez_compressed(
        target_path,
        target_boundary=target_boundary,
        target_seed=np.asarray(1, dtype=np.int32),
        target_P_active=np.concatenate(
            (
                np.full(67, 500.0, dtype=np.float32),
                np.full(67, 100.0, dtype=np.float32),
            )
        ),
        fixed_velocity_mm_per_s=np.asarray(700.0, dtype=np.float32),
        fixed_observation_bbox=np.asarray((0, 50, 4, 253), dtype=np.int32),
    )
    np.savez_compressed(
        reference_path,
        reference_boundary=target_boundary[::-1].copy(),
        reference_seed=np.asarray(2, dtype=np.int32),
        reference_power_W=np.asarray(190.0, dtype=np.float32),
        fixed_velocity_mm_per_s=np.asarray(700.0, dtype=np.float32),
        fixed_observation_bbox=np.asarray((0, 50, 4, 253), dtype=np.int32),
    )


def test_native_normalizers_use_500_100_target_and_retained_reference(
    monkeypatch, tmp_path
):
    from src.pf.ss316l_design import roi_vgg_design
    from src.pf.vgg_design import vgg_bridge

    target = tmp_path / "target.npz"
    reference = tmp_path / "reference.npz"
    output = tmp_path / "native.npz"
    _write_normalizer_inputs(target, reference)
    observed = {}

    def fake_configure(boundary, **kwargs):
        observed["shape"] = np.asarray(boundary).shape
        observed.update(kwargs)

    monkeypatch.setattr(roi_vgg_design, "configure_vgg_target", fake_configure)
    monkeypatch.setattr(
        vgg_bridge,
        "components_np",
        lambda boundary: {
            "style": np.asarray(101.25, dtype=np.float32),
            "content": np.asarray(37.5, dtype=np.float32),
        },
    )
    payload = normalizer_tool.prepare(target, reference, output, "deadbeef")
    np.testing.assert_array_equal(
        normalizer_tool.load_native_normalizers(output), (101.25, 37.5)
    )
    assert payload["S0"] == 101.25
    assert payload["C0"] == 37.5
    assert observed == {
        "shape": (101, 499),
        "device": "cpu",
        "vertical_flip": True,
        "preprocessing": "native",
    }


def test_runner_freezes_ab_configuration_except_alpha_and_gpu(monkeypatch, tmp_path):
    observed = []
    monkeypatch.setattr(
        runner.native_normalizers,
        "load_native_normalizers",
        lambda path: np.asarray((101.25, 37.5)),
    )
    monkeypatch.setattr(runner, "preflight", lambda *args: None)
    monkeypatch.setattr(runner.common, "configure_global_fp32", lambda: None)

    def fake_run(initial_tesr, output_dir, **kwargs):
        observed.append((initial_tesr, output_dir, kwargs))
        return "done"

    monkeypatch.setattr(runner.common, "run", fake_run)
    for alpha in (0.25, 1.0):
        arguments = argparse.Namespace(
            alpha=alpha,
            initial_tesr=tmp_path / "seed2.tesr",
            target_archive=tmp_path / "target.npz",
            reference_archive=tmp_path / "reference.npz",
            native_normalizers=tmp_path / "normalizers.npz",
            output_dir=tmp_path / f"alpha_{alpha}",
            source_commit="abc123",
        )
        assert runner.run(arguments) == "done"
    left = observed[0][2]
    right = observed[1][2]
    for key in left:
        if key == "controller_module":
            assert left[key].ALPHA == 0.25
            assert right[key].ALPHA == 1.0
        elif key == "vgg_normalizers":
            np.testing.assert_array_equal(left[key], right[key])
        else:
            assert left[key] == right[key]
    assert left["learning_rate"] == 0.1
    assert left["backward_kind"] == "time_only"
    assert left["vgg_preprocessing"] == "native"
    assert left["remat_mode"] == "three_level"
    assert left["remat_inner_steps"] == 32
    assert left["remat_chunks_per_block"] == 64
    assert common.N_UPDATES == 10
    assert "P_std" in common.CSV_FIELDS
    assert "P_peak_to_peak" in common.CSV_FIELDS


def _configuration(alpha):
    return {
        "controller_initialization": {"global_strength_alpha": alpha},
        "power_bounds_W": [0.0, 700.0],
        "fixed_velocity_mm_per_s": 700.0,
        "normalizer_reference_process": [190.0, 700.0],
        "target_process": "500-to-100",
        "target_archive": "/target.npz",
        "scalar_reference_archive": "/reference.npz",
        "fixed_bbox_z0_z1_x0_x1": [0, 50, 4, 253],
        "vgg_preprocessing": "native",
        "style_content_weights": [0.5, 1.5],
        "Adam": {
            "learning_rate": 0.1,
            "beta1": 0.9,
            "beta2": 0.999,
            "epsilon": 1.0e-8,
            "fresh_updates": 10,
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
        "normalizers": {"S0": 101.25, "C0": 37.5, "B0": 0.1},
    }


def _write_synthetic_run(root, alpha):
    (root / "reports").mkdir(parents=True)
    (root / "numpy").mkdir()
    summary = {
        "complete": True,
        "software_valid": True,
        "history_row_count": 11,
        "best_update": 6,
        "configuration": _configuration(alpha),
    }
    (root / "reports" / "summary.json").write_text(
        json.dumps(summary), encoding="utf-8"
    )
    fieldnames = (
        "update",
        "L_VGG",
        "P_min",
        "P_mean",
        "P_max",
        "P_std",
        "P_peak_to_peak",
        "P_front_minus_back",
    )
    with (root / "reports" / "trajectory.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for update in range(11):
            writer.writerow(
                {
                    "update": update,
                    "L_VGG": 2.0 - 0.05 * update + 0.1 * alpha,
                    "P_min": 100.0,
                    "P_mean": 350.0,
                    "P_max": 600.0,
                    "P_std": 20.0 + 3.0 * update,
                    "P_peak_to_peak": 40.0 + 6.0 * update,
                    "P_front_minus_back": -20.0 + 8.0 * update,
                }
            )
    tau = np.linspace(0.0, 1.0, 257, dtype=np.float32)
    history = np.stack(
        [350.0 + (update * 10.0) * (0.5 - tau) for update in range(11)]
    ).astype(np.float32)
    target = np.where(tau < 0.5, 500.0, 100.0).astype(np.float32)
    np.savez_compressed(
        root / "numpy" / "control_curves.npz",
        updates=np.arange(11, dtype=np.int32),
        tau_visual=tau,
        P_history=history,
        target_P_visual=target,
    )
    shape = (50, 1, 260)
    cells = int(np.prod(shape))
    eta = np.zeros((4, cells, 2), dtype=np.float32)
    eta[:, :, 0] = 1.0
    maximum = np.full((4, cells), 1800.0, dtype=np.float32)
    np.savez_compressed(
        root / "numpy" / "morphology_forward_states.npz",
        state_roles=np.asarray(("initial", "best", "final", "target")),
        eta=eta,
        maximum_temperature=maximum,
        shape_zyx=np.asarray(shape, dtype=np.int32),
        spacing_mm=np.asarray((0.002, 0.002, 0.002)),
        xz_index=np.asarray(0, dtype=np.int32),
        liquidus_temperature=np.asarray(1723.0),
        colors=np.asarray(((0.2, 0.4, 0.8), (0.8, 0.3, 0.2))),
    )


def test_archive_only_plotters_generate_exactly_eight_pngs(monkeypatch, tmp_path):
    alpha025 = tmp_path / "alpha025"
    alpha1 = tmp_path / "alpha1"
    _write_synthetic_run(alpha025, 0.25)
    _write_synthetic_run(alpha1, 1.0)

    def fake_fields(problem, result, colors):
        z, _, x = problem["shape_zyx"]
        return {
            "orientation_rgb": np.ones((z, x, 3), dtype=np.float32),
            "boundary_rgba": np.zeros((2 * z + 1, 2 * x + 1, 4), dtype=np.float32),
            "melted_xz": np.ones((z, x), dtype=bool),
        }

    def fast_save(figure, path):
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination, dpi=30, facecolor="white")
        run_plotter.plt.close(figure)

    monkeypatch.setattr(run_plotter, "_cross_init_morphology_fields", fake_fields)
    monkeypatch.setattr(run_plotter, "_save_png", fast_save)
    monkeypatch.setattr(ab_plotter, "_save_png", fast_save)
    outputs025 = run_plotter.render_all(alpha025)
    outputs1 = run_plotter.render_all(alpha1)
    outputs_ab = ab_plotter.render_all(alpha025, alpha1, tmp_path / "comparison")
    produced = [*outputs025.values(), *outputs1.values(), *outputs_ab.values()]
    assert len(produced) == 8
    assert all(path.suffix == ".png" and path.stat().st_size > 0 for path in produced)
