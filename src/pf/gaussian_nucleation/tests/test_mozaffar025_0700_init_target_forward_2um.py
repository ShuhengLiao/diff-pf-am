from pathlib import Path

import jax.numpy as jnp
import numpy as np

from src.pf.tasks.stochastic_gradient import (
    analyze_controller_function_space_ablation_2um as controller,
)
from src.pf.tasks.stochastic_gradient.analyze_mozaffar_initialization_strength_2um import (
    initialize_scaled_mozaffar_parameters,
)
from src.pf.tasks.stochastic_gradient.plot_high_low_kaiming_swiglu_event_only_0_1000_lr01_2um import (
    _crop_morphology_fields,
)
from src.pf.tasks.stochastic_gradient.run_mozaffar025_0700_init_forward_2um import (
    ALPHA,
    CONTROLLER_SEED,
    EXPECTED_TARGET_COMMIT,
    controller_curves,
    load_target_contract,
    power_statistics,
)


def test_controller_is_exact_alpha_quarter_repo_seed_one_and_0700_mapping():
    curves = controller_curves()
    parameters = initialize_scaled_mozaffar_parameters(CONTROLLER_SEED, ALPHA)
    expected_raw = np.asarray(
        controller.apply_mozaffar_repo(
            parameters, jnp.asarray(curves["tau_active"], dtype=jnp.float32)
        )["preactivation"],
        dtype=np.float32,
    )
    expected_power = 350.0 * (1.0 + np.tanh(expected_raw))
    np.testing.assert_array_equal(curves["raw_active"], expected_raw)
    np.testing.assert_allclose(
        curves["P_active"], expected_power, rtol=2.0e-7, atol=2.0e-5
    )
    assert curves["P_active"].shape == (134,)
    assert np.min(curves["P_active"]) > 0.0
    assert np.max(curves["P_active"]) < 700.0
    statistics = power_statistics(curves["raw_active"], curves["P_active"])
    assert np.isclose(
        statistics["P_front_minus_back_W"],
        statistics["P_front_mean_W"] - statistics["P_back_mean_W"],
    )


def _write_target(path):
    shape = (50, 100, 260)
    cells = int(np.prod(shape))
    power = np.concatenate(
        (
            np.full(67, 500.0, dtype=np.float32),
            np.full(67, 100.0, dtype=np.float32),
        )
    )
    np.savez_compressed(
        path,
        target_eta=np.zeros((cells, 1), dtype=np.float32),
        target_maximum_temperature=np.zeros(cells, dtype=np.float32),
        target_P_active=power,
        target_P_visual=np.where(
            np.linspace(0.0, 1.0, 257, dtype=np.float32) < 0.5,
            500.0,
            100.0,
        ).astype(np.float32),
        tau_visual=np.linspace(0.0, 1.0, 257, dtype=np.float32),
        fixed_velocity_mm_per_s=np.asarray(700.0, dtype=np.float32),
        target_seed=np.asarray(1, dtype=np.int32),
        shape_zyx=np.asarray(shape, dtype=np.int32),
        spacing_mm=np.asarray((0.002, 0.002, 0.002), dtype=np.float64),
        xz_index=np.asarray(50, dtype=np.int32),
        liquidus_temperature=np.asarray(1723.0, dtype=np.float64),
        fixed_observation_bbox=np.asarray((0, 50, 4, 253), dtype=np.int32),
        source_commit=np.asarray(EXPECTED_TARGET_COMMIT),
        fired=np.asarray(205, dtype=np.int32),
        blocked=np.asarray(843, dtype=np.int32),
        melt_x_extent_um=np.asarray(446.0, dtype=np.float64),
        melt_depth_um=np.asarray(86.0, dtype=np.float64),
        melt_cell_count_xz=np.asarray(6674, dtype=np.int64),
        touches_x_boundary=np.asarray(False),
        touches_bottom=np.asarray(False),
    )


def test_target_contract_requires_seed1_500_100_2um_700mmps(tmp_path):
    target_path = Path(tmp_path) / "target.npz"
    _write_target(target_path)
    target = load_target_contract(target_path)
    assert target["shape_zyx"] == (50, 100, 260)
    assert target["fixed_observation_bbox"] == (0, 50, 4, 253)
    np.testing.assert_array_equal(target["target_P_active"][:67], 500.0)
    np.testing.assert_array_equal(target["target_P_active"][67:], 100.0)


def test_edge_centered_roi_crop_uses_doubled_grid_indices():
    rgb = np.arange(6 * 8 * 3).reshape(6, 8, 3)
    outline = np.arange(13 * 17 * 4).reshape(13, 17, 4)
    melted = np.arange(6 * 8).reshape(6, 8)
    bbox = (1, 5, 2, 7)
    cropped = _crop_morphology_fields(
        {
            "orientation_rgb": rgb,
            "boundary_rgba": outline,
            "melted_xz": melted,
        },
        bbox,
    )
    np.testing.assert_array_equal(cropped["orientation_rgb"], rgb[1:5, 2:7])
    np.testing.assert_array_equal(
        cropped["boundary_rgba"], outline[2:11, 4:15]
    )
    np.testing.assert_array_equal(cropped["melted_xz"], melted[1:5, 2:7])
