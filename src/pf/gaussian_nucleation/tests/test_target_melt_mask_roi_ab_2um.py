from __future__ import annotations

import ast
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

from src.pf.tasks.stochastic_gradient import (
    compare_rectangular_target_melt_mask_roi_2um as diagnostic,
)


def _states_for_mask_test():
    shape = (2, 1, 3)
    target = np.asarray(
        (
            1700.0,
            1800.0,
            1900.0,
            1600.0,
            1500.0,
            1800.0,
        ),
        dtype=np.float32,
    )
    candidate = np.full(6, 5000.0, dtype=np.float32)
    return {
        "shape_zyx": shape,
        "xz_index": 0,
        "fixed_observation_bbox": (0, 2, 0, 3),
        "maximum_temperature": np.stack((target, candidate), axis=0),
        "liquidus_temperature": 1723.0,
    }


def test_mask_uses_only_target_liquidus_crossing_cells():
    states = _states_for_mask_test()
    observed = diagnostic.target_melt_cell_mask(states)
    expected = np.asarray(
        ((False, True, True), (False, False, True)), dtype=bool
    )
    np.testing.assert_array_equal(observed, expected)

    states["maximum_temperature"][1] = -1000.0
    np.testing.assert_array_equal(
        diagnostic.target_melt_cell_mask(states), expected
    )


def test_edge_centered_mask_is_symmetric_union_of_cell_footprints():
    cells = np.asarray(((True, False), (False, False)), dtype=bool)
    observed = diagnostic.edge_centered_union_support(cells)
    expected = np.zeros((5, 5), dtype=bool)
    expected[:3, :3] = True
    np.testing.assert_array_equal(observed, expected)


def test_same_fixed_mask_is_applied_after_rendering_to_every_state():
    support = np.asarray(((True, False), (False, True)), dtype=bool)
    boundaries = {
        name: np.full((2, 2), index + 1.0, dtype=np.float32)
        for index, name in enumerate(diagnostic.STATE_ORDER)
    }
    masked = diagnostic.apply_fixed_mask(boundaries, support)
    for index, name in enumerate(diagnostic.STATE_ORDER):
        np.testing.assert_array_equal(
            masked[name],
            np.asarray(
                ((index + 1.0, 0.0), (0.0, index + 1.0)),
                dtype=np.float32,
            ),
        )


def test_vgg_ab_changes_only_the_shared_mask(monkeypatch):
    support = np.asarray(((True, False), (False, True)), dtype=bool)
    boundaries = {
        "target": np.asarray(((1.0, 0.2), (0.4, 0.8)), dtype=np.float32),
        "constant_190_W_baseline": np.asarray(
            ((0.2, 0.9), (0.8, 0.1)), dtype=np.float32
        ),
        "bspline_fit": np.asarray(
            ((0.8, 0.1), (0.3, 0.7)), dtype=np.float32
        ),
    }
    calls = []

    def fake_components(target, candidates):
        calls.append(
            (
                np.array(target, copy=True),
                {name: np.array(value, copy=True) for name, value in candidates.items()},
            )
        )
        return {
            name: {
                "style": np.float32(np.mean((value - target) ** 2)),
                "content": np.float32(np.mean(np.abs(value - target))),
            }
            for name, value in candidates.items()
        }

    monkeypatch.setattr(diagnostic, "_components_against_target", fake_components)
    losses, mode_boundaries = diagnostic.evaluate_vgg_ab(
        boundaries, support, 2.0, 4.0
    )
    assert len(calls) == 2
    np.testing.assert_array_equal(calls[0][0], boundaries["target"])
    np.testing.assert_array_equal(
        calls[1][0], np.where(support, boundaries["target"], 0.0)
    )
    for name in diagnostic.STATE_ORDER:
        np.testing.assert_array_equal(
            calls[1][1][name], np.where(support, boundaries[name], 0.0)
        )
    assert losses["rectangular"]["target"]["weighted_total"] == 0.0
    assert losses["target_melt_masked"]["target"]["weighted_total"] == 0.0
    assert mode_boundaries["rectangular"] is boundaries


def test_comparison_metrics_report_gap_and_relative_improvement():
    def loss(total, style, content):
        return {
            "style_raw": style,
            "content_raw": content,
            "weighted_style": 0.0,
            "weighted_content": total,
            "weighted_total": total,
        }

    losses = {
        "rectangular": {
            "target": loss(0.0, 0.0, 0.0),
            "constant_190_W_baseline": loss(4.0, 3.0, 2.0),
            "bspline_fit": loss(2.0, 1.0, 1.0),
        },
        "target_melt_masked": {
            "target": loss(0.0, 0.0, 0.0),
            "constant_190_W_baseline": loss(3.0, 2.5, 2.0),
            "bspline_fit": loss(1.0, 0.5, 0.5),
        },
    }
    metrics = diagnostic.comparison_metrics(losses)
    assert metrics["rectangular"]["baseline_minus_bspline_total"] == 2.0
    assert metrics["rectangular"]["bspline_relative_improvement"] == 0.5
    assert metrics["target_melt_masked"]["baseline_minus_bspline_total"] == 2.0
    np.testing.assert_allclose(
        metrics["target_melt_masked"]["bspline_relative_improvement"],
        2.0 / 3.0,
    )
    assert metrics["masked_vs_rectangular"]["gap_ratio"] == 1.0


def test_rendering_writes_png_svg_pdf_but_no_npz_or_tiff(tmp_path):
    boundaries = {
        name: np.linspace(0.0, 1.0, 45, dtype=np.float32).reshape((5, 9))
        for name in diagnostic.STATE_ORDER
    }
    support = np.zeros((5, 9), dtype=bool)
    support[1:4, 2:8] = True
    states = {
        "fixed_observation_bbox": (0, 2, 0, 4),
        "spacing_mm": (0.002, 0.002, 0.002),
    }
    masked = diagnostic.apply_fixed_mask(boundaries, support)
    modes = {"rectangular": boundaries, "target_melt_masked": masked}
    diagnostic.render_target_mask_figure(
        states, boundaries, support, tmp_path / "mask.png"
    )
    diagnostic.render_ab_figure(states, modes, tmp_path / "ab.png")
    assert (tmp_path / "mask.png").is_file()
    assert (tmp_path / "ab.png").is_file()
    assert (tmp_path / "mask.svg").is_file()
    assert (tmp_path / "ab.svg").is_file()
    assert (tmp_path / "mask.pdf").is_file()
    assert (tmp_path / "ab.pdf").is_file()
    assert not list(tmp_path.glob("*.npz"))
    assert not list(tmp_path.glob("*.tif*"))


def test_entrypoint_contains_no_forward_optimizer_or_derivative_path():
    source_path = Path(diagnostic.__file__)
    source = source_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = []
    called_attributes = []
    called_names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            called_attributes.append(node.func.attr)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            called_names.append(node.func.id)
    assert not any("backward_solver" in name for name in imported)
    assert "optax" not in imported
    assert "make_hard_v2_forward" not in source
    assert "_run_candidate_forward" not in called_names
    assert not {"grad", "value_and_grad", "vjp", "jvp"}.intersection(
        called_attributes
    )
