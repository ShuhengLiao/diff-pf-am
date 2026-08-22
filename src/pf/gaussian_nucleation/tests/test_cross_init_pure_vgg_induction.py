from __future__ import annotations

from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.pf.tasks.stochastic_gradient import (
    run_hard_v2_cross_init_pure_vgg_50step_5um as cross,
)
from src.pf.tasks.stochastic_gradient import (
    run_hard_v2_vgg_spatial_induction_50step_5um as generic,
)
from src.pf.tasks.stochastic_gradient import (
    render_cross_init_morphology_forward_states as retained_renderer,
)
from src.pf.ss316l_design.roi_vgg_design import _orientation_probabilities


Bank = namedtuple(
    "Bank", "site_linear_indices threshold_uniform orientations priority"
)


def _tesr(path, *, shape=(104, 40, 20), spacing_mm=(0.005, 0.005, 0.005)):
    Path(path).write_text(
        "\n".join(
            (
                "***tesr",
                " **format",
                "   2.2",
                " **general",
                "   3",
                "   " + " ".join(str(value) for value in shape),
                "   " + " ".join(str(value) for value in spacing_mm),
                " **cell",
            )
        )
        + "\n",
        encoding="utf-8",
    )


def _problem(initial, raw):
    sites = np.asarray((0, 2, 4), dtype=np.int32)
    initial = np.asarray(initial, dtype=np.int32)
    raw = np.asarray(raw, dtype=np.int32)
    mapped = raw + (raw >= initial[sites])
    return {
        "initial_orientation_indices": initial,
        "bank": Bank(
            sites,
            np.asarray((0.1, 0.2, 0.3), dtype=np.float32),
            mapped,
            np.asarray((0.7, 0.8, 0.9), dtype=np.float32),
        ),
    }


def _record(image_loss, *, guard=0.0, valid=True, mask=1.0):
    return {
        "q": np.asarray((0.0, 0.0)),
        "process": np.asarray((190.0, 700.0)),
        "image_loss": image_loss,
        "normalized_style": 1.0,
        "normalized_content": 1.0,
        "normalized_boundary": 1.0,
        "total_loss": image_loss + guard,
        "L_opt": image_loss + guard,
        "melt_guard": guard,
        "mask_hat": mask,
        "fired_count": 1,
        "blocked_count": 2,
        "maximum_opportunities": 3,
        "melt_x_extent_um": 4.0,
        "melt_depth_um": 5.0,
        "touches_x_boundary": False,
        "touches_bottom": False,
        "software_valid": valid,
    }


def test_tesr_contract_accepts_only_frozen_shape_and_spacing(tmp_path):
    valid = tmp_path / "valid.tesr"
    _tesr(valid)
    report = cross.tesr_contract(valid)
    assert report["shape_xyz"] == (104, 40, 20)
    assert report["spacing_um"] == (5.0, 5.0, 5.0)

    invalid = tmp_path / "invalid.tesr"
    _tesr(invalid, spacing_mm=(0.002, 0.002, 0.002))
    with pytest.raises(RuntimeError, match="5 um spacing"):
        cross.tesr_contract(invalid)


def test_crn_contract_compares_raw_orientation_source():
    raw = np.asarray((1, 2, 3), dtype=np.int32)
    initial_a = _problem((0, 5, 1, 4, 2), raw)
    initial_b = _problem((3, 5, 0, 4, 5), raw)
    report = cross.validate_crn_contract(initial_a, initial_b)
    assert report == {
        "candidate_count": 3,
        "same_candidate_bank": True,
        "same_threshold_source": True,
        "same_priority_source": True,
        "same_random_orientation_source": True,
    }

    changed = dict(initial_b)
    changed["bank"] = initial_b["bank"]._replace(
        priority=np.asarray((0.7, 0.8, 0.1), dtype=np.float32)
    )
    with pytest.raises(RuntimeError, match="priority"):
        cross.validate_crn_contract(initial_a, changed)


def test_monitor_only_mask_cannot_change_optimizer_gradient():
    def scalar(q):
        image = 0.5 * q[0] ** 2 + 1.5 * q[1] ** 2
        guard = 0.25 * q[0]
        mask = 100.0 * q[0] - 70.0 * q[1]
        return generic.compose_monitor_only_loss(image, guard, mask)[0]

    q = jnp.asarray((0.4, -0.2), dtype=jnp.float32)
    observed = jax.grad(scalar)(q)
    expected = jax.grad(
        lambda value: 0.5 * value[0] ** 2
        + 1.5 * value[1] ** 2
        + 0.25 * value[0]
    )(q)
    np.testing.assert_array_equal(observed, expected)


def test_orientation_renderer_has_finite_liquid_state_gradient():
    eta = jnp.zeros((2, 3, 30), dtype=jnp.float32)
    cotangent = jnp.arange(30, dtype=jnp.float32).reshape((1, 1, 30))
    gradient = jax.grad(
        lambda value: jnp.sum(
            _orientation_probabilities(value, beta=10.0) * cotangent
        )
    )(eta)
    assert bool(jnp.all(jnp.isfinite(gradient)))
    assert float(jnp.linalg.norm(gradient)) > 0.0


def test_safe_orientation_norm_preserves_renderer_primal():
    eta = jnp.asarray(
        np.random.RandomState(4).normal(size=(2, 3, 30)), dtype=jnp.float32
    )
    epsilon = jnp.asarray(1.0e-3, dtype=eta.dtype)
    reference_norm = jnp.maximum(
        jnp.linalg.norm(eta, axis=-1, keepdims=True), epsilon
    )
    reference = jax.nn.softmax(10.0 * eta / reference_norm, axis=-1)
    observed = _orientation_probabilities(eta, beta=10.0)
    np.testing.assert_allclose(observed, reference, rtol=1.0e-6, atol=1.0e-7)


def test_scientific_best_is_eligible_and_earliest_on_ties():
    best = None
    for update, record in enumerate(
        (
            _record(2.0),
            _record(1.0, guard=1.0),
            _record(1.5),
            _record(1.5),
            _record(0.5, valid=False),
        )
    ):
        best, _ = generic.update_best(best, record, update, key="image_loss")
    assert best["update"] == 2
    assert best["image_loss"] == 1.5


def test_cross_init_row_contract_and_51_state_gate():
    best, _ = generic.update_best(None, _record(2.0), 0, key="image_loss")
    boundary, _ = generic.update_best(
        None, _record(2.0), 0, key="normalized_boundary"
    )
    rows = []
    for update in range(51):
        record = _record(2.0 - 0.01 * update, mask=1.0 - 0.005 * update)
        record["gradient"] = (
            None if update == 50 else np.asarray((1.0, -1.0))
        )
        record["gradient_runtime_seconds"] = None if update == 50 else 1.0
        best, _ = generic.update_best(best, record, update, key="image_loss")
        rows.append(
            generic.cross_init_history_row(
                update,
                record,
                best,
                boundary,
                delta_q=(0.0, 0.0),
                normalizers=(2.0, 3.0, 4.0),
            )
        )
    generic.validate_complete_history(rows, n_updates=50, segment_start=0)
    assert len(rows) == 51
    assert sum(row["gradient_norm"] != "" for row in rows) == 50
    assert rows[-1]["gradient_norm"] == ""
    assert rows[-1]["best_L_VGG_so_far"] == 1.5


def test_dedicated_runner_freezes_cross_init_configuration(tmp_path):
    initial_problem = object()
    target_problem = object()
    metadata = {"crn": {"same_candidate_bank": True}}
    with mock.patch.object(
        cross,
        "build_cross_init_problems",
        return_value=(initial_problem, target_problem, metadata),
    ), mock.patch(
        "src.pf.tasks.stochastic_gradient."
        "run_hard_v2_vgg_spatial_induction_50step_5um.run",
        return_value={"complete": True},
    ) as delegated:
        result = cross.run("a.tesr", "b.tesr", tmp_path, sanity_only=True)
    assert result["complete"] is True
    arguments = delegated.call_args
    assert arguments.kwargs["prepared_problem"] is initial_problem
    assert arguments.kwargs["prepared_target_problem"] is target_problem
    assert arguments.kwargs["n_updates"] == 50
    assert arguments.kwargs["learning_rate"] == 0.1
    assert arguments.kwargs["boundary_beta"] == 10.0
    assert arguments.kwargs["morphology_weights"] == (0.5, 1.5, 0.0)
    assert arguments.kwargs["morphology_anchor_update"] is None
    assert arguments.kwargs["monitor_mask_only"] is True
    assert arguments.kwargs["cross_init_outputs"] is True
    assert arguments.kwargs.get("mask_schedule") is None
    assert arguments.kwargs.get("fixed_mask_weight") is None
    assert arguments.kwargs["sanity_only"] is True


def test_cross_init_exports_exactly_three_clear_pngs(tmp_path):
    rows = [
        {
            "update": update,
            "image_loss": 2.0 - 0.1 * update,
            "best_image_loss_so_far": 2.0 - 0.1 * update,
            "normalized_style": 1.0 - 0.02 * update,
            "normalized_content": 1.0 - 0.04 * update,
            "normalized_boundary": 1.0 - 0.03 * update,
            "mask_hat": 1.0 - 0.01 * update,
        }
        for update in range(3)
    ]
    loss_path = tmp_path / "loss.png"
    monitor_path = tmp_path / "monitors.png"
    morphology_path = tmp_path / "morphology.png"
    generic._save_cross_init_loss_figure(loss_path, rows)
    generic._save_cross_init_monitor_figure(monitor_path, rows)

    shape = (2, 1, 3)
    eta = np.zeros((np.prod(shape), 2), dtype=np.float32)
    eta[:, 0] = 1.0
    eta[2::2, 0] = 0.0
    eta[2::2, 1] = 1.0
    result = {
        "eta": eta,
        "maximum_temperature": np.full(
            np.prod(shape), 1800.0, dtype=np.float32
        ),
    }
    problem = {
        "shape_zyx": shape,
        "xz_index": 0,
        "config": SimpleNamespace(
            spacing=(0.005, 0.005, 0.005),
            nucleation=SimpleNamespace(liquidus_temperature=1700.0),
        ),
    }
    panels = tuple((label, (0.0, 0.0), result) for label in (
        "Initial A", "Best u25", "Target B"
    ))
    colors = np.asarray(
        ((0.2, 0.4, 0.8), (0.8, 0.4, 0.2)), dtype=np.float32
    )
    generic._save_cross_init_morphology_figure(
        morphology_path,
        problem,
        panels,
        colors,
    )
    assert sorted(path.name for path in tmp_path.glob("*.png")) == [
        "loss.png",
        "monitors.png",
        "morphology.png",
    ]
    assert all(path.stat().st_size > 0 for path in tmp_path.glob("*.png"))


def test_cross_init_morphology_uses_all_argmax_boundaries():
    shape = (1, 1, 4)
    eta = np.asarray(
        (
            (0.0, 0.1),
            (1.0, 0.0),
            (0.0, 1.0),
            (0.0, 0.0),
        ),
        dtype=np.float32,
    )
    result = {
        "eta": eta,
        "maximum_temperature": np.asarray(
            (1800.0, 1600.0, 1600.0, 1600.0), dtype=np.float32
        ),
    }
    problem = {
        "shape_zyx": shape,
        "xz_index": 0,
        "config": SimpleNamespace(
            nucleation=SimpleNamespace(liquidus_temperature=1700.0)
        ),
    }
    colors = np.asarray(
        ((0.2, 0.4, 0.8), (0.8, 0.4, 0.2)), dtype=np.float32
    )
    fields = generic._cross_init_morphology_fields(
        problem, result, colors
    )

    assert np.array_equal(fields["orientation_rgb"][0, 0], colors[1])
    assert np.array_equal(
        fields["orientation_rgb"][0, 1:], np.ones((3, 3))
    )
    expected_boundary = generic._boundary_rgba(
        generic.hard_orientation_boundary(
            np.asarray(((1, 0, 1, 0),)),
            np.asarray(((True, True, True, True),)),
        )
    )
    assert np.array_equal(fields["boundary_rgba"], expected_boundary)


def test_cross_init_forward_states_preserve_full_arrays(tmp_path):
    shape = (2, 1, 3)
    eta = np.arange(12, dtype=np.float32).reshape(6, 2)
    maximum_temperature = np.arange(6, dtype=np.float64)
    result = {
        "eta": eta,
        "maximum_temperature": maximum_temperature,
    }
    panels = (
        ("Initial A", (190.0, 700.0), result),
        ("Best u17", (350.0, 382.0), result),
        ("Target B", (310.0, 300.0), result),
    )
    problem = {
        "shape_zyx": shape,
        "xz_index": 0,
        "config": SimpleNamespace(
            spacing=(0.005, 0.005, 0.005),
            nucleation=SimpleNamespace(liquidus_temperature=1700.0),
        ),
    }
    path = tmp_path / "forward_states.npz"
    generic._save_cross_init_forward_states(
        path, problem, panels, np.ones((2, 3), dtype=np.float32)
    )

    with np.load(path, allow_pickle=False) as archive:
        assert archive["eta"].shape == (3, 6, 2)
        assert archive["eta"].dtype == eta.dtype
        assert archive["maximum_temperature"].shape == (3, 6)
        assert archive["maximum_temperature"].dtype == maximum_temperature.dtype
        assert archive["labels"].tolist() == [
            "Initial A", "Best u17", "Target B"
        ]
        assert archive["shape_zyx"].tolist() == list(shape)

    figure_path = tmp_path / "retained_forward_states.png"
    with mock.patch.object(
        generic,
        "make_hard_v2_forward",
        side_effect=AssertionError("offline rendering must not run a forward"),
    ):
        retained_renderer.render(path, figure_path)
    assert figure_path.stat().st_size > 0
