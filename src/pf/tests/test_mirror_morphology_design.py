"""Focused controller, synthetic-observation, and Adam archive contracts."""
import json

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
import torch

from src.pf.tasks.stochastic_gradient import mirror_morphology_2um as mirror
from src.pf.tasks.stochastic_gradient import run_mirror_morphology_design_2um as run
from src.pf.tasks.stochastic_gradient.build_mirror_morphology_target_2um import construct_target
from src.pf.tasks.stochastic_gradient.analyze_mirror_morphology_design_2um import validate_run


def test_source_projection_retains_full_native_xz(tmp_path):
    from src.pf.tasks.stochastic_gradient.analyze_mirror_morphology_design_2um import small_morphology
    dominant = np.arange(50 * 260).reshape(50, 260) % 2
    melted = dominant == 1
    colors = np.eye(3, dtype=np.float32)[:2]
    fields = dict(schema_version=np.asarray(1), state_role=np.asarray("source_projection"),
                  dominant_xz=dominant, melted_xz=melted, colors=colors,
                  source_archive=np.asarray("retained on original host"))
    np.savez_compressed(tmp_path / "source_projection.npz", **fields)
    restored = small_morphology(tmp_path / "source.npz")
    for key in ("dominant_xz", "melted_xz", "colors"):
        np.testing.assert_array_equal(restored[key], fields[key])
    fields["dominant_xz"] = dominant[:, 4:253]
    np.savez_compressed(tmp_path / "source_projection.npz", **fields)
    with pytest.raises(ValueError, match="full-XZ"):
        small_morphology(tmp_path / "source.npz")


@pytest.mark.parametrize("num_coefficients", [12, 100])
def test_power_mapping_and_image_chain_scale(num_coefficients):
    basis = mirror.basis_data(num_coefficients)["basis_matrix"]
    for q, expected in ((np.zeros(num_coefficients, np.float32), 0.), (np.ones(num_coefficients, np.float32), 800.), (mirror.initial_q(num_coefficients), 150.)):
        actual = np.asarray(mirror.power_from_q(basis, jnp.asarray(q)))
        assert actual.shape == (134,) and actual.dtype == np.float32
        np.testing.assert_allclose(actual, expected, rtol=0, atol=mirror.POWER_ATOL_W)
    jacobian = jax.jacrev(lambda q: mirror.power_from_q(basis, q))(jnp.asarray(mirror.initial_q(num_coefficients)))
    np.testing.assert_allclose(jacobian, 800. * basis, rtol=1.e-6, atol=1.e-6)


def test_mirror_is_after_roi_and_preserves_vertical_direction(tmp_path):
    rng = np.random.default_rng(5)
    eta_xz = rng.random((50, 260, 3), dtype=np.float32)
    maximum = (1600 + np.arange(50, dtype=np.float32)[:, None] * 2 + np.arange(260, dtype=np.float32)[None, :])
    source = dict(eta_xz=eta_xz, dominant_xz=eta_xz.argmax(-1), maximum_temperature_xz=maximum,
                  colors=np.eye(3, dtype=np.float32), spacing_mm=np.asarray([.002] * 3, np.float64),
                  liquidus_temperature=np.asarray(1723., np.float64))
    target = construct_target(source, dict(archive="retained-source.npz"))
    expected_source = mirror.boundary_from_eta_xz(eta_xz)
    np.testing.assert_array_equal(target["boundary"], expected_source[:, ::-1])
    np.testing.assert_array_equal(mirror.flip_x(target["boundary"]), target["source_boundary"])
    np.testing.assert_array_equal(target["maximum_temperature_roi"], maximum[:, 4:253][:, ::-1])
    full_first = mirror.boundary_from_eta_xz(mirror.flip_x(eta_xz))
    assert not np.allclose(target["boundary"], full_first)
    run.base._atomic_savez(tmp_path / "target.npz", **target)
    restored = mirror.read(tmp_path / "target.npz")
    mirror.validate_target(restored)
    for key, value in target.items():
        assert restored[key].dtype == value.dtype
        np.testing.assert_array_equal(restored[key], value)
    invalid = dict(restored, q=np.zeros(12, np.float32))
    with pytest.raises(ValueError, match="fictional"):
        mirror.validate_target(invalid)


def test_u0_scales_detached_and_never_updated(tmp_path):
    visual = object.__new__(run.InitialNormalizedLoss)
    visual.torch, visual.scales, visual.metadata = torch, None, {}
    visual.normalization_path = tmp_path / "normalization.json"
    visual.names = ("wd_raw", "wd_normalized", "density_raw", "density_normalized",
                    "density_5px", "density_15px", "density_31px")
    def raw_terms(x):
        wd, density = x.square().mean(), (x + 1).square().mean()
        return wd, density, (density, density, density)
    visual.raw_terms = raw_terms
    x = torch.full((1, 2, 2), 2., requires_grad=True)
    total, _ = visual.evaluate_torch(x)
    assert float(total.detach()) == 2.
    expected_gradient = (2 * 2 / 4 + 2 * 3 / 9) / 4
    np.testing.assert_allclose(torch.autograd.grad(total, x)[0], expected_gradient, rtol=1.e-6)
    original = dict(visual.scales)
    other, _ = visual.evaluate_torch(torch.full((1, 2, 2), 4.))
    assert visual.scales == original == dict(wd0=4., density0=9.)
    assert float(other) == pytest.approx(16 / 4 + 25 / 9)
    bridge = visual.make_jax_loss()
    value, gradient = jax.jit(jax.value_and_grad(lambda b: bridge(b)[0]))(jnp.full((1, 2, 2), 2., jnp.float32))
    np.testing.assert_allclose(value, 2., rtol=1.e-6)
    np.testing.assert_allclose(gradient, expected_gradient, rtol=1.e-6)
    assert json.loads(visual.normalization_path.read_text())["scales"] == original


def test_clip_keeps_moments_and_checkpoint_continues_same_adam(tmp_path):
    optimizer = optax.adam(run.LEARNING_RATE, **run.ADAM)
    q = jnp.asarray([.01, .99] * 6, jnp.float32)
    g = jnp.asarray([1., -1.] * 6, jnp.float32)
    raw, state = optimizer.update(g, optimizer.init(q), q)
    next_q = jnp.clip(q + raw, 0., 1.)
    arrays, row = run.update_record(0, np.asarray(q), np.asarray(g), np.asarray(raw), np.asarray(next_q), state[0])
    assert row["clipped_low_count"] == row["clipped_high_count"] == 6
    assert np.count_nonzero(arrays["adam_mu"]) == 12
    checkpoint = tmp_path / "latest.npz"
    run.save_checkpoint(checkpoint, next_q, state, 1, 2., dict(controller=dict(power_scale_W=800.)))
    saved = mirror.read(checkpoint)
    assert float(saved["power_scale_W"]) == 800.
    np.testing.assert_array_equal(saved["c_equivalent_W"], np.asarray(next_q) * 800.)
    for key, value in (("q", next_q), ("adam_mu", state[0].mu), ("adam_nu", state[0].nu), ("adam_count", state[0].count)):
        assert saved[key].dtype == np.asarray(value).dtype
    restored = (state[0]._replace(count=jnp.asarray(saved["adam_count"]), mu=jnp.asarray(saved["adam_mu"]),
                                 nu=jnp.asarray(saved["adam_nu"])), *state[1:])
    expected, expected_state = optimizer.update(-g, state, next_q)
    actual, actual_state = optimizer.update(-g, restored, jnp.asarray(saved["q"]))
    np.testing.assert_array_equal(expected, actual)
    for a, b in zip(jax.tree_util.tree_leaves(expected_state), jax.tree_util.tree_leaves(actual_state), strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("num_coefficients", [12, 100])
def test_fifty_updates_and_terminal_archive_audit(tmp_path, num_coefficients):
    for folder in ("reports", "numpy/morphology", "checkpoints"):
        (tmp_path / folder).mkdir(parents=True)
    controls = mirror.basis_data(num_coefficients)
    run.base._atomic_savez(tmp_path / "numpy/controller.npz", **controls, power_scale_W=np.asarray(800., np.float32))
    optimizer = optax.adam(run.LEARNING_RATE, **run.ADAM)
    q = jnp.asarray(mirror.initial_q(num_coefficients))
    state = optimizer.init(q)
    rows = []
    for u in range(51):
        saved = dict(update=np.asarray(u, np.int32), q=np.asarray(q), power_W=np.asarray(mirror.power_from_q(controls["basis_matrix"], q)),
                     power_scale_W=np.asarray(800., np.float32), adam_count=np.asarray(state[0].count),
                     adam_mu=np.asarray(state[0].mu), adam_nu=np.asarray(state[0].nu), gradient_evaluated=np.asarray(u < 50))
        if u < 50:
            gradient = jnp.asarray(np.sin(np.arange(num_coefficients) + u), jnp.float32)
            saved["gradient_q"] = np.asarray(gradient)
        run.base._atomic_savez(tmp_path / f"numpy/u{u:02d}.npz", **saved)
        if u in mirror.MILESTONES:
            run.base._atomic_savez(tmp_path / f"numpy/morphology/u{u:02d}.npz", **saved,
                                   eta=np.zeros((1, 1), np.float32), maximum_temperature=np.zeros(1, np.float32))
        rows.append(dict(update=u))
        if u == 50:
            run.save_checkpoint(tmp_path / "checkpoints/latest.npz", q, state, u, 1., {})
            break
        raw, state = optimizer.update(gradient, state, q)
        next_q = jnp.clip(q + raw, 0., 1.)
        arrays, _ = run.update_record(u, np.asarray(q), np.asarray(gradient), np.asarray(raw), np.asarray(next_q), state[0])
        run.base._atomic_savez(tmp_path / f"numpy/update_{u:02d}.npz", **arrays)
        q = next_q
    run.base._atomic_csv(tmp_path / "reports/states.csv", rows, ("update",))
    states, _, _ = validate_run(tmp_path, complete=True)
    assert len(states) == 51 and "gradient_q" not in states[-1]
    invalid = dict(states[-1], gradient_q=np.zeros(num_coefficients, np.float32))
    run.base._atomic_savez(tmp_path / "numpy/u50.npz", **invalid)
    with pytest.raises(RuntimeError, match="terminal gradient"):
        validate_run(tmp_path, complete=True)


def test_evaluation_has_no_target_power_and_melt_is_evaluation_only():
    target = dict(boundary=np.zeros((101, 499), np.float32), melt_mask_roi=np.ones((50, 249), bool),
                  liquidus_temperature=np.asarray(1723.))
    actual = mirror.independent_metrics(target["boundary"], np.full((50, 260), 1800., np.float32), target)
    assert actual == dict(boundary_mse=0., mirror_melt_iou=1., mirror_melt_dice=1.)
    no_melt = mirror.independent_metrics(target["boundary"], np.zeros((50, 260), np.float32), {"boundary": target["boundary"]})
    assert no_melt["mirror_melt_iou"] is None and no_melt["mirror_melt_dice"] is None


def test_hard_outline_keeps_outside_melt_edges():
    ids = np.asarray([[0, 1], [0, 1]])
    rgb, rgba = mirror.morphology_fields(ids, np.zeros((2, 2), bool), np.eye(2, 3))
    assert np.all(rgb == 1.)
    assert np.count_nonzero(rgba[..., 3]) > 0
