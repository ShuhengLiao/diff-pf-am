"""Focused rendering and endpoint tests for the hard-V2 P-v map."""
import jax.numpy as jnp
import numpy as np

from src.pf.calibration import boundary as boundary_ops
from src.pf.tasks.stochastic_gradient.run_hard_v2_pv_cet_map_2um import (
    EXPECTED_BANK_SHA256,
    build_2um_problem,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_pv_cet_map_5um import (
    endpoint_eligible,
    hard_orientation_boundary,
)


def test_boundary_contains_real_interface_but_not_solid_mask_edge():
    ids = jnp.asarray(
        (
            (0, 1, 2),
            (0, 1, 2),
        ),
        dtype=jnp.int32,
    )
    solid = jnp.asarray(
        (
            (True, True, False),
            (True, True, False),
        )
    )
    rendered = hard_orientation_boundary(ids, solid)
    expected = boundary_ops.render_boundary_edges(
        jnp.asarray(((1.0, 0.0), (1.0, 0.0)), dtype=jnp.float32),
        jnp.zeros((1, 3), dtype=jnp.float32),
        renderer=boundary_ops.EDGE_CENTERED_RENDERER,
    )
    np.testing.assert_array_equal(np.asarray(rendered), np.asarray(expected))
    assert np.count_nonzero(np.asarray(rendered)) > 0


def test_boundary_rejects_crop_or_shape_mismatch():
    with np.testing.assert_raises_regex(ValueError, "share one 2D shape"):
        hard_orientation_boundary(
            jnp.zeros((2, 2), dtype=jnp.int32),
            jnp.ones((2, 3), dtype=bool),
        )


def test_through_thickness_case_cannot_be_endpoint():
    valid = {
        "software_valid": True,
        "melted_cell_count": 10,
        "through_thickness": False,
    }
    assert endpoint_eligible(valid)
    assert not endpoint_eligible({**valid, "through_thickness": True})
    assert not endpoint_eligible({**valid, "software_valid": False})
    assert not endpoint_eligible({**valid, "melted_cell_count": 0})


def test_2um_problem_uses_native_grid_and_frozen_8_over_4_K_threshold():
    problem = build_2um_problem()
    assert tuple(problem["shape_zyx"]) == (50, 100, 260)
    np.testing.assert_allclose(
        tuple(1000.0 * float(value) for value in problem["config"].spacing),
        (2.0, 2.0, 2.0),
    )
    assert problem["xz_index"] == 50
    assert int(problem["bank"].accepted_count) == 4155
    assert problem["bank_sha256"] == EXPECTED_BANK_SHA256
    assert float(problem["parameters"].mean_undercooling_K) == 8.0
    assert float(problem["parameters"].std_undercooling_K) == 4.0
