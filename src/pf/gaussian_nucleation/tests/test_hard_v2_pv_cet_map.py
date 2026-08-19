"""Focused rendering and endpoint tests for the hard-V2 P-v map."""
import jax.numpy as jnp
import numpy as np

from src.pf.calibration import boundary as boundary_ops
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
