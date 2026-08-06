import unittest

import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.bank import CompactSphereBank
from src.pf.gaussian_nucleation.compact_sphere.config import (
    CompactSphereConfig,
    CompactSphereParameters,
)
from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    build_compact_sphere_stencil,
)
from src.pf.gaussian_nucleation.config import (
    GaussianMaterialConfig,
    GaussianModelConfig,
    GaussianNucleationConfig,
)
from src.pf.tasks.run_compact_sphere_delayed_embryo_probe import (
    DelayedEmbryoState,
    delayed_embryo_event_step,
    make_delayed_embryo_stepper,
)


def _fixture():
    model = GaussianModelConfig(
        grid_shape=(9, 9, 9),
        spacing=(0.002, 0.002, 0.002),
        dt=2e-7,
        num_orientations=3,
        material=GaussianMaterialConfig(melting_temperature=1533.0),
        nucleation=GaussianNucleationConfig(
            liquidus_temperature=1609.0,
            solidus_temperature=1533.0,
        ),
        anisotropy_epsilon=0.0,
    )
    sphere = CompactSphereConfig(
        radius_um=4.0,
        interface_width_um=2.0,
        ac_substeps=1,
    )
    center = np.ravel_multi_index((4, 4, 4), model.grid_shape)
    bank = CompactSphereBank(
        site_linear_indices=jnp.asarray([center], dtype=jnp.int32),
        threshold_uniform=jnp.asarray([0.5], dtype=jnp.float32),
        orientations=jnp.asarray([1], dtype=jnp.int32),
        priority=jnp.asarray([0.5], dtype=jnp.float32),
        proposal_count=1,
        accepted_count=1,
        proposal_density_m3=1.0,
        reference_proposal_density_m3=1.0,
        effective_density_m3=1.0,
        minimum_center_spacing_um=12.0,
    )
    stencil = build_compact_sphere_stencil(model, bank, sphere)
    return model, sphere, bank, stencil, center


class DelayedEmbryoTests(unittest.TestCase):
    def _classified(self, center_q):
        model, sphere, _, stencil, center = _fixture()
        cells = int(np.prod(model.grid_shape))
        eta = jnp.zeros((cells, 3), dtype=jnp.float32)
        eta = eta.at[center, 0].set(np.float32(np.sqrt(center_q)))
        false = jnp.zeros((stencil.num_padded_sites,), dtype=bool)
        true_first = false.at[0].set(True)
        state = DelayedEmbryoState(
            eta=eta,
            temperature_prev=jnp.full((cells,), 1540.0),
            armed=true_first,
            activated=true_first,
            implanted=false,
            captured=false,
            preempted=false,
        )
        result = delayed_embryo_event_step(
            eta,
            state.temperature_prev,
            jnp.full((cells,), 1530.0),
            state,
            jnp.zeros((stencil.num_padded_sites,), dtype=jnp.float32),
            stencil,
            model,
            sphere,
        )
        return tuple(bool(np.asarray(values)[0]) for values in result[2:5])

    def test_crossing_outcomes_are_mutually_exclusive(self):
        self.assertEqual(self._classified(0.05), (True, False, False))
        self.assertEqual(self._classified(0.20), (False, False, True))
        self.assertEqual(self._classified(0.60), (False, True, False))

    def test_capture_waits_for_the_solidus_crossing(self):
        model, sphere, _, stencil, center = _fixture()
        cells = int(np.prod(model.grid_shape))
        eta = jnp.zeros((cells, 3), dtype=jnp.float32)
        eta = eta.at[center, 0].set(np.float32(np.sqrt(0.60)))
        false = jnp.zeros((stencil.num_padded_sites,), dtype=bool)
        true_first = false.at[0].set(True)
        state = DelayedEmbryoState(
            eta=eta,
            temperature_prev=jnp.full((cells,), 1550.0),
            armed=true_first,
            activated=true_first,
            implanted=false,
            captured=false,
            preempted=false,
        )
        result = delayed_embryo_event_step(
            eta,
            state.temperature_prev,
            jnp.full((cells,), 1540.0),
            state,
            jnp.zeros((stencil.num_padded_sites,), dtype=jnp.float32),
            stencil,
            model,
            sphere,
        )
        self.assertFalse(bool(np.asarray(result[3])[0]))

    def test_partial_support_is_not_overwritten(self):
        model, sphere, bank, stencil, center = _fixture()
        initialize, step, _ = make_delayed_embryo_stepper(model, bank, sphere)
        cells = int(np.prod(model.grid_shape))
        eta = jnp.zeros((cells, 3), dtype=jnp.float32)
        blocked = int(np.asarray(stencil.target_cell_indices[0])[0])
        if blocked == center:
            blocked = int(np.asarray(stencil.target_cell_indices[0])[1])
        eta = eta.at[blocked, 0].set(1.0)
        state = initialize(eta, jnp.full((cells,), 1540.0))
        state = state._replace(
            armed=state.armed.at[0].set(True),
            activated=state.activated.at[0].set(True),
        )
        parameters = CompactSphereParameters(
            kinetic_scale=0.0, anisotropy_epsilon=0.0
        )
        next_state, diagnostics = step(
            state, jnp.full((cells,), 1530.0), parameters
        )
        self.assertTrue(bool(np.asarray(diagnostics.implanted_now)[0]))
        self.assertEqual(float(np.asarray(next_state.eta)[blocked, 0]), 1.0)
        self.assertEqual(float(np.asarray(next_state.eta)[blocked, 1]), 0.0)


if __name__ == "__main__":
    unittest.main()
