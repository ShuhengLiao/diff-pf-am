from math import prod
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.bank import CompactSphereBank
from src.pf.gaussian_nucleation.compact_sphere.config import (
    CompactSphereConfig,
    CompactSphereParameters,
)
from src.pf.gaussian_nucleation.config import GaussianModelConfig
from src.pf.tasks.probe_compact_sphere_zhang_trigger_ab import (
    VARIANT_A,
    VARIANT_B,
    liquidus_mushy_event_step,
    make_trigger_stepper,
)


class ZhangTriggerABTests(unittest.TestCase):
    shape = (17, 17, 17)
    cells = int(prod(shape))
    model = GaussianModelConfig(
        grid_shape=shape,
        spacing=(0.002, 0.002, 0.002),
        dt=2e-7,
        num_orientations=3,
        anisotropy_epsilon=0.0,
    )
    sphere = CompactSphereConfig(
        radius_um=5.0,
        interface_width_um=2.0,
        ac_substeps=1,
        site_chunk_size=2,
    )
    parameters = CompactSphereParameters(
        kinetic_scale=1.0,
        anisotropy_epsilon=0.0,
    )

    def setUp(self):
        center = int(np.ravel_multi_index((8, 8, 8), self.shape))
        self.bank = CompactSphereBank(
            site_linear_indices=jnp.asarray([center], dtype=jnp.int32),
            threshold_uniform=jnp.asarray([0.5], dtype=jnp.float64),
            orientations=jnp.asarray([1], dtype=jnp.int32),
            priority=jnp.asarray([0.0], dtype=jnp.float64),
            proposal_count=1,
            accepted_count=1,
            proposal_density_m3=0.0,
            reference_proposal_density_m3=0.0,
            effective_density_m3=0.0,
            minimum_center_spacing_um=0.0,
        )
        self.initial_eta = jnp.zeros(
            (self.cells, self.model.num_orientations), dtype=jnp.float64
        )

    def test_b_fires_and_immediately_implants_in_mushy_zone(self):
        previous = jnp.full((self.cells,), 1620.0, dtype=jnp.float64)
        armed_temperature = jnp.full(
            (self.cells,), 1620.0, dtype=jnp.float64
        )
        mushy_temperature = jnp.full(
            (self.cells,), 1595.0, dtype=jnp.float64
        )
        states = {}
        for variant in (VARIANT_A, VARIANT_B):
            initialize, step, _ = make_trigger_stepper(
                self.model, self.bank, self.sphere, variant
            )
            state = initialize(self.initial_eta, previous)
            state, _ = step(
                state, armed_temperature, self.parameters
            )
            states[variant], _ = step(
                state, mushy_temperature, self.parameters
            )
        self.assertFalse(bool(states[VARIANT_A].hard.fired[0]))
        self.assertTrue(bool(states[VARIANT_B].hard.fired[0]))
        self.assertEqual(float(jnp.max(states[VARIANT_A].eta)), 0.0)
        self.assertGreater(float(jnp.max(states[VARIANT_B].eta)), 0.0)

    def test_b_rejects_threshold_crossing_below_solidus(self):
        _, _, stencil = make_trigger_stepper(
            self.model, self.bank, self.sphere, VARIANT_B
        )
        initialize, _, _ = make_trigger_stepper(
            self.model, self.bank, self.sphere, VARIANT_B
        )
        initialized = initialize(
            self.initial_eta,
            jnp.full((self.cells,), 1620.0, dtype=jnp.float64),
        )
        hard = initialized.hard._replace(
            armed=stencil.site_valid,
            fired=jnp.zeros_like(stencil.site_valid),
            captured=jnp.zeros_like(stencil.site_valid),
        )
        soft = initialized.soft._replace(
            armed=stencil.site_valid.astype(jnp.float64)
        )
        _, _, diagnostic = liquidus_mushy_event_step(
            self.initial_eta,
            jnp.full((self.cells,), 1540.0, dtype=jnp.float64),
            jnp.full((self.cells,), 1520.0, dtype=jnp.float64),
            hard,
            soft,
            jnp.full((stencil.num_padded_sites,), 80.0),
            stencil,
            self.model,
            self.sphere,
        )
        self.assertFalse(bool(diagnostic.event_hard[0]))

    def test_b_soft_event_has_finite_temperature_jvp(self):
        initialize, _, stencil = make_trigger_stepper(
            self.model, self.bank, self.sphere, VARIANT_B
        )
        initialized = initialize(
            self.initial_eta,
            jnp.full((self.cells,), 1620.0, dtype=jnp.float64),
        )
        hard = initialized.hard._replace(armed=stencil.site_valid)
        soft = initialized.soft._replace(
            armed=stencil.site_valid.astype(jnp.float64)
        )

        def soft_event(temperature_value):
            _, _, diagnostic = liquidus_mushy_event_step(
                self.initial_eta,
                jnp.full((self.cells,), 1620.0, dtype=jnp.float64),
                jnp.full(
                    (self.cells,), temperature_value, dtype=jnp.float64
                ),
                hard,
                soft,
                jnp.full((stencil.num_padded_sites,), 12.0),
                stencil,
                self.model,
                self.sphere,
            )
            return diagnostic.event_soft[0]

        _, tangent = jax.jvp(
            soft_event,
            (jnp.asarray(1597.0, dtype=jnp.float64),),
            (jnp.asarray(1.0, dtype=jnp.float64),),
        )
        self.assertTrue(bool(jnp.isfinite(tangent)))
        self.assertGreater(abs(float(tangent)), 0.0)


if __name__ == "__main__":
    unittest.main()
