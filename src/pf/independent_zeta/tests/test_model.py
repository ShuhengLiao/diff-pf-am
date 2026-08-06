import unittest

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.allen_cahn import make_allen_cahn_rhs
from src.pf.gaussian_nucleation.compact_sphere.config import (
    CompactSphereConfig,
    CompactSphereParameters,
    compact_sphere_interface_parameters,
)
from src.pf.gaussian_nucleation.config import (
    GaussianMaterialConfig,
    GaussianModelConfig,
    GaussianNucleationConfig,
)
from src.pf.independent_zeta.model import (
    IndependentZetaParameters,
    algebraic_phase,
    coupled_free_energy,
    isotropic_eta_rhs_components,
    make_independent_zeta_integrator,
    make_isotropic_eta_rhs,
    make_orientation_anisotropic_eta_rhs,
    stable_lp_upper_bound,
    zeta_rhs,
)


def _config(center=1533.0):
    return GaussianModelConfig(
        grid_shape=(5, 4, 3),
        spacing=(0.002, 0.002, 0.002),
        dt=2e-7,
        num_orientations=3,
        material=GaussianMaterialConfig(melting_temperature=center),
        nucleation=GaussianNucleationConfig(),
        anisotropy_epsilon=0.0,
    )


class IndependentZetaTests(unittest.TestCase):
    def setUp(self):
        self.model = _config()
        m_p, kappa_p = compact_sphere_interface_parameters(4.0)
        self.zeta_parameters = IndependentZetaParameters(
            m_p=m_p,
            kappa_p=kappa_p,
            L_p=1.0e8,
        )
        self.parameters = CompactSphereParameters(
            m_g=m_p,
            kappa_g=kappa_p,
            kinetic_scale=4.0,
            anisotropy_epsilon=0.0,
        )

    def test_algebraic_eta_rhs_matches_current_isotropic_rhs(self):
        cells = int(np.prod(self.model.grid_shape))
        eta = jax.nn.softmax(
            jnp.linspace(-2.0, 2.0, cells * 3).reshape((cells, 3)), axis=1
        )
        temperature = jnp.linspace(1480.0, 1600.0, cells)
        phase = algebraic_phase(temperature, 1533.0)
        expected = make_allen_cahn_rhs(self.model)(
            eta, temperature, self.parameters
        )
        actual = make_isotropic_eta_rhs(self.model)(
            eta, temperature, phase, self.parameters
        )
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)

    def test_eta_rhs_components_sum_to_isotropic_rhs(self):
        cells = int(np.prod(self.model.grid_shape))
        eta = jax.nn.softmax(
            jnp.linspace(-2.0, 2.0, cells * 3).reshape((cells, 3)), axis=1
        )
        temperature = jnp.linspace(1480.0, 1600.0, cells)
        phase = algebraic_phase(temperature, 1533.0)
        components = isotropic_eta_rhs_components(
            eta, temperature, phase, self.model, self.parameters
        )
        actual = sum(components)
        expected = make_isotropic_eta_rhs(self.model)(
            eta, temperature, phase, self.parameters
        )
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)

    def test_1609_algebraic_eta_rhs_matches_recentered_reference(self):
        model = _config(center=1609.0)
        cells = int(np.prod(model.grid_shape))
        eta = jax.nn.softmax(
            jnp.linspace(-2.0, 2.0, cells * 3).reshape((cells, 3)), axis=1
        )
        temperature = jnp.linspace(1530.0, 1660.0, cells)
        phase = algebraic_phase(temperature, 1609.0)
        expected = make_allen_cahn_rhs(model)(eta, temperature, self.parameters)
        actual = make_isotropic_eta_rhs(model)(
            eta, temperature, phase, self.parameters
        )
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)

    def test_orientation_anisotropic_eta_rhs_matches_current_rhs(self):
        model = self.model._replace(anisotropy_epsilon=1.0)
        parameters = self.parameters._replace(anisotropy_epsilon=1.0)
        cells = int(np.prod(model.grid_shape))
        eta = jax.nn.softmax(
            jnp.linspace(-2.0, 2.0, cells * 3).reshape((cells, 3)), axis=1
        )
        temperature = jnp.linspace(1480.0, 1600.0, cells)
        phase = algebraic_phase(temperature, 1533.0)
        expected = make_allen_cahn_rhs(model)(eta, temperature, parameters)
        actual = make_orientation_anisotropic_eta_rhs(model)(
            eta, temperature, phase, parameters
        )
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)

    def test_zeta_local_rhs_is_negative_energy_gradient(self):
        cells = int(np.prod(self.model.grid_shape))
        zeta = jnp.linspace(0.1, 0.9, cells)
        eta = jax.nn.softmax(
            jnp.linspace(-1.0, 1.0, cells * 3).reshape((cells, 3)), axis=1
        )
        temperature = jnp.linspace(1500.0, 1580.0, cells)
        no_gradient = self.zeta_parameters._replace(kappa_p=0.0, L_p=1.0)

        def energy(values):
            return coupled_free_energy(
                values,
                eta,
                temperature,
                self.model,
                self.parameters,
                no_gradient,
                1533.0,
            )

        expected = -jax.grad(energy)(zeta)
        actual = zeta_rhs(
            zeta,
            eta,
            temperature,
            self.model,
            self.parameters,
            no_gradient,
            1533.0,
        )
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)

    def test_yang_beta_local_rhs_is_negative_energy_gradient(self):
        cells = int(np.prod(self.model.grid_shape))
        zeta = jnp.linspace(0.1, 0.9, cells)
        eta = jax.nn.softmax(
            jnp.linspace(-1.0, 1.0, cells * 3).reshape((cells, 3)), axis=1
        )
        temperature = jnp.linspace(1570.0, 1640.0, cells)
        parameters = self.zeta_parameters._replace(
            m_p=0.5 * self.parameters.m_g,
            kappa_p=0.0,
            L_p=1.0,
        )

        def energy(values):
            return coupled_free_energy(
                values,
                eta,
                temperature,
                self.model,
                self.parameters,
                parameters,
                1609.0,
                phase_beta=21.0,
            )

        expected = -jax.grad(energy)(zeta)
        actual = zeta_rhs(
            zeta,
            eta,
            temperature,
            self.model,
            self.parameters,
            parameters,
            1609.0,
            phase_beta=21.0,
        )
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)

    def test_dynamic_integrator_is_finite_below_stability_bound(self):
        sphere = CompactSphereConfig(ac_substeps=4)
        upper = stable_lp_upper_bound(
            self.model,
            sphere,
            self.zeta_parameters.m_p,
            self.zeta_parameters.kappa_p,
            self.parameters.m_g,
        )
        self.assertGreater(upper, 0.0)
        zeta_parameters = self.zeta_parameters._replace(L_p=0.5 * upper)
        cells = int(np.prod(self.model.grid_shape))
        eta = jnp.zeros((cells, 3), dtype=jnp.float32).at[:, 0].set(1.0)
        previous = jnp.full((cells,), 1610.0, dtype=jnp.float32)
        current = jnp.full((cells,), 1590.0, dtype=jnp.float32)
        zeta = algebraic_phase(previous, 1533.0)
        integrate = make_independent_zeta_integrator(
            self.model, sphere, 1533.0, dynamic=True
        )
        eta_next, zeta_next = integrate(
            eta,
            zeta,
            previous,
            current,
            self.parameters,
            zeta_parameters,
        )
        self.assertTrue(np.all(np.isfinite(np.asarray(eta_next))))
        self.assertTrue(np.all(np.isfinite(np.asarray(zeta_next))))


if __name__ == "__main__":
    unittest.main()
