import ast
from math import prod
from pathlib import Path
from types import SimpleNamespace
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.allen_cahn import make_allen_cahn_rhs
from src.pf.gaussian_nucleation.compact_sphere.bank import (
    CompactSphereBank,
    build_compact_sphere_bank,
    minimum_center_spacing_um,
)
from src.pf.gaussian_nucleation.compact_sphere.ambbench_case0 import (
    compact_sphere_case0_config,
)
from src.pf.gaussian_nucleation.compact_sphere.config import (
    CompactSphereConfig,
    CompactSphereParameters,
    REFERENCE_KAPPA_G,
    REFERENCE_M_G,
    compact_sphere_interface_parameters,
)
from src.pf.gaussian_nucleation.compact_sphere.implantation import (
    apply_compact_spheres,
)
from src.pf.gaussian_nucleation.compact_sphere.integrator import (
    make_subcycled_ac_integrator,
)
from src.pf.gaussian_nucleation.compact_sphere.solver import (
    make_compact_sphere_stepper,
)
from src.pf.gaussian_nucleation.compact_sphere.state import (
    CompactSphereHardState,
    CompactSphereSoftState,
)
from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    build_compact_sphere_stencil,
)
from src.pf.gaussian_nucleation.compact_sphere.threshold import (
    compact_sphere_event_step,
    initialize_lifecycle,
    truncated_gaussian_undercooling,
)
from src.pf.gaussian_nucleation.compact_sphere.thermal import (
    make_gauss_legendre_temperature,
)
from src.pf.gaussian_nucleation.config import GaussianModelConfig
from src.pf.tasks.run_compact_sphere_stage_d import (
    _descendant_mask,
    _full_support_candidates,
    _support_maxima_at_same_time,
)
from src.pf.tasks.run_compact_sphere_radius_threshold_probe import (
    _stage_b_candidates,
)
from src.pf.tasks.run_compact_sphere_stage_c_indicator_sweep import (
    solid_phase_indicator,
)
from src.pf.tasks.run_compact_sphere_stage_e import (
    _equiaxed_mask,
    _first_batch_liquid_fraction,
)
from src.pf.tasks.run_compact_sphere_cet_domain_threshold_sweep import (
    cet_topology_metrics,
)


class CompactSphereTests(unittest.TestCase):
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
        ac_substeps=4,
        site_chunk_size=2,
    )
    parameters = CompactSphereParameters(
        kinetic_scale=1.0,
        anisotropy_epsilon=0.0,
    )

    def index(self, z, y, x):
        return int(np.ravel_multi_index((z, y, x), self.shape))

    def test_interface_parameters_preserve_reference_energy_scale(self):
        m_g, kappa_g = compact_sphere_interface_parameters(4.0)
        np.testing.assert_allclose(m_g, 2.0383817110639508e-4, rtol=1e-15)
        np.testing.assert_allclose(kappa_g, 3.261410737702321e-9, rtol=1e-15)
        np.testing.assert_allclose(
            m_g * kappa_g,
            REFERENCE_M_G * REFERENCE_KAPPA_G,
            rtol=1e-15,
        )
        with self.assertRaises(ValueError):
            compact_sphere_interface_parameters(0.0)

    def test_rectangular_case0_config_preserves_two_micron_spacing(self):
        config = compact_sphere_case0_config(
            domain_length_mm=0.4,
            domain_width_mm=0.2,
            domain_height_mm=0.2,
            nx=200,
            ny=100,
            nz=100,
        )
        self.assertEqual(config.grid_shape, (100, 100, 200))
        np.testing.assert_allclose(config.spacing, (0.002, 0.002, 0.002))

    def test_cet_topology_gate_requires_sustained_transverse_blocking(self):
        shape = (10, 10, 8)
        track = np.zeros(shape, dtype=bool)
        equiaxed = np.zeros(shape, dtype=bool)
        columnar = np.zeros(shape, dtype=bool)
        track[:, :, 2:5] = True
        equiaxed[5:, :, 2:5] = True
        columnar[:5, :, 2:5] = True
        summary, rows = cet_topology_metrics(
            equiaxed,
            columnar,
            track,
            spacing_zyx_um=(2.0, 2.0, 2.0),
            min_band_um=6.0,
        )
        self.assertTrue(summary["pass"])
        self.assertEqual(summary["maximum_passing_band_um"], 6.0)
        self.assertEqual(sum(row["section_pass"] for row in rows), 3)
        summary_short, _ = cet_topology_metrics(
            equiaxed,
            columnar,
            track,
            spacing_zyx_um=(2.0, 2.0, 2.0),
            min_band_um=8.0,
        )
        self.assertFalse(summary_short["pass"])

    def test_gauss_legendre_temperature_is_converged_and_differentiable(self):
        centroid = np.asarray(((0.009, 0.099, 0.191),))

        def build(order):
            return make_gauss_legendre_temperature(
                centroid,
                285.0,
                960.0,
                alpha=3.2,
                rho=8.19e-6,
                cp=435.0,
                total_time=1.5e-3,
                t_off=1.5e-3,
                dt=2e-7,
                z_surface=0.2,
                quadrature_order=order,
            )

        model32 = build(32)
        model128 = build(128)
        parameters = (0.5125790, 0.2331401, 0.7133917)
        times = jnp.asarray((5399.0, 5400.0)) * 2e-7
        values32 = jax.vmap(lambda time: model32(time, *parameters)[0, 0])(
            times
        )
        values128 = jax.vmap(
            lambda time: model128(time, *parameters)[0, 0]
        )(times)
        tolerance = 1e-7 if jax.config.x64_enabled else 5e-3
        np.testing.assert_allclose(
            values32, values128, rtol=0.0, atol=tolerance
        )
        self.assertLess(abs(float(values32[1] - values32[0])), 1.0)
        efficiency_gradient = jax.grad(
            lambda efficiency: model32(
                times[0], efficiency, parameters[1], parameters[2]
            )[0, 0]
        )(parameters[0])
        self.assertTrue(bool(jnp.isfinite(efficiency_gradient)))
        self.assertGreater(abs(float(efficiency_gradient)), 0.0)

    def test_solid_phase_indicator_preserves_diffuse_grain_boundaries(self):
        states = jnp.asarray(
            (
                (0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0),
                (0.5, 0.5, 0.0),
                (0.8, 0.8, 0.0),
            ),
            dtype=jnp.float64,
        )
        np.testing.assert_allclose(
            solid_phase_indicator(states),
            np.asarray((0.0, 1.0, 1.0, 1.0)),
            rtol=0.0,
            atol=0.0,
        )
        np.testing.assert_allclose(
            solid_phase_indicator(np.asarray(states), np),
            np.asarray((0.0, 1.0, 1.0, 1.0)),
            rtol=0.0,
            atol=0.0,
        )

    def test_stage_d_descendants_use_phi_instead_of_q(self):
        eta = np.zeros((8, 2), dtype=np.float64)
        eta[0] = (0.495, 0.495)
        support = np.zeros((8,), dtype=bool)
        support[0] = True
        descendant, q, phi, dominant = _descendant_mask(
            eta, support, orientation=0, shape=(2, 2, 2)
        )
        self.assertLess(q[0, 0, 0], 0.5)
        self.assertEqual(phi[0, 0, 0], 0.99)
        self.assertEqual(dominant[0, 0, 0], 0)
        self.assertTrue(descendant[0, 0, 0])

    def test_stage_e_equiaxed_mask_uses_phi_instead_of_q(self):
        eta = np.zeros((8, 2), dtype=np.float64)
        eta[0] = (0.5, 0.49)
        control = np.zeros_like(eta)
        stencil = SimpleNamespace(
            target_cell_indices=np.asarray(((0,),), dtype=np.int32),
            target_valid=np.asarray(((True,),)),
            orientations=np.asarray((0,), dtype=np.int32),
        )
        equiaxed, q, phi, dominant = _equiaxed_mask(
            eta,
            control,
            fired=np.asarray((True,)),
            stencil=stencil,
            shape=(2, 2, 2),
        )
        self.assertLess(q[0, 0, 0], 0.5)
        self.assertEqual(phi[0, 0, 0], 0.99)
        self.assertEqual(dominant[0, 0, 0], 0)
        self.assertTrue(equiaxed[0, 0, 0])

    def test_first_batch_fraction_uses_writable_undercool_liquid(self):
        eta = jnp.zeros((4, 2), dtype=jnp.float32)
        eta = eta.at[3, 0].set(1.0)
        fraction = _first_batch_liquid_fraction(
            new_events=jnp.asarray(1.0, dtype=jnp.float32),
            support_cells=jnp.asarray(2, dtype=jnp.int32),
            eta_before_event=eta,
            ever_liquid=jnp.ones((4,), dtype=bool),
            q_write_max=0.1,
        )
        np.testing.assert_allclose(fraction, 2.0 / 3.0)

    def test_same_time_support_maximum_rejects_boundary_and_solid_support(self):
        center = self.index(8, 8, 8)
        q = jnp.zeros((self.cells,), dtype=jnp.float32)
        q = q.at[self.index(8, 8, 9)].set(0.25)
        offsets = np.asarray(
            ((0, 0, 0), (0, 0, 1)), dtype=np.int32
        )
        maxima = _support_maxima_at_same_time(
            q,
            np.asarray((center, self.index(0, 0, 16))),
            self.shape,
            offsets,
            batch_size=1,
        )
        np.testing.assert_allclose(maxima[0], 0.25)
        self.assertTrue(np.isinf(maxima[1]))

    def test_radius_threshold_probe_requires_both_stage_b_grids(self):
        rows = []
        for radius, undercooling, survival in (
            (8.0, 8.0, (True, True)),
            (10.0, 4.0, (True, False)),
            (14.0, 4.0, (True, True)),
        ):
            for spacing, survived in zip((1.0, 2.0), survival):
                rows.append(
                    {
                        "spacing_um": str(spacing),
                        "interface_width_um": "4.0",
                        "radius_um": str(radius),
                        "undercooling_K": str(undercooling),
                        "survived": str(survived),
                    }
                )
        self.assertEqual(
            _stage_b_candidates(
                rows,
                interface_width_um=4.0,
                radii_um=(8.0, 10.0, 14.0),
                undercoolings_K=(4.0, 8.0),
            ),
            [(14.0, 4.0), (8.0, 8.0)],
        )

    def manual_bank(self, sites, orientations, uniforms=None):
        sites = np.asarray(sites, dtype=np.int32)
        if uniforms is None:
            uniforms = np.full((sites.size,), 0.5)
        return CompactSphereBank(
            site_linear_indices=jnp.asarray(sites),
            threshold_uniform=jnp.asarray(uniforms, dtype=jnp.float64),
            orientations=jnp.asarray(orientations, dtype=jnp.int32),
            priority=jnp.arange(sites.size, dtype=jnp.float64),
            proposal_count=int(sites.size),
            accepted_count=int(sites.size),
            proposal_density_m3=1.0,
            reference_proposal_density_m3=1.0,
            effective_density_m3=1.0,
            minimum_center_spacing_um=minimum_center_spacing_um(
                self.model, self.sphere
            ),
        )

    def test_bank_is_nested_boundary_safe_and_non_overlapping(self):
        initial = np.arange(self.cells, dtype=np.int32) % 3
        low = build_compact_sphere_bank(
            self.model,
            self.sphere,
            initial,
            2e16,
            seed=4,
            reference_proposal_density_m3=1e30,
            dtype=jnp.float64,
        )
        high = build_compact_sphere_bank(
            self.model,
            self.sphere,
            initial,
            1e30,
            seed=4,
            reference_proposal_density_m3=1e30,
            dtype=jnp.float64,
        )
        low_sites = np.asarray(low.site_linear_indices)
        high_sites = np.asarray(high.site_linear_indices)
        self.assertTrue(set(low_sites).issubset(set(high_sites)))
        self.assertTrue(
            np.all(np.asarray(low.orientations) != initial[low_sites])
        )
        coordinates = np.stack(
            np.unravel_index(high_sites, self.shape), axis=1
        ).astype(float) * 2.0
        if coordinates.shape[0] > 1:
            distances = np.sqrt(
                np.sum(
                    (coordinates[:, None] - coordinates[None, :]) ** 2,
                    axis=-1,
                )
            )
            distances += np.eye(distances.shape[0]) * 1e9
            self.assertGreaterEqual(
                float(np.min(distances)),
                minimum_center_spacing_um(self.model, self.sphere),
            )
        build_compact_sphere_stencil(
            self.model, high, self.sphere, dtype=jnp.float64
        )

    def test_stage_d_full_support_filter_checks_every_stencil_cell(self):
        shape = (5, 5, 5)
        q_at_crossing = np.full((int(prod(shape)),), 0.02)
        left = int(np.ravel_multi_index((2, 2, 1), shape))
        right = int(np.ravel_multi_index((2, 2, 2), shape))
        blocked_neighbor = int(np.ravel_multi_index((2, 2, 3), shape))
        q_at_crossing[blocked_neighbor] = 0.2
        candidates = np.zeros_like(q_at_crossing, dtype=bool)
        candidates[[left, right]] = True
        selected, support_q_max = _full_support_candidates(
            q_at_crossing,
            candidates,
            shape,
            np.asarray(((0, 0, 0), (0, 0, 1))),
            0.1,
            batch_size=1,
        )
        self.assertTrue(selected[left])
        self.assertFalse(selected[right])
        self.assertEqual(float(support_q_max[left]), 0.02)
        self.assertEqual(float(support_q_max[right]), 0.2)

    def test_truncated_gaussian_is_positive_and_differentiable(self):
        uniform = jnp.asarray([0.1, 0.5, 0.9], dtype=jnp.float64)

        def result(values):
            return truncated_gaussian_undercooling(
                uniform, values[0], values[1]
            )

        values = jnp.asarray([12.0, 6.0], dtype=jnp.float64)
        direction = jnp.asarray([0.4, -0.2], dtype=jnp.float64)
        output, tangent = jax.jvp(result, (values,), (direction,))
        step = 1e-5
        difference = (
            result(values + step * direction)
            - result(values - step * direction)
        ) / (2.0 * step)
        self.assertTrue(np.all(np.asarray(output) >= 0.0))
        np.testing.assert_allclose(tangent, difference, rtol=2e-8, atol=2e-8)

    def test_threshold_uses_ac_melting_temperature_and_fires_once(self):
        center = self.index(8, 8, 8)
        stencil = build_compact_sphere_stencil(
            self.model,
            self.manual_bank([center], [1]),
            self.sphere,
            dtype=jnp.float64,
        )
        eta = jnp.zeros((self.cells, 3), dtype=jnp.float64)
        hard, soft = initialize_lifecycle(stencil, eta.dtype)
        critical = jnp.full((stencil.num_padded_sites,), 12.0)

        previous = 1620.0
        events = []
        for current in (1615.0, 1597.0, 1537.0, 1521.0, 1500.0):
            hard, soft, diagnostic = compact_sphere_event_step(
                eta,
                jnp.full((self.cells,), previous),
                jnp.full((self.cells,), current),
                hard,
                soft,
                critical,
                stencil,
                self.model,
                self.sphere,
            )
            events.append(bool(np.asarray(diagnostic.event_hard)[0]))
            previous = current
        self.assertEqual(events, [False, False, False, True, False])
        self.assertTrue(bool(np.asarray(hard.armed)[0]))
        self.assertTrue(bool(np.asarray(hard.fired)[0]))

    def test_unmelted_heating_and_captured_sites_do_not_fire(self):
        center = self.index(8, 8, 8)
        stencil = build_compact_sphere_stencil(
            self.model,
            self.manual_bank([center], [1]),
            self.sphere,
            dtype=jnp.float64,
        )
        eta = jnp.zeros((self.cells, 3), dtype=jnp.float64)
        critical = jnp.full((stencil.num_padded_sites,), 12.0)
        hard, soft = initialize_lifecycle(stencil, eta.dtype)
        hard, soft, diagnostic = compact_sphere_event_step(
            eta,
            jnp.full((self.cells,), 1500.0),
            jnp.full((self.cells,), 1521.0),
            hard,
            soft,
            critical,
            stencil,
            self.model,
            self.sphere,
        )
        self.assertFalse(bool(np.asarray(diagnostic.event_hard)[0]))

        captured = CompactSphereHardState(
            armed=jnp.ones_like(hard.armed),
            fired=jnp.zeros_like(hard.fired),
            captured=jnp.ones_like(hard.captured),
        )
        _, _, diagnostic = compact_sphere_event_step(
            eta,
            jnp.full((self.cells,), 1530.0),
            jnp.full((self.cells,), 1520.0),
            captured,
            soft,
            critical,
            stencil,
            self.model,
            self.sphere,
        )
        self.assertFalse(bool(np.asarray(diagnostic.event_hard)[0]))

    def test_soft_lifecycle_does_not_depend_on_hard_booleans(self):
        center = self.index(8, 8, 8)
        stencil = build_compact_sphere_stencil(
            self.model,
            self.manual_bank([center], [1]),
            self.sphere,
            dtype=jnp.float64,
        )
        eta = jnp.zeros((self.cells, 3), dtype=jnp.float64)
        hard = CompactSphereHardState(
            armed=jnp.zeros((stencil.num_padded_sites,), dtype=bool),
            fired=jnp.zeros((stencil.num_padded_sites,), dtype=bool),
            captured=jnp.zeros((stencil.num_padded_sites,), dtype=bool),
        )
        soft = CompactSphereSoftState(
            armed=jnp.ones((stencil.num_padded_sites,), dtype=jnp.float64),
            activation=jnp.zeros((stencil.num_padded_sites,), dtype=jnp.float64),
            captured=jnp.zeros((stencil.num_padded_sites,), dtype=jnp.float64),
        )
        _, _, diagnostic = compact_sphere_event_step(
            eta,
            jnp.full((self.cells,), 1523.0),
            jnp.full((self.cells,), 1521.0),
            hard,
            soft,
            jnp.full((stencil.num_padded_sites,), 12.0),
            stencil,
            self.model,
            self.sphere,
        )
        self.assertFalse(bool(np.asarray(diagnostic.event_hard)[0]))
        self.assertGreater(float(np.asarray(diagnostic.event_soft)[0]), 0.0)

    def test_linear_implantation_returns_separate_bounded_branches(self):
        center = self.index(8, 8, 8)
        stencil = build_compact_sphere_stencil(
            self.model,
            self.manual_bank([center], [1]),
            self.sphere,
            dtype=jnp.float64,
        )
        eta = jax.nn.one_hot(
            jnp.zeros((self.cells,), dtype=jnp.int32), 3, dtype=jnp.float64
        ) * 0.1
        event_hard = jnp.zeros((stencil.num_padded_sites,), dtype=bool).at[0].set(True)

        def result(event_soft):
            _, values_soft, _ = apply_compact_spheres(
                eta, event_hard, event_soft, stencil, self.sphere
            )
            return values_soft

        event_soft = jnp.zeros((stencil.num_padded_sites,), dtype=jnp.float64)
        values_soft, tangent = jax.jvp(
            result,
            (event_soft,),
            (jnp.ones_like(event_soft),),
        )
        values_hard, _, diagnostic = apply_compact_spheres(
            eta, event_hard, event_soft, stencil, self.sphere
        )
        self.assertLessEqual(
            float(jnp.max(jnp.sum(values_hard**2, axis=1))), 1.0 + 1e-12
        )
        self.assertLessEqual(
            float(jnp.max(jnp.sum(values_soft**2, axis=1))), 1.0 + 1e-12
        )
        np.testing.assert_array_equal(
            diagnostic.q_after,
            jnp.sum(values_hard**2, axis=1),
        )
        self.assertTrue(bool(jnp.all(jnp.isfinite(tangent))))

    def test_step_forward_is_exactly_hard_and_gradient_is_exactly_soft(self):
        center = self.index(8, 8, 8)
        bank = self.manual_bank([center], [1])
        stencil = build_compact_sphere_stencil(
            self.model, bank, self.sphere
        )
        integrate = make_subcycled_ac_integrator(self.model, self.sphere)
        initialize, step = make_compact_sphere_stepper(
            self.model, bank, self.sphere
        )
        eta = jnp.zeros((self.cells, 3), dtype=jnp.float64)
        molten = jnp.full((self.cells,), 1620.0, dtype=jnp.float64)
        state = initialize(eta, molten)
        state, _ = step(state, molten, self.parameters)
        current = jnp.full((self.cells,), 1521.0, dtype=jnp.float64)

        def branch(mean_undercooling_K):
            parameters = self.parameters._replace(
                mean_undercooling_K=mean_undercooling_K,
                std_undercooling_K=1e-3,
            )
            eta_ac = integrate(
                state.eta,
                state.temperature_prev,
                current,
                parameters,
            )
            critical = truncated_gaussian_undercooling(
                stencil.threshold_uniform,
                parameters.mean_undercooling_K,
                parameters.std_undercooling_K,
            )
            hard, soft, diagnostic = compact_sphere_event_step(
                eta_ac,
                state.temperature_prev,
                current,
                state.hard,
                state.soft,
                critical,
                stencil,
                self.model,
                self.sphere,
            )
            del hard, soft
            return apply_compact_spheres(
                eta_ac,
                diagnostic.event_hard,
                diagnostic.event_soft,
                stencil,
                self.sphere,
            )[:2]

        def production(mean_undercooling_K):
            parameters = self.parameters._replace(
                mean_undercooling_K=mean_undercooling_K,
                std_undercooling_K=1e-3,
            )
            return step(state, current, parameters)[0].eta

        mean = jnp.asarray(12.0, dtype=jnp.float64)
        eta_production, tangent_production = jax.jvp(
            production,
            (mean,),
            (jnp.asarray(1.0, dtype=mean.dtype),),
        )
        (eta_hard, eta_soft), (tangent_hard, tangent_soft) = jax.jvp(
            branch,
            (mean,),
            (jnp.asarray(1.0, dtype=mean.dtype),),
        )
        np.testing.assert_array_equal(eta_production, eta_hard)
        np.testing.assert_allclose(
            tangent_production, tangent_soft, rtol=1e-12, atol=1e-12
        )
        self.assertGreater(float(jnp.linalg.norm(tangent_soft)), 0.0)
        self.assertEqual(float(jnp.linalg.norm(tangent_hard)), 0.0)

    def test_compact_sphere_package_has_exactly_one_straight_through_join(self):
        package = Path(__file__).resolve().parents[1] / "compact_sphere"
        stop_gradient_calls = []
        straight_through_names = []
        for path in sorted(package.glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Attribute)
                    and node.attr == "stop_gradient"
                ):
                    stop_gradient_calls.append((path.name, node.lineno))
                if (
                    isinstance(node, (ast.Name, ast.Attribute))
                    and (
                        getattr(node, "id", None) == "straight_through"
                        or getattr(node, "attr", None) == "straight_through"
                    )
                ):
                    straight_through_names.append((path.name, node.lineno))
        self.assertEqual(len(stop_gradient_calls), 1)
        self.assertEqual(stop_gradient_calls[0][0], "solver.py")
        self.assertEqual(straight_through_names, [])
        solver_source = (package / "solver.py").read_text(encoding="utf-8")
        self.assertIn(
            "eta_next = eta_soft + jax.lax.stop_gradient(eta_hard - eta_soft)",
            solver_source,
        )

    def test_substeps_preserve_one_thermal_step_and_stepper_jits(self):
        center = self.index(8, 8, 8)
        bank = self.manual_bank([center], [1])
        integrate = make_subcycled_ac_integrator(self.model, self.sphere)
        rhs = make_allen_cahn_rhs(self.model, dtype=jnp.float64)
        eta = jax.nn.one_hot(
            jnp.zeros((self.cells,), dtype=jnp.int32), 3, dtype=jnp.float64
        )
        previous = jnp.full((self.cells,), 1500.0, dtype=jnp.float64)
        current = jnp.full((self.cells,), 1496.0, dtype=jnp.float64)
        expected = eta
        for index in range(self.sphere.ac_substeps):
            fraction = (index + 0.5) / self.sphere.ac_substeps
            temperature = previous + fraction * (current - previous)
            expected = expected + (
                self.model.dt
                / self.sphere.ac_substeps
                * self.parameters.kinetic_scale
                * rhs(expected, temperature, self.parameters)
            )
        np.testing.assert_allclose(
            integrate(eta, previous, current, self.parameters),
            expected,
            rtol=1e-12,
            atol=1e-12,
        )

        initialize, step = make_compact_sphere_stepper(
            self.model, bank, self.sphere
        )
        state = initialize(eta, previous)
        state_next, diagnostic = jax.jit(step)(
            state, current, self.parameters
        )
        self.assertTrue(bool(jnp.all(jnp.isfinite(state_next.eta))))
        self.assertTrue(bool(jnp.all(jnp.isfinite(diagnostic.implantation.q_after))))

    @unittest.skipUnless(
        jax.config.jax_enable_x64,
        "mixed-precision scan test requires JAX_ENABLE_X64=true",
    )
    def test_float64_temperature_float32_eta_scan_preserves_carry_dtypes(self):
        center = self.index(8, 8, 8)
        bank = self.manual_bank([center], [1])
        initialize, step = make_compact_sphere_stepper(
            self.model, bank, self.sphere
        )
        eta = jnp.zeros((self.cells, 3), dtype=jnp.float32)
        initial_temperature = jnp.full(
            (self.cells,), 1620.0, dtype=jnp.float64
        )
        temperatures = jnp.asarray(
            [1615.0, 1597.0, 1537.0, 1521.0], dtype=jnp.float64
        )
        state = initialize(eta, initial_temperature)

        def rollout(initial_state):
            def scan_step(carry, temperature_K):
                temperature = jnp.full(
                    (self.cells,), temperature_K, dtype=jnp.float64
                )
                carry, _ = step(carry, temperature, self.parameters)
                return carry, None

            return jax.lax.scan(scan_step, initial_state, temperatures)[0]

        final_state = jax.jit(rollout)(state)
        self.assertEqual(final_state.eta.dtype, jnp.float32)
        self.assertEqual(final_state.temperature_prev.dtype, jnp.float64)
        self.assertEqual(final_state.soft.armed.dtype, jnp.float32)
        self.assertEqual(final_state.soft.activation.dtype, jnp.float32)
        self.assertEqual(final_state.soft.captured.dtype, jnp.float32)


if __name__ == "__main__":
    unittest.main()
