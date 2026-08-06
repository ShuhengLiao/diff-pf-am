import unittest

import numpy as np

from src.pf.ss316l_liquid_probe.analysis import (
    STRICT_ZERO_Q_MAX,
    analytic_crossing_time_s,
    analytic_recovery_q,
    classify_low_q_case,
    code_effective_values,
    gradient_energy,
    recovery_exposure_increments,
    source_distance_fields,
    zero_dimensional_recovery,
)
from src.pf.ss316l_liquid_probe.one_dimensional import (
    _simulate_front,
    interface_metrics,
)


class ZeroDimensionalTests(unittest.TestCase):
    def test_frozen_code_effective_parameters(self):
        values = code_effective_values()
        self.assertEqual(values["m_g"], 1.2e-3)
        self.assertEqual(values["kappa_g"], 2.77e-10)
        self.assertEqual(values["L0"], 3.5e12)
        self.assertEqual(values["kinetic_scale"], 1.0)

    def test_analytic_zero_is_invariant(self):
        time = np.linspace(0.0, 0.1, 11)
        np.testing.assert_array_equal(
            analytic_recovery_q(time, 0.0, 1600.0), np.zeros(time.shape)
        )
        self.assertTrue(np.isinf(analytic_crossing_time_s(0.0, 1600.0)))

    def test_analytic_crossing_reaches_half(self):
        crossing = analytic_crossing_time_s(1.0e-6, 1400.0)
        value = analytic_recovery_q(
            np.asarray([crossing]), 1.0e-6, 1400.0
        )[0]
        self.assertAlmostEqual(float(value), 0.5, places=11)

    def test_production_zero_dimensional_gate_is_reported(self):
        result = zero_dimensional_recovery()
        self.assertTrue(result["report"]["low_temperature_freeze_at_2ms"])
        strict_zero = [
            row for row in result["report"]["cases"] if row["eta0"] == 0.0
        ]
        self.assertTrue(all(row["strict_zero_preserved"] for row in strict_zero))
        self.assertTrue(
            any(
                not row["pass"]
                for row in result["report"]["cases"]
                if row["temperature_K"] == 1600.0
            )
        )


class SpatialDiagnosticTests(unittest.TestCase):
    def test_gradient_energy_constant_and_linear_fields(self):
        shape = (3, 4, 5)
        constant = np.ones(shape + (1,), dtype=np.float32)
        np.testing.assert_array_equal(
            gradient_energy(constant, shape, (1000.0, 1000.0, 1000.0)),
            np.zeros(shape, dtype=np.float32),
        )
        x = np.broadcast_to(
            np.arange(shape[-1], dtype=np.float32)[None, None, :], shape
        )
        linear = x[..., None]
        np.testing.assert_allclose(
            gradient_energy(linear, shape, (1000.0, 1000.0, 1000.0)),
            np.ones(shape, dtype=np.float32),
            rtol=0.0,
            atol=1.0e-6,
        )

    def test_interface_width_interpolation(self):
        x = np.linspace(0.0, 10.0, 11)
        eta = 1.0 - x / 10.0
        metrics = interface_metrics(x, eta)
        self.assertAlmostEqual(metrics["front_position_um"], 5.0)
        self.assertAlmostEqual(metrics["interface_width_um"], 8.0)

    def test_source_distances_distinguish_epitaxy_and_nucleus(self):
        shape = (3, 3, 5)
        ever = np.ones(shape, dtype=bool)
        ever[:, :, 0] = False
        solid = np.ones(shape, dtype=bool)
        implanted = np.zeros(shape, dtype=bool)
        implanted[1, 1, 3] = True
        epitaxy, nucleus, nearest = source_distance_fields(
            ever, solid, implanted, (2.0, 2.0, 2.0)
        )
        self.assertEqual(float(epitaxy[1, 1, 1]), 2.0)
        self.assertEqual(float(nucleus[1, 1, 3]), 0.0)
        self.assertEqual(float(nearest[1, 1, 3]), 0.0)

    def test_recovery_exposure_integrals(self):
        mobility = np.asarray([2.0, 3.0, 5.0])
        amplitude, diffusion = recovery_exposure_increments(
            mobility, 0.25, 7.0, 11.0
        )
        self.assertEqual(float(np.sum(amplitude)), 17.5)
        self.assertEqual(float(np.sum(diffusion)), 55.0)

    def test_low_q_partition_and_exposure_attribution(self):
        shape = (9, 9, 9)
        eta = np.ones(shape + (1,), dtype=np.float32)
        eta[2:7, 2:7, 2:7, 0] = 0.0
        temperature = np.full(shape, 1000.0, dtype=np.float32)
        ever = np.ones(shape, dtype=bool)
        q_down = np.full(shape, 1.0e-4, dtype=np.float32)
        q_down[4, 4, 4] = 0.0
        exposure = np.zeros(shape, dtype=np.float32)
        diffusion = np.zeros(shape, dtype=np.float32)
        implanted = np.zeros(shape, dtype=bool)
        result = classify_low_q_case(
            eta=eta.reshape((-1, 1)),
            temperature_K=temperature,
            ever_liquid=ever,
            q_at_down_liquidus=q_down,
            amplitude_exposure=exposure,
            diffusion_integral_mm2=diffusion,
            implanted_cells=implanted,
            spacing_zyx_um=(2.0, 2.0, 2.0),
            gradient_threshold_per_mm2=1.0,
            width_reference_um=3.0,
        )
        report = result["report"]
        fields = result["fields"]
        self.assertTrue(report["partition_exact"])
        self.assertGreater(report["bulk_low_q_cell_count"], 0)
        self.assertTrue(report["mobility_source_window_confirmed"])
        self.assertTrue(fields["no_deterministic_source"][4, 4, 4])
        bulk = fields["low_q_class"] == 3
        self.assertTrue(
            np.all(
                fields["required_amplitude_exposure"][bulk & (q_down > STRICT_ZERO_Q_MAX)]
                > 0.0
            )
        )
        self.assertEqual(
            report["unresolved_cell_count"],
            report["thermal_liquid_cell_count"]
            + report["interface_scale_low_q_cell_count"]
            + report["bulk_low_q_cell_count"],
        )

    def test_small_one_dimensional_front_is_finite(self):
        result = _simulate_front(
            1600.0,
            2.0,
            2.77e-10,
            4,
            maximum_steps=100,
            frame_stride=50,
        )
        self.assertTrue(result["summary"]["finite"])
        self.assertEqual(result["summary"]["actual_steps"], 100)


if __name__ == "__main__":
    unittest.main()
