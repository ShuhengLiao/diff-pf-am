import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np

from src.pf.config import MaterialConfig, ModelConfig, NucleationConfig
from src.pf.nucleation.common import liquid_fields, nucleation_intensity


matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[3]
FIGURE_DIR = (
    ROOT
    / "figures/icces_figs/nucleation_rate_expectation_gradient_validation"
)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


collect = load_module(
    "nucleation_rate_expectation_collect", FIGURE_DIR / "collect/collect.py"
)
plot_module = load_module(
    "nucleation_rate_expectation_plot", FIGURE_DIR / "plot/plot.py"
)


class NucleationRateExpectationGradientTest(unittest.TestCase):
    @staticmethod
    def local_config():
        return ModelConfig(
            grid_shape=(5, 5, 5),
            spacing=(2e-3, 2e-3, 2e-3),
            dt=2e-7,
            num_orientations=3,
            material=MaterialConfig(
                L0=3.5e12,
                Qg=1.4e5,
                gas_const=8.314,
                melting_temperature=1533.0,
            ),
            nucleation=NucleationConfig(
                liquidus_temperature=1609.0,
                hazard_width=0.2,
                tau_q=0.1,
                tau_temperature=10.0,
            ),
            anisotropy_epsilon=1.0,
        )

    @classmethod
    def snapshot(cls):
        config = cls.local_config()
        shape = config.grid_shape
        cells = int(np.prod(shape))
        eta = jnp.zeros((cells, config.num_orientations), dtype=jnp.float32)
        eta = eta.at[:, 0].set(0.5)
        q, liquid_hard, liquid_soft = liquid_fields(eta, config)
        scalar_shape = shape
        hard_hazard = jnp.full((cells,), 0.2, dtype=jnp.float32)
        soft_hazard = jnp.full((cells,), 0.18, dtype=jnp.float32)
        threshold = hard_hazard + 0.4
        snapshot = {
            "eta_ac": eta.reshape(shape + (config.num_orientations,)),
            "temperature": jnp.full(scalar_shape, 1450.0, dtype=jnp.float32),
            "q": q.reshape(scalar_shape),
            "liquid_hard": liquid_hard.reshape(scalar_shape),
            "liquid_soft": liquid_soft.reshape(scalar_shape),
            "hard_hazard": hard_hazard.reshape(scalar_shape),
            "hard_melted_any": jnp.ones(scalar_shape, dtype=bool),
            "hard_nucleus_any": jnp.zeros(scalar_shape, dtype=bool),
            "hard_event_threshold": threshold.reshape(scalar_shape),
            "hard_priority": jnp.full(scalar_shape, 0.5, dtype=jnp.float32),
            "seed_orientation": jnp.ones(scalar_shape, dtype=jnp.int32),
            "soft_hazard": soft_hazard.reshape(scalar_shape),
            "soft_activation_prev": collect.hazard_activation(
                (soft_hazard - threshold).reshape(scalar_shape), config
            ),
            "soft_melted_occupancy": jnp.ones(
                scalar_shape, dtype=jnp.float32
            ),
            "soft_nucleus_occupancy": jnp.zeros(
                scalar_shape, dtype=jnp.float32
            ),
        }
        return snapshot, config

    def test_hard_bernoulli_enumeration_matches_analytic_gradient(self):
        eta_zero = jnp.asarray([0.2, 0.8], dtype=jnp.float32)
        eta_one = jnp.asarray([1.0, 0.0], dtype=jnp.float32)
        intensity = jnp.asarray(0.7, dtype=jnp.float32)

        def expectation(log_offset):
            local_intensity = intensity * jnp.exp(log_offset)
            probability = collect.probability_from_intensity(local_intensity)
            return (1.0 - probability) * eta_zero + probability * eta_one

        _, tangent = jax.jvp(
            expectation,
            (jnp.asarray(0.0),),
            (jnp.asarray(1.0),),
        )
        expected = collect.exact_expected_gradient(
            eta_zero, eta_one, intensity
        )
        np.testing.assert_allclose(tangent, expected, rtol=1e-6, atol=1e-7)

    def test_rate_scale_inversion_hits_all_target_probabilities(self):
        baseline_intensity = 0.37
        for probability in collect.TARGET_PROBABILITIES:
            rate = collect.rate_scale_for_probability(
                probability, baseline_intensity
            )
            intensity = (
                baseline_intensity
                * rate
                / collect.DEFAULT_PARAMETERS.rate_scale
            )
            actual = float(collect.probability_from_intensity(intensity))
            self.assertAlmostEqual(actual, probability, places=6)

    def test_conditional_exponential_threshold_is_memoryless(self):
        residual = jnp.asarray([0.1, 0.5, 1.0])
        for previous in (0.0, 0.3, 5.0):
            threshold = collect.conditional_threshold(previous, residual)
            np.testing.assert_allclose(
                np.asarray(threshold) - previous, residual, rtol=2e-6, atol=1e-7
            )
            conditional_survival = np.exp(-(previous + np.asarray(residual))) / np.exp(
                -previous
            )
            np.testing.assert_allclose(
                conditional_survival,
                np.exp(-np.asarray(residual)),
                rtol=1e-7,
                atol=1e-8,
            )
        intensity = 0.8
        probability = 1.0 - np.exp(-intensity)
        self.assertAlmostEqual(
            probability,
            float(collect.probability_from_intensity(intensity)),
        )

    def test_piecewise_quadrature_matches_known_exponential_moments(self):
        result = collect.piecewise_exponential_expectation(
            lambda residual: jnp.asarray([1.0, residual]),
            [0.0, 30.0],
            order=64,
        )
        np.testing.assert_allclose(np.asarray(result), [1.0, 1.0], atol=1e-10)
        fine = collect.piecewise_exponential_expectation(
            lambda residual: jnp.asarray([residual, residual**2]),
            [0.0, 0.3, 1.1, 30.0],
            order=64,
        )
        np.testing.assert_allclose(np.asarray(fine), [1.0, 2.0], atol=2e-6)

    def test_piecewise_quadrature_matches_dense_reference(self):
        breakpoints = np.asarray([0.0, 0.2, 0.9, 2.4, 4.0])

        def integrand(residual):
            return jnp.asarray(
                [jnp.sin(0.7 * residual), (1.0 + residual) ** 2]
            )

        quadrature = collect.piecewise_exponential_expectation(
            integrand, breakpoints, order=64
        )
        residuals = np.linspace(breakpoints[0], breakpoints[-1], 200_001)
        values = np.stack(
            (np.sin(0.7 * residuals), (1.0 + residuals) ** 2), axis=1
        )
        dense = np.trapezoid(values * np.exp(-residuals[:, None]), residuals, axis=0)
        np.testing.assert_allclose(quadrature, dense, rtol=2e-6, atol=2e-7)

    def test_threshold_expected_st_differs_from_one_point_estimate(self):
        snapshot, config = self.snapshot()
        temperature = snapshot["temperature"].reshape(-1)
        baseline, _ = nucleation_intensity(
            temperature, collect.DEFAULT_PARAMETERS, config
        )
        rate = collect.rate_scale_for_probability(0.5, float(baseline[62]))
        expected = collect.expected_st_gradient(snapshot, rate, config, order=32)
        point = collect.st_tangent_for_residual(
            snapshot, rate, jnp.asarray(0.5), config
        )
        self.assertEqual(expected.shape, point.shape)
        self.assertTrue(np.all(np.isfinite(np.asarray(expected))))
        self.assertFalse(np.allclose(np.asarray(expected), np.asarray(point)))

    def test_current_st_quadrature_passes_coarse_fine_convergence(self):
        snapshot, config = self.snapshot()
        snapshot = {name: np.asarray(value) for name, value in snapshot.items()}
        result = collect.evaluate_snapshot(
            snapshot, config, probabilities=(0.5,)
        )[0]
        self.assertLessEqual(
            result["quadrature_coarse_fine_max_abs"],
            collect.QUADRATURE_ATOL
            + collect.QUADRATURE_RTOL * np.max(np.abs(result["expected_st"])),
        )

    def test_host_numpy_snapshot_stays_on_jax_path(self):
        snapshot, config = self.snapshot()
        snapshot = {name: np.asarray(value) for name, value in snapshot.items()}
        tangent = collect.st_tangent_for_residual(
            snapshot, 1e-3, jnp.asarray(0.4), config
        )
        self.assertIsInstance(tangent, jax.Array)
        self.assertTrue(np.all(np.isfinite(np.asarray(tangent))))

    def test_expected_st_is_independent_of_stored_threshold_realization(self):
        snapshot, config = self.snapshot()
        temperature = snapshot["temperature"].reshape(-1)
        baseline, _ = nucleation_intensity(
            temperature, collect.DEFAULT_PARAMETERS, config
        )
        rate = collect.rate_scale_for_probability(0.2, float(baseline[62]))
        first = collect.expected_st_gradient(snapshot, rate, config, order=16)
        changed = dict(snapshot)
        changed["hard_event_threshold"] = (
            snapshot["hard_event_threshold"] + 7.0
        )
        second = collect.expected_st_gradient(changed, rate, config, order=16)
        np.testing.assert_allclose(first, second, rtol=1e-6, atol=1e-7)

    def test_forced_cube_has_fixed_orientation_and_twenty_seven_cells(self):
        snapshot, config = self.snapshot()
        eta_zero, eta_one = collect.forced_hard_outcomes(snapshot, config)
        changed = np.any(
            np.asarray(eta_zero) != np.asarray(eta_one), axis=1
        )
        self.assertEqual(int(changed.sum()), 27)
        self.assertTrue(
            np.all(np.argmax(np.asarray(eta_one)[changed], axis=1) == 1)
        )

    def test_soft_validation_closes_noncenter_candidates(self):
        snapshot, config = self.snapshot()
        baseline = collect.st_tangent_for_residual(
            snapshot, 1e-3, jnp.asarray(0.4), config
        )
        changed = dict(snapshot)
        priority = np.asarray(snapshot["hard_priority"]).copy()
        orientation = np.asarray(snapshot["seed_orientation"]).copy()
        priority.flat[0] = 0.99
        orientation.flat[0] = 2
        changed["hard_priority"] = priority
        changed["seed_orientation"] = orientation
        actual = collect.st_tangent_for_residual(
            changed, 1e-3, jnp.asarray(0.4), config
        )
        np.testing.assert_allclose(actual, baseline, rtol=1e-6, atol=1e-7)

    def test_event_quantiles_are_chronological_and_deterministic(self):
        steps = [20, 10, 30, 40, 50]
        indices = [2, 1, 3, 4, 5]
        ranks, selected_steps, selected_indices = collect.select_quantile_events(
            steps, indices
        )
        np.testing.assert_array_equal(ranks, [1, 2, 3])
        np.testing.assert_array_equal(selected_steps, [20, 30, 40])
        np.testing.assert_array_equal(selected_indices, [2, 3, 4])

    def test_snapshot_filter_requires_accepted_internal_complete_event(self):
        shape = (5, 5, 5)
        cells = int(np.prod(shape))
        center = cells // 2
        seed = jnp.zeros((cells,), dtype=bool).at[center].set(True)
        false = jnp.zeros((cells,), dtype=bool)
        eligible = collect.eligible_snapshot_seed(seed, false, false, shape)
        self.assertEqual(int(np.asarray(eligible).sum()), 1)
        self.assertTrue(bool(np.asarray(eligible)[center]))
        rejected_new = collect.eligible_snapshot_seed(seed, seed, false, shape)
        rejected_truncated = collect.eligible_snapshot_seed(
            seed, false, seed, shape
        )
        boundary_seed = jnp.zeros((cells,), dtype=bool).at[0].set(True)
        rejected_boundary = collect.eligible_snapshot_seed(
            boundary_seed, false, false, shape
        )
        self.assertFalse(bool(np.asarray(rejected_new).any()))
        self.assertFalse(bool(np.asarray(rejected_truncated).any()))
        self.assertFalse(bool(np.asarray(rejected_boundary).any()))

    def test_collector_has_no_image_objective_dependencies(self):
        source = (FIGURE_DIR / "collect/collect.py").read_text()
        for forbidden in ("torch", "vgg", "boundary_renderer", "experimental_image"):
            self.assertNotIn(forbidden, source.lower())

    def test_tiny_event_and_snapshot_scans_compile(self):
        config = self.local_config()
        cells = int(np.prod(config.grid_shape))
        initial_eta = jax.nn.one_hot(
            jnp.arange(cells, dtype=jnp.int32) % config.num_orientations,
            config.num_orientations,
            dtype=jnp.float32,
        )
        temperatures = jnp.full((3, cells), 1450.0, dtype=jnp.float32)

        def temperature_at_step(step, process_inputs):
            return process_inputs[step]

        summary_scan = collect.make_event_summary_scan(
            temperature_at_step, 2, config
        )
        counts, indices = summary_scan(
            initial_eta,
            temperatures,
            collect.DEFAULT_PARAMETERS,
            jax.random.PRNGKey(0),
        )
        self.assertEqual(counts.shape, (2,))
        self.assertEqual(indices.shape, (2, collect.MAX_SEEDS_PER_STEP))

        snapshot_scan = collect.make_snapshot_scan(
            temperature_at_step,
            2,
            config,
            target_steps=np.asarray([1, 2, 2]),
            target_indices=np.asarray([62, 62, 62]),
        )
        snapshots = snapshot_scan(
            initial_eta,
            temperatures,
            collect.DEFAULT_PARAMETERS,
            jax.random.PRNGKey(0),
        )
        self.assertEqual(snapshots["eta_ac"].shape, (3, 5, 5, 5, 3))
        self.assertEqual(snapshots["hard_hazard"].shape, (3, 5, 5, 5))

    def test_formal_source_data_counts(self):
        self.assertEqual(collect.expected_summary_row_count(), 15)
        self.assertEqual(collect.expected_component_row_count(), 56250)
        self.assertEqual(
            set(collect.COMPONENT_FIELDS),
            {
                "snapshot_id",
                "target_probability",
                "rate_scale",
                "z_local",
                "y_local",
                "x_local",
                "orientation",
                "j_exact",
                "j_st_expected",
                "error",
            },
        )
        self.assertTrue(
            {
                "cosine_similarity",
                "norm_ratio",
                "relative_l2",
                "maximum_absolute_error",
            }
            <= set(collect.SOURCE_FIELDS)
        )

    def test_zero_norm_metrics_keep_explicit_status(self):
        exact_zero = collect.gradient_metrics(np.zeros(3), np.ones(3))
        self.assertEqual(exact_zero["metric_status"], "exact_zero")
        self.assertIsNone(exact_zero["cosine_similarity"])
        st_zero = collect.gradient_metrics(np.ones(3), np.zeros(3))
        self.assertEqual(st_zero["metric_status"], "st_zero")
        self.assertEqual(st_zero["norm_ratio"], 0.0)
        both_zero = collect.gradient_metrics(np.zeros(3), np.zeros(3))
        self.assertEqual(both_zero["metric_status"], "both_zero")

    def test_temporary_plot_has_five_panels_and_na_rail(self):
        summary = []
        for snapshot_id in range(3):
            for probability in collect.TARGET_PROBABILITIES:
                is_na = snapshot_id == 2 and probability == 0.95
                summary.append(
                    {
                        "snapshot_id": snapshot_id,
                        "target_probability": probability,
                        "rate_scale": 1e-3 * (1.0 + probability),
                        "cosine_similarity": "" if is_na else 0.7 + 0.05 * snapshot_id,
                        "norm_ratio": "" if is_na else 0.8 + probability * 0.1,
                        "relative_l2": "" if is_na else 0.4 - probability * 0.1,
                        "maximum_absolute_error": "" if is_na else 0.03 + probability * 0.01,
                        "metric_status": "exact_zero" if is_na else "ok",
                    }
                )
        components = []
        for snapshot_id in range(3):
            for probability in collect.TARGET_PROBABILITIES:
                for component in range(2):
                    exact = (-1.0 if component else 1.0) * probability
                    components.append(
                        {
                            "snapshot_id": snapshot_id,
                            "target_probability": probability,
                            "j_exact": exact,
                            "j_st_expected": exact * (0.9 + 0.02 * snapshot_id),
                        }
                    )

        with tempfile.TemporaryDirectory() as temporary:
            temporary = Path(temporary)
            data_dir = temporary / "data"
            rendered_dir = temporary / "rendered"
            data_dir.mkdir()
            with (data_dir / "source_data.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=summary[0])
                writer.writeheader()
                writer.writerows(summary)
            with (data_dir / "component_data.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=components[0])
                writer.writeheader()
                writer.writerows(components)
            metadata = {
                "sampling": {
                    "expected_summary_rows": len(summary),
                    "expected_component_rows": len(components),
                }
            }
            (data_dir / "metadata.json").write_text(json.dumps(metadata))
            loaded_summary = plot_module.load_summary(data_dir / "source_data.csv")
            loaded_components = plot_module.load_components(
                data_dir / "component_data.csv"
            )
            plot_module.validate(loaded_summary, loaded_components, metadata)
            figure, axes = plot_module.build_figure(
                loaded_summary, loaded_components
            )
            self.assertEqual(len(axes), 5)
            for axis in axes[1:]:
                self.assertTrue(
                    any(
                        collection.get_label() == "_na_rail"
                        for collection in axis.collections
                    )
                )
            matplotlib.pyplot.close(figure)
            pdf_path, png_path = plot_module.plot(data_dir, rendered_dir)
            self.assertEqual(
                pdf_path,
                rendered_dir
                / "nucleation_rate_expectation_gradient_validation.pdf",
            )
            self.assertEqual(
                png_path,
                rendered_dir
                / "nucleation_rate_expectation_gradient_validation.png",
            )
            self.assertGreater(pdf_path.stat().st_size, 0)
            self.assertGreater(png_path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
