import inspect
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.hard_v2.backward_solver import (
    _rematerialized_scan,
    make_hard_v2_backward_forward,
)
from src.pf.ss316l_design.roi_vgg_design import make_differentiable_temperature
from src.pf.tasks.stochastic_gradient.audit_2um_backward_dtype_cost import (
    _contract_report,
    _load_fixed_q,
    _streaming_thermal_objective,
    _timing_summary,
)


def test_production_signatures_match_audit_contract():
    report = _contract_report()
    assert report["passed"]
    assert "remat_mode" in inspect.signature(
        make_hard_v2_backward_forward
    ).parameters
    assert "checkpoint_step" in inspect.signature(
        _rematerialized_scan
    ).parameters
    assert "kernel" in inspect.signature(
        make_differentiable_temperature
    ).parameters


def test_streaming_thermal_primal_and_vjp_match_explicit_states():
    steps = 5
    cells = 7

    def temperature(step, process):
        cell_ids = jnp.arange(cells, dtype=process.dtype)
        return (
            process[0] * (1.0 + 0.1 * step)
            + process[1] * (0.2 + 0.01 * cell_ids)
        )[:, None]

    streaming = _streaming_thermal_objective(temperature, steps, cells)

    def explicit(process):
        states = jnp.stack(
            [temperature(index, process) for index in range(steps + 1)]
        )
        return jnp.mean(states)

    process = jnp.asarray((190.0, 700.0), dtype=jnp.float32)
    streaming_result = jax.jit(jax.value_and_grad(streaming))(process)
    explicit_result = jax.jit(jax.value_and_grad(explicit))(process)
    np.testing.assert_allclose(streaming_result[0], explicit_result[0])
    np.testing.assert_allclose(streaming_result[1], explicit_result[1])


def test_timing_summary_reports_median_and_observed_range():
    report = _timing_summary((4.0, 2.0, 3.0))
    assert report["median_seconds"] == 3.0
    assert report["minimum_seconds"] == 2.0
    assert report["maximum_seconds"] == 4.0
    assert report["range_seconds"] == 2.0


def test_fixed_q_accepts_only_float32_representation_noise(tmp_path: Path):
    checkpoint = tmp_path / "checkpoint.npz"
    np.savez(
        checkpoint,
        q=np.asarray((-0.0299999993, -0.0300000031), dtype=np.float32),
    )
    np.testing.assert_array_equal(
        _load_fixed_q(checkpoint), np.asarray(np.load(checkpoint)["q"])
    )
