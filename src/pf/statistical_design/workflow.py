"""Reference construction and final soft/hard descriptor evaluation."""

import jax
import jax.numpy as jnp

from src.pf.statistical_design.config import DescriptorConfig
from src.pf.statistical_design.descriptors import (
    describe_statistical_batch,
    describe_statistical_volume,
)
from src.pf.statistical_design.losses import (
    make_equiaxed_design_reference,
    make_same_init_reference,
)
from src.pf.statistical_design.problem import differentiable_melt_coverage


def make_same_reference(target_eta, target_melt, descriptor_config):
    descriptor = describe_statistical_volume(
        target_eta,
        descriptor_config,
        melt_coverage_by_x=target_melt.by_x,
        melt_coverage=target_melt.total,
    )
    return make_same_init_reference(descriptor)


def make_different_reference(baseline_eta_batch, baseline_melt, descriptor_config):
    ensemble = describe_statistical_batch(
        baseline_eta_batch,
        descriptor_config,
        melt_coverage_by_x=baseline_melt.by_x,
        melt_coverage=baseline_melt.total,
    )
    return make_equiaxed_design_reference(ensemble)


def evaluation_config(training_config: DescriptorConfig, *, hard=False):
    return DescriptorConfig(
        roi=training_config.roi,
        spacing_um=training_config.spacing_um,
        yz_x_indices=training_config.yz_x_indices,
        x_bins=training_config.x_bins,
        window=training_config.window,
        beta=100.0,
        abs_epsilon=0.0,
        cld_bin_centers_um=training_config.cld_bin_centers_um,
        cld_bandwidth_um=training_config.cld_bandwidth_um,
    )


def harden_eta(eta):
    return jax.nn.one_hot(
        jnp.argmax(eta, axis=-1), eta.shape[-1], dtype=eta.dtype
    )


def evaluate_soft_and_hard(eta, melt, training_config):
    soft = describe_statistical_volume(
        eta,
        evaluation_config(training_config),
        melt_coverage_by_x=melt.by_x,
        melt_coverage=melt.total,
    )
    hard = describe_statistical_volume(
        harden_eta(eta),
        evaluation_config(training_config, hard=True),
        melt_coverage_by_x=melt.by_x,
        melt_coverage=melt.total,
    )
    return soft, hard


def simulate_and_describe_reference(problem, initial_eta_batch, power, config, *, different):
    final_eta = problem.simulate_batch(initial_eta_batch, power)
    melt = differentiable_melt_coverage(
        problem, power, config.roi, x_bins=config.x_bins
    )
    if different:
        reference = make_different_reference(final_eta, melt, config)
    else:
        reference = make_same_reference(final_eta[0], melt, config)
    return final_eta, melt, reference
