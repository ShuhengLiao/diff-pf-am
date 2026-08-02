"""Shared statistical-loss workflow for reduced same/different-init design."""

from src.pf.statistical_design.config import (
    DescriptorConfig,
    make_reduced_descriptor_config,
)
from src.pf.statistical_design.descriptors import (
    StatisticalDescriptor,
    XYHoldoutDescriptor,
    describe_statistical_batch,
    describe_statistical_volume,
    describe_xy_holdout,
)
from src.pf.statistical_design.losses import (
    StatisticalLossComponents,
    StatisticalReference,
    make_equiaxed_design_reference,
    make_same_init_reference,
    statistical_morphology_loss,
)

__all__ = [
    "DescriptorConfig",
    "StatisticalDescriptor",
    "StatisticalLossComponents",
    "StatisticalReference",
    "XYHoldoutDescriptor",
    "describe_statistical_batch",
    "describe_statistical_volume",
    "describe_xy_holdout",
    "make_equiaxed_design_reference",
    "make_reduced_descriptor_config",
    "make_same_init_reference",
    "statistical_morphology_loss",
]
