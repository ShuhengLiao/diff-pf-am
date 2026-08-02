"""Configuration for Gaussian diffuse-sphere implantation."""
from typing import NamedTuple


DEFAULT_INTERFACE_WIDTH_UM = 3.3973028517732513


class GaussianDiffuseSphereConfig(NamedTuple):
    radius_um: float = 10.0
    interface_width_um: float = DEFAULT_INTERFACE_WIDTH_UM
    closure_undercooling_K: float = 60.0
    activation_tau_K: float = 1.0
    q_nucleation_max: float = 0.1
    q_capture_min: float = 0.5
    q_tau: float = 0.02
    normalization_tau: float = 0.01
    normalization_epsilon: float = 1e-6
    site_chunk_size: int = 32


def validate_diffuse_sphere_config(config):
    for name in (
        "radius_um",
        "interface_width_um",
        "activation_tau_K",
        "q_tau",
        "normalization_tau",
        "normalization_epsilon",
    ):
        if float(getattr(config, name)) <= 0.0:
            raise ValueError(f"{name} must be positive")
    if float(config.closure_undercooling_K) < 0.0:
        raise ValueError("closure_undercooling_K must be nonnegative")
    if not (
        0.0
        < float(config.q_nucleation_max)
        < float(config.q_capture_min)
        <= 1.0
    ):
        raise ValueError(
            "q thresholds must satisfy 0 < q_nucleation_max "
            "< q_capture_min <= 1"
        )
    if int(config.site_chunk_size) <= 0:
        raise ValueError("site_chunk_size must be positive")
    return config
