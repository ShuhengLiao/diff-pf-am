"""Configuration for the independent compact-sphere nucleation model."""
from math import sqrt
from typing import NamedTuple


REFERENCE_M_G = 2.4e-4
REFERENCE_KAPPA_G = 2.77e-9
INTERFACE_ENERGY_SCALE = sqrt(REFERENCE_M_G * REFERENCE_KAPPA_G)


class CompactSphereConfig(NamedTuple):
    radius_um: float = 10.0
    interface_width_um: float = 4.0
    activation_tau_K: float = 1.0
    q_arm_max: float = 0.1
    q_nucleation_max: float = 0.1
    q_capture_min: float = 0.5
    q_write_max: float = 0.1
    q_tau: float = 0.02
    ac_substeps: int = 4
    site_chunk_size: int = 16
    insertion_alpha: float = 1.0
    single_cell: bool = False


class CompactSphereParameters(NamedTuple):
    m_g: float = REFERENCE_M_G
    kappa_g: float = REFERENCE_KAPPA_G
    kinetic_scale: float = 4.0
    mean_undercooling_K: float = 12.0
    std_undercooling_K: float = 6.0
    anisotropy_epsilon: float | None = None


def compact_sphere_interface_parameters(interface_width_um):
    width_mm = float(interface_width_um) / 1000.0
    if width_mm <= 0.0:
        raise ValueError("interface_width_um must be positive")
    return (
        INTERFACE_ENERGY_SCALE / width_mm,
        INTERFACE_ENERGY_SCALE * width_mm,
    )


def validate_compact_sphere_config(config):
    for name in (
        "radius_um",
        "interface_width_um",
        "activation_tau_K",
        "q_tau",
    ):
        if float(getattr(config, name)) <= 0.0:
            raise ValueError(f"{name} must be positive")
    if not (
        0.0 < float(config.q_arm_max)
        <= float(config.q_nucleation_max)
        < float(config.q_capture_min)
        <= 1.0
    ):
        raise ValueError(
            "q thresholds must satisfy 0 < q_arm_max <= "
            "q_nucleation_max < q_capture_min <= 1"
        )
    if not 0.0 < float(config.q_write_max) <= 1.0:
        raise ValueError("q_write_max must lie in (0, 1]")
    if not 0.0 < float(config.insertion_alpha) <= 1.0:
        raise ValueError("insertion_alpha must lie in (0, 1]")
    if int(config.ac_substeps) <= 0:
        raise ValueError("ac_substeps must be positive")
    if int(config.site_chunk_size) <= 0:
        raise ValueError("site_chunk_size must be positive")
    return config


def validate_compact_sphere_parameters(parameters):
    for name in (
        "m_g",
        "kappa_g",
        "kinetic_scale",
        "std_undercooling_K",
    ):
        if float(getattr(parameters, name)) <= 0.0:
            raise ValueError(f"{name} must be positive")
    if float(parameters.mean_undercooling_K) < 0.0:
        raise ValueError("mean_undercooling_K must be nonnegative")
    return parameters
