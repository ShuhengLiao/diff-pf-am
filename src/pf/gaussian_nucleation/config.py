"""Configuration for the independent Gaussian-threshold nucleation model."""
from typing import NamedTuple


class GaussianMaterialConfig(NamedTuple):
    L0: float = 3.5e12
    Qg: float = 1.4e5
    gas_const: float = 8.314
    melting_temperature: float = 1533.0


class GaussianNucleationConfig(NamedTuple):
    liquidus_temperature: float = 1609.0
    solidus_temperature: float = 1533.0
    site_density_m3: float = 2.65e14
    mean_undercooling: float = 12.0
    std_undercooling: float = 6.0
    activation_tau: float = 1.0
    tau_q: float = 2e-2
    q_arm_max: float = 0.1
    q_nucleation_max: float = 0.1
    q_capture_min: float = 0.5
    tau_priority: float = 0.1
    nucleus_strength: float = 5.0
    eps_probability: float = 1e-8
    eps_orientation: float = 1e-8


class GaussianModelConfig(NamedTuple):
    grid_shape: tuple[int, int, int]
    spacing: tuple[float, float, float]
    dt: float
    num_orientations: int
    material: GaussianMaterialConfig = GaussianMaterialConfig()
    nucleation: GaussianNucleationConfig = GaussianNucleationConfig()
    anisotropy_epsilon: float = 1.0


class GaussianModelParameters(NamedTuple):
    m_g: float = 2.4e-4
    kappa_g: float = 2.77e-9
    anisotropy_epsilon: float | None = None


def validate_gaussian_config(config):
    if len(config.grid_shape) != 3 or any(int(value) <= 0 for value in config.grid_shape):
        raise ValueError("grid_shape must contain three positive integers")
    if len(config.spacing) != 3 or any(float(value) <= 0.0 for value in config.spacing):
        raise ValueError("spacing must contain three positive values in mm")
    if float(config.dt) <= 0.0:
        raise ValueError("dt must be positive")
    if int(config.num_orientations) < 2:
        raise ValueError("num_orientations must be at least two")

    nc = config.nucleation
    if not float(nc.liquidus_temperature) > float(nc.solidus_temperature):
        raise ValueError("liquidus_temperature must exceed solidus_temperature")
    for name in (
        "site_density_m3",
        "std_undercooling",
        "activation_tau",
        "tau_q",
        "tau_priority",
        "nucleus_strength",
        "eps_probability",
        "eps_orientation",
    ):
        if float(getattr(nc, name)) <= 0.0:
            raise ValueError(f"{name} must be positive")
    if float(nc.mean_undercooling) < 0.0:
        raise ValueError("mean_undercooling must be nonnegative")
    if not (
        0.0 < float(nc.q_arm_max)
        <= float(nc.q_nucleation_max)
        < float(nc.q_capture_min)
    ):
        raise ValueError(
            "q thresholds must satisfy 0 < q_arm_max <= "
            "q_nucleation_max < q_capture_min"
        )
    return config
