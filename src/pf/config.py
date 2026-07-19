"""Static model configuration and differentiable physical parameters."""
from typing import NamedTuple


class MaterialConfig(NamedTuple):
    L0: float = 3.5e12
    Qg: float = 1.4e5
    gas_const: float = 8.3
    melting_temperature: float = 1723.0


class NucleationConfig(NamedTuple):
    liquidus_temperature: float | None = None
    sigma_p: float = 0.385
    Qd: float = 140e3
    theta_degrees: float = 4.0
    latent_heat: float = 1.7e9
    effective_site_prefactor: float = 1.25e12
    liquid_q_max: float = 1e-3
    solid_q_min: float = 1.0 - 1e-3
    interface_eps: float = 1e-3
    tau_q: float = 2e-2
    tau_temperature: float = 2.0
    hazard_width: float = 2e-2
    tau_priority: float = 0.1
    nucleus_strength: float = 5.0
    tau_phys: float = 1.0
    tau_log_cap: float = 1.0
    max_log_events: float = 80.0
    eps_probability: float = 1e-8
    eps_orientation: float = 1e-8
    eps_temperature: float = 1e-6


class ModelConfig(NamedTuple):
    grid_shape: tuple[int, int, int]
    spacing: tuple[float, float, float]
    dt: float
    num_orientations: int
    material: MaterialConfig = MaterialConfig()
    nucleation: NucleationConfig = NucleationConfig()
    anisotropy_epsilon: float = 1.0


class ModelParameters(NamedTuple):
    m_g: float = 2.4e-4
    kappa_g: float = 2.77e-9
    rate_scale: float = 1e-3
    anisotropy_epsilon: float | None = None
