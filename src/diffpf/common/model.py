"""Typed state and fixed model settings used by the two phase-field tasks."""
from typing import NamedTuple
import jax
from diffpf.common.materials import IN718

class GaussianMaterialConfig(NamedTuple):
    L0: float = IN718["L0"]
    Qg: float = IN718["Qg"]
    gas_const: float = IN718["gas_const"]
    melting_temperature: float = IN718["solidus_temperature"]

class GaussianNucleationConfig(NamedTuple):
    liquidus_temperature: float = IN718["liquidus_temperature"]
    solidus_temperature: float = IN718["solidus_temperature"]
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
    orientation_shape_factors: object = None

REFERENCE_M_G = IN718["m_g"]
REFERENCE_KAPPA_G = IN718["kappa_g"]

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

class CompactSphereBank(NamedTuple):
    site_linear_indices: jax.Array
    threshold_uniform: jax.Array
    orientations: jax.Array
    priority: jax.Array
    proposal_count: int
    accepted_count: int
    proposal_density_m3: float
    reference_proposal_density_m3: float
    effective_density_m3: float
    minimum_center_spacing_um: float
