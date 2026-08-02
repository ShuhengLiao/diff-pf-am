"""JAX state and diagnostics for Gaussian diffuse-sphere nucleation."""
from typing import NamedTuple

import jax


class DiffuseSphereHardLifecycleState(NamedTuple):
    armed: jax.Array
    implanted: jax.Array
    captured: jax.Array


class DiffuseSphereSoftLifecycleState(NamedTuple):
    activation_prev: jax.Array
    captured_soft: jax.Array


class DiffuseSpherePFState(NamedTuple):
    eta: jax.Array
    temperature_prev: jax.Array
    hard: DiffuseSphereHardLifecycleState
    soft: DiffuseSphereSoftLifecycleState


class DiffuseSphereThresholdDiagnostics(NamedTuple):
    armed_hard: jax.Array
    candidate_hard: jax.Array
    raw_gaussian_trigger: jax.Array
    implant_event_hard: jax.Array
    implant_event_soft: jax.Array
    captured_now: jax.Array


class DiffuseSphereImplantationDiagnostics(NamedTuple):
    contribution: jax.Array
    coverage: jax.Array
    candidate_mass: jax.Array
    candidate_norm: jax.Array
    occupancy_hard: jax.Array
    occupancy_soft: jax.Array
    implantation_support_hard: jax.Array
    overlap_hard: jax.Array
    q_after: jax.Array


class DiffuseSphereStepDiagnostics(NamedTuple):
    q_before: jax.Array
    threshold: DiffuseSphereThresholdDiagnostics
    implantation: DiffuseSphereImplantationDiagnostics
