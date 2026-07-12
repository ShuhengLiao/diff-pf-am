"""Differentiable phase-field solver with hard-forward nucleation."""

__all__ = [
    "ModelConfig",
    "ModelParameters",
    "initialize_state",
    "make_simulator",
    "phase_field_step",
]


def __getattr__(name):
    if name in ("ModelConfig", "ModelParameters"):
        from src.pf import config

        return getattr(config, name)
    if name in ("initialize_state", "make_simulator", "phase_field_step"):
        from src.pf import solver

        return getattr(solver, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
