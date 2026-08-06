"""Isolated SS316L Gaussian-CET design-stage package."""


__all__ = [
    "PAPER_RECONSTRUCTED_AK075",
    "SIM_TO_REAL_CODE_EFFECTIVE",
    "build_phase1_case",
    "build_grid_case",
    "parameter_set",
    "strict_cet_metrics",
]


def __getattr__(name):
    if name in (
        "PAPER_RECONSTRUCTED_AK075",
        "SIM_TO_REAL_CODE_EFFECTIVE",
        "parameter_set",
    ):
        from src.pf.ss316l_design import parameters

        return getattr(parameters, name)
    if name == "build_phase1_case":
        from src.pf.ss316l_design.problem import build_phase1_case

        return build_phase1_case
    if name == "build_grid_case":
        from src.pf.ss316l_design.problem import build_grid_case

        return build_grid_case
    if name == "strict_cet_metrics":
        from src.pf.ss316l_design.metrics import strict_cet_metrics

        return strict_cet_metrics
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
