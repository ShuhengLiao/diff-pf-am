"""AM-Bench case-0 builder for Gaussian diffuse spheres."""
from src.pf.gaussian_nucleation.ambbench_case0 import (
    N_STEPS,
    build_gaussian_case0_problem,
)
from src.pf.gaussian_nucleation.diffuse_sphere.config import (
    GaussianDiffuseSphereConfig,
)


def build_gaussian_diffuse_sphere_case0_problem(
    n_steps=N_STEPS,
    chunk=75,
    bank_seed=0,
    sphere_config=GaussianDiffuseSphereConfig(),
):
    return build_gaussian_case0_problem(
        n_steps=n_steps,
        chunk=chunk,
        bank_seed=bank_seed,
        implantation="diffuse_sphere",
        diffuse_sphere_config=sphere_config,
    )
