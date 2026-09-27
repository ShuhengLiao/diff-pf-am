"""Calibrate IN718 m_g and kappa_g using the frozen beta=20 WD objective."""
import argparse
import json
import os
from pathlib import Path

from diffpf.tasks.phasefield_calibration import settings as s


def material_from_u(u):
    import jax.numpy as jnp
    from diffpf.common.materials import IN718
    u = jnp.asarray(u, jnp.float32)
    bounds = jnp.asarray(s.RATIO_BOUNDS, jnp.float32)
    exponent = jnp.log(bounds[:, 0]) + u * jnp.log(bounds[:, 1] / bounds[:, 0])
    return jnp.asarray([IN718["m_g"], IN718["kappa_g"]], jnp.float32) * jnp.exp(exponent)


def build_problem(inputs, orientations, thermal_parameters=s.THERMAL_PARAMETERS):
    import jax
    import jax.numpy as jnp
    from diffpf.common.io import load_bank
    from diffpf.common.materials import IN718 as m
    from diffpf.common.model import (GaussianModelConfig, GaussianMaterialConfig,
        GaussianNucleationConfig, CompactSphereConfig, CompactSphereParameters)
    from diffpf.common.thermal import make_get_T

    config = GaussianModelConfig(s.SHAPE_ZYX, s.SPACING_MM, s.DT, s.NUM_ORIENTATIONS,
        material=GaussianMaterialConfig(m["L0"], m["Qg"], m["gas_const"], m["solidus_temperature"]),
        nucleation=GaussianNucleationConfig(liquidus_temperature=m["liquidus_temperature"],
                                          solidus_temperature=m["solidus_temperature"]),
        anisotropy_epsilon=s.ANISOTROPY, orientation_shape_factors=orientations["shape_factors"])
    temperature = make_get_T(inputs["centroids"], s.POWER_W, s.VELOCITY_MM_S,
        alpha=m["thermal_diffusivity"], rho=m["density"], cp=m["heat_capacity"],
        total_time=1.5e-3, t_off=1.5e-3, dt=s.DT, integral_steps=100,
        z_surface=.2, y_track=.1, x_start=-.1, T0=300., T_cap=2000.)

    def temperature_at_step(step, process):
        return temperature(jnp.asarray(step, jnp.float32) * jnp.float32(s.DT), *process)

    parameters = CompactSphereParameters(m_g=jnp.float32(m["m_g"]), kappa_g=jnp.float32(m["kappa_g"]),
        kinetic_scale=1., mean_undercooling_K=s.MEAN_UNDERCOOLING_K,
        std_undercooling_K=s.STD_UNDERCOOLING_K, anisotropy_epsilon=None)
    return dict(config=config, sphere_config=CompactSphereConfig(
        radius_um=s.RADIUS_UM, interface_width_um=s.INTERFACE_WIDTH_UM, ac_substeps=4),
        bank=load_bank(inputs), shape_zyx=s.SHAPE_ZYX,
        initial_eta=jax.nn.one_hot(jnp.asarray(inputs["initial_orientation_indices"]),
                                  s.NUM_ORIENTATIONS, dtype=jnp.float32),
        parameters=parameters, temperature_for_process=temperature_at_step)


def observation(eta, mask):
    import jax.numpy as jnp
    from diffpf.common.observation import soft_boundary_from_eta, EDGE_CENTERED_RENDERER
    image = soft_boundary_from_eta(eta, beta=s.BETA, eps=1e-3,
                                   boundary_renderer=EDGE_CENTERED_RENDERER)
    image = jnp.flip(image, axis=0)
    r0, r1, c0, c1 = s.BBOX
    return image[r0:r1, c0:c1] * jnp.asarray(mask, jnp.float32)


def build_calls(problem, visual, mask, thermal_parameters, *, n_steps=s.N_STEPS):
    import jax
    import jax.numpy as jnp
    from diffpf.common.solver import make_hard_v2_backward_forward

    forward = make_hard_v2_backward_forward(problem, n_steps=n_steps, capacity=s.CAPACITY,
        backward_kind="time_only", q_occ_max=.1, remat_mode="three_level",
        remat_inner_steps=s.REMAT_INNER_STEPS, remat_chunks_per_block=s.REMAT_CHUNKS_PER_BLOCK,
        pf_integrator="custom_vjp", fixed_pf_parameters=problem["parameters"])
    process = jnp.asarray(thermal_parameters, jnp.float32)

    def pf_to_yz(material):
        parameters = problem["parameters"]._replace(m_g=material[0], kappa_g=material[1])
        result = forward(process, parameters)
        eta = result["eta"].reshape(100, 100, 100, 30)[:, :, 50, :]
        aux = {name: result[name] for name in
               ("finite", "overflow_count", "invalid_time_count", "ordering_error_count", "blocked")}
        aux.update(fired=result["state"].fired, resolved=result["state"].resolved,
                   eligible=result["state"].melt_peak_margin_K >= 0)
        return eta, aux

    def image_loss(eta):
        return visual.loss(observation(eta, mask)[None])[0]

    def f(material):
        eta, aux = pf_to_yz(material)
        return image_loss(eta), aux

    def g(material):
        eta, pullback, aux = jax.vjp(pf_to_yz, material, has_aux=True)
        value, eta_gradient = jax.value_and_grad(image_loss)(eta)
        gradient = pullback(eta_gradient)[0]
        # Retain the production diagnostic in this graph. Adding another boundary
        # output changes XLA fusion and can change the last FP32 gradient bits.
        raw_gradient = eta_gradient * s.WD0
        scale = jnp.max(jnp.abs(raw_gradient))
        norm = scale * jnp.sqrt(jnp.sum(jnp.square(raw_gradient / jnp.where(scale > 0, scale, 1.))))
        return (value, dict(aux, eta_yz=eta, renderer_gradient_l2=norm)), gradient

    return jax.jit(f), jax.jit(g)


def run(args):
    # Match the production import order of PETSc and JAX shared libraries.
    from diffpf.common.tao import require_petsc
    require_petsc()
    import jax
    import numpy as np
    from diffpf.common.io import read_npz, verify_inputs, sha256, require_fp32
    from diffpf.common.wd import WassersteinLoss
    from diffpf.common.optimization import run_tao

    require_fp32(gpu=True)
    records = verify_inputs(args.input_dir)
    data = read_npz(args.input_dir / "fixed_inputs.npz")
    orientations = read_npz(args.input_dir / "orientations.npz")
    if data["initial_orientation_indices"].shape != (1000000,) or data["centroids"].shape != (1000000, 3):
        raise ValueError("Frozen IN718 input shape differs")
    thermal = s.THERMAL_PARAMETERS
    if args.thermal_parameters:
        thermal = tuple(json.loads(args.thermal_parameters.read_text())["parameters"])
        if len(thermal) != 3 or not np.isfinite(thermal).all():
            raise ValueError("Expected three finite thermal parameters")
    problem = build_problem(data, orientations, thermal)
    visual = WassersteinLoss(data["target_boundary"][None], args.weights,
        scales=dict(wd0=s.WD0, density0=1.), density_enabled=False, vertical_flip=False)
    f, g = build_calls(problem, visual, data["mask"], thermal)
    bounds = np.asarray(s.RATIO_BOUNDS, np.float32)
    q0 = ((np.log(np.ones(2, np.float32)) - np.log(bounds[:, 0])) /
          np.log(bounds[:, 1]/bounds[:, 0])).astype(np.float32)

    def forward(q):
        return f(material_from_u(q))

    def value_and_grad(q):
        material = material_from_u(q)
        (value, aux), physical = jax.device_get(g(material))
        # Preserve the production host-side chain rule and FP32 multiplication order.
        gradient = np.asarray(material, np.float32) * np.asarray(physical, np.float32)
        gradient = gradient * np.log(bounds[:, 1]/bounds[:, 0])
        return (value, aux), gradient

    def state_fields(q, aux):
        return dict(eta_slice=aux["eta_yz"], boundary=np.asarray(observation(aux["eta_yz"], data["mask"])),
            target_boundary=data["target_boundary"], material=np.asarray(material_from_u(q)),
            colors=orientations["ipf_z_colors"], mask=data["mask"], bbox=np.asarray(s.BBOX),
            section=np.array("yz"), extent_um=np.array([0., 200., 0., 200.]))

    experiment = dict(name="phasefield_calibration", input_files=records, weights_sha256=sha256(args.weights),
        settings={k: v for k, v in vars(s).items() if k.isupper()}, thermal_parameters=thermal)
    return run_tao(forward, value_and_grad, q0, s.WD0, args.output_dir, experiment,
                   state_fields, max_updates=args.max_updates, restart=args.restart,
                   initial_line_search_step=.1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-updates", type=int, default=s.MAX_UPDATES)
    parser.add_argument("--restart", type=Path)
    parser.add_argument("--thermal-parameters", type=Path)
    args = parser.parse_args()
    if args.max_updates < 0:
        parser.error("--max-updates must be nonnegative")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    run(args)


if __name__ == "__main__":
    main()
