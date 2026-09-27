"""Shared SS316L forward calculation for Recover and Sandwich."""
import numpy as np


def build_problem(data, orientations):
    import jax
    import jax.numpy as jnp
    from diffpf.common.materials import SS316L as m
    from diffpf.common.model import (GaussianModelConfig, GaussianMaterialConfig,
        GaussianNucleationConfig, CompactSphereConfig, CompactSphereParameters)
    from diffpf.common.io import load_bank
    from diffpf.common.thermal import make_differentiable_temperature

    shape = (50, 100, 260)
    if data["initial_orientation_indices"].shape != (1300000,) or data["centroids"].shape != (1300000, 3):
        raise ValueError("Expected the frozen 520 x 200 x 100 um design inputs")
    config = GaussianModelConfig(shape, (.002, .002, .002), 2e-7, 20,
        material=GaussianMaterialConfig(m["L0"], m["Qg"], m["gas_const"], m["liquidus_temperature"]),
        nucleation=GaussianNucleationConfig(liquidus_temperature=m["liquidus_temperature"],
                                          solidus_temperature=m["solidus_temperature"]),
        anisotropy_epsilon=0., orientation_shape_factors=orientations["shape_factors"])
    parameters = CompactSphereParameters(m_g=m["m_g"], kappa_g=m["kappa_g"], kinetic_scale=1.,
        mean_undercooling_K=8., std_undercooling_K=4., anisotropy_epsilon=0.)
    temperature = make_differentiable_temperature(data["centroids"], 134,
        kernel="separable", shape_zyx=shape, fixed_velocity_mm_per_s=700.)
    return dict(config=config, sphere_config=CompactSphereConfig(radius_um=2., interface_width_um=4., ac_substeps=4),
        bank=load_bank(data), shape_zyx=shape,
        initial_eta=jax.nn.one_hot(jnp.asarray(data["initial_orientation_indices"]), 20, dtype=jnp.float32),
        parameters=parameters, temperature_for_process=temperature)


def original_crossing_fraction(g0, g1):
    """Design used this expression before the IN718 endpoint-rounding repair."""
    return -g0 / (g1 - g0)


def build_calls(problem, visual, *, n_steps, basis, beta, inner_steps, chunks_per_block):
    import jax
    import jax.numpy as jnp
    from diffpf.common.control import power_from_q
    from diffpf.common.integrator import make_fixed_material_integrator
    from diffpf.common.observation import soft_boundary_from_eta, EDGE_CENTERED_RENDERER
    from diffpf.common.solver import make_hard_v2_backward_forward

    primal = make_hard_v2_backward_forward(problem, n_steps=n_steps, capacity=16,
        backward_kind="time_only", q_occ_max=.1, remat_mode="three_level",
        remat_chunk_steps=320, remat_inner_steps=inner_steps,
        remat_chunks_per_block=chunks_per_block, pf_integrator="custom_vjp",
        fixed_pf_parameters=problem["parameters"], integrator_factory=make_fixed_material_integrator,
        crossing_fraction=original_crossing_fraction, skip_empty_steps=False)
    basis = jnp.asarray(basis)
    forward = jax.jit(lambda power: primal(power, problem["parameters"]))
    target_boundary = jnp.asarray(visual.target_boundary[0])

    def objective(q):
        power = power_from_q(basis, q)
        result = forward(power)
        eta = result["eta"].reshape(50, 100, 260, 20)[:, 50]
        boundary = soft_boundary_from_eta(eta, beta=beta, eps=1e-3,
                                          boundary_renderer=EDGE_CENTERED_RENDERER)
        value, terms = visual.loss(boundary[None])
        # Keep the production JIT outputs and nested forward call. Removing an
        # auxiliary output can change XLA fusion and the last gradient bits.
        return value, dict(**terms, eta=result["eta"], power_W=power, boundary_full=boundary,
            objective_boundary_mse=jnp.mean((boundary-target_boundary)**2),
            fired=result["state"].fired, blocked=result["blocked"],
            maximum_opportunities=result["maximum_opportunities"],
            **{name: result[name] for name in
               ("finite", "overflow_count", "invalid_time_count", "ordering_error_count")})

    f = jax.jit(objective)
    g = jax.jit(jax.value_and_grad(objective, has_aux=True))

    def compact(value_aux):
        value, original = value_aux
        aux = dict(original)
        aux["eta_slice"] = aux.pop("eta").reshape(50,100,260,20)[:,50]
        aux["boundary"] = aux.pop("boundary_full")
        return value, aux

    def gradient(q):
        value_aux, grad = g(q)
        return compact(value_aux), grad

    return lambda q: compact(f(q)), gradient


def section_temperature_maximum(centroids, n_steps):
    """A separate temperature-only pass for saved morphology display masks."""
    import jax
    import jax.numpy as jnp
    from diffpf.common.thermal import make_differentiable_temperature

    points = centroids.reshape(50, 100, 260, 3)[:, 50:51].reshape(-1, 3)
    temperature = make_differentiable_temperature(points, 134, kernel="separable",
        shape_zyx=(50, 1, 260), fixed_velocity_mm_per_s=700.)

    @jax.jit
    def maximum(power):
        initial = temperature(0, power).reshape(-1)
        return jax.lax.fori_loop(1, n_steps + 1, lambda step, carry:
            jnp.maximum(carry, temperature(step, power).reshape(-1)), initial).reshape(50, 260)

    return maximum


def saved_state_fields(aux, target, colors, maximum_temperature):
    return dict(eta_slice=np.asarray(aux["eta_slice"]), boundary=np.asarray(aux["boundary"]),
        power_W=np.asarray(aux["power_W"]), target_boundary=target["boundary"], colors=colors,
        maximum_temperature_xz=maximum_temperature,
        melted_mask=np.asarray(maximum_temperature) >= 1723., section=np.array("xz"),
        extent_um=np.array([0., 520., 0., 100.]))
