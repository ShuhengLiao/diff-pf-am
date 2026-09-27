"""Subcycled Allen-Cahn integration with separated kinetic scaling."""
import jax
import jax.numpy as jnp

from diffpf.common.phase_field import make_allen_cahn_rhs


def _fractional_allen_cahn_substep(
    index,
    eta,
    temperature_previous_flat,
    temperature_next_flat,
    parameters,
    fraction_start,
    fraction_end,
    *,
    rhs,
    substeps,
    dt,
):
    """Advance one fixed-grid fractional Allen-Cahn substep."""
    substeps_value = jnp.asarray(substeps, dtype=eta.dtype)
    lower = jnp.asarray(index, dtype=eta.dtype) / substeps_value
    upper = (jnp.asarray(index, dtype=eta.dtype) + 1.0) / substeps_value
    segment_start = jnp.maximum(fraction_start, lower)
    segment_end = jnp.minimum(fraction_end, upper)
    duration_fraction = jnp.maximum(
        segment_end - segment_start,
        jnp.asarray(0.0, dtype=eta.dtype),
    )
    dt_value = jnp.asarray(dt, dtype=eta.dtype)
    kinetic_scale = jnp.asarray(parameters.kinetic_scale, dtype=eta.dtype)

    def advance(current):
        midpoint = 0.5 * (segment_start + segment_end)
        temperature_sub = temperature_previous_flat + midpoint * (
            temperature_next_flat - temperature_previous_flat
        )
        return current + (
            duration_fraction
            * dt_value
            * kinetic_scale
            * rhs(current, temperature_sub, parameters)
        )

    return jax.lax.cond(
        duration_fraction > 0.0,
        advance,
        lambda current: current,
        eta,
    )


def _fractional_subcycled_ac_baseline(
    eta,
    temperature_previous,
    temperature_next,
    parameters,
    fraction_start,
    fraction_end,
    *,
    rhs,
    substeps,
    dt,
):
    """Undecorated baseline for the production fractional PF advance."""
    temperature_previous_flat = jnp.asarray(
        jnp.reshape(temperature_previous, (-1,)), dtype=eta.dtype
    )
    temperature_next_flat = jnp.asarray(
        jnp.reshape(temperature_next, (-1,)), dtype=eta.dtype
    )
    start = jnp.asarray(fraction_start, dtype=eta.dtype)
    end = jnp.asarray(fraction_end, dtype=eta.dtype)

    def one_substep(index, values):
        return _fractional_allen_cahn_substep(
            index,
            values,
            temperature_previous_flat,
            temperature_next_flat,
            parameters,
            start,
            end,
            rhs=rhs,
            substeps=substeps,
            dt=dt,
        )

    with jax.named_scope("pf_primal"):
        return jax.lax.fori_loop(0, substeps, one_substep, eta)


def make_fractional_subcycled_ac_integrator(model_config, sphere_config):
    """Integrate one fraction of a production step on its original substep grid."""
    rhs = make_allen_cahn_rhs(model_config)
    substeps = int(sphere_config.ac_substeps)
    dt = float(model_config.dt)

    def integrate(
        eta,
        temperature_previous,
        temperature_next,
        parameters,
        fraction_start,
        fraction_end,
    ):
        return _fractional_subcycled_ac_baseline(
            eta,
            temperature_previous,
            temperature_next,
            parameters,
            fraction_start,
            fraction_end,
            rhs=rhs,
            substeps=substeps,
            dt=dt,
        )

    return integrate


def make_fractional_subcycled_ac_custom_vjp_integrator(
    model_config,
    sphere_config,
    fixed_parameters,
):
    """Production four-substep VJP with dynamic m_g and kappa_g.

    The third factory argument remains for existing design callers. Runtime
    parameters are authoritative; other parameter gradients remain unsupported.
    """
    del fixed_parameters
    rhs = make_allen_cahn_rhs(model_config)
    substeps = int(sphere_config.ac_substeps)
    if substeps != 4:
        raise ValueError("C1 custom VJP requires four Allen-Cahn substeps")
    dt = float(model_config.dt)

    @jax.custom_vjp
    def integrate(
        eta,
        temperature_previous,
        temperature_next,
        parameters,
        fraction_start,
        fraction_end,
    ):
        return _fractional_subcycled_ac_baseline(
            eta,
            temperature_previous,
            temperature_next,
            parameters,
            fraction_start,
            fraction_end,
            rhs=rhs,
            substeps=substeps,
            dt=dt,
        )

    def integrate_forward(
        eta,
        temperature_previous,
        temperature_next,
        parameters,
        fraction_start,
        fraction_end,
    ):
        output = _fractional_subcycled_ac_baseline(
            eta,
            temperature_previous,
            temperature_next,
            parameters,
            fraction_start,
            fraction_end,
            rhs=rhs,
            substeps=substeps,
            dt=dt,
        )
        residual = (
            eta,
            temperature_previous,
            temperature_next,
            fraction_start,
            fraction_end,
            parameters,
        )
        return output, residual

    def integrate_backward(residual, output_cotangent):
        (
            eta,
            temperature_previous,
            temperature_next,
            fraction_start,
            fraction_end,
            parameters,
        ) = residual
        temperature_previous_flat = jnp.asarray(
            jnp.reshape(temperature_previous, (-1,)), dtype=eta.dtype
        )
        temperature_next_flat = jnp.asarray(
            jnp.reshape(temperature_next, (-1,)), dtype=eta.dtype
        )
        start = jnp.asarray(fraction_start, dtype=eta.dtype)
        end = jnp.asarray(fraction_end, dtype=eta.dtype)

        with jax.named_scope("pf_primal_rebuild"):
            pullbacks = []
            current = eta
            for index in range(substeps):
                def one_substep(
                    current_eta,
                    current_previous,
                    current_next,
                    current_start,
                    current_end,
                    material_pair,
                ):
                    return _fractional_allen_cahn_substep(
                        index,
                        current_eta,
                        current_previous,
                        current_next,
                        parameters._replace(m_g=material_pair[0], kappa_g=material_pair[1]),
                        current_start,
                        current_end,
                        rhs=rhs,
                        substeps=substeps,
                        dt=dt,
                    )

                current, pullback = jax.vjp(
                    one_substep,
                    current,
                    temperature_previous_flat,
                    temperature_next_flat,
                    start,
                    end,
                    (parameters.m_g, parameters.kappa_g),
                )
                pullbacks.append(pullback)

        with jax.named_scope("pf_reverse"):
            eta_cotangent = output_cotangent
            previous_cotangent = jnp.zeros_like(temperature_previous_flat)
            next_cotangent = jnp.zeros_like(temperature_next_flat)
            start_cotangent = jnp.zeros_like(start)
            end_cotangent = jnp.zeros_like(end)
            material_cotangent = (jnp.zeros_like(parameters.m_g), jnp.zeros_like(parameters.kappa_g))
            for pullback in reversed(pullbacks):
                (
                    eta_cotangent,
                    previous_add,
                    next_add,
                    start_add,
                    end_add,
                    material_add,
                ) = pullback(eta_cotangent)
                previous_cotangent = previous_cotangent + previous_add
                next_cotangent = next_cotangent + next_add
                start_cotangent = start_cotangent + start_add
                end_cotangent = end_cotangent + end_add
                material_cotangent = jax.tree_util.tree_map(
                    lambda a, b: a + b, material_cotangent, material_add)

        return (
            eta_cotangent,
            jnp.reshape(previous_cotangent, temperature_previous.shape),
            jnp.reshape(next_cotangent, temperature_next.shape),
            jax.tree_util.tree_map(jnp.zeros_like, parameters)._replace(
                m_g=material_cotangent[0], kappa_g=material_cotangent[1]),
            start_cotangent,
            end_cotangent,
        )

    integrate.defvjp(integrate_forward, integrate_backward)
    return integrate


def make_fixed_material_integrator(
    model_config,
    sphere_config,
    fixed_parameters,
):
    """Use an exact custom VJP for the fixed-parameter four-substep advance."""
    rhs = make_allen_cahn_rhs(model_config)
    substeps = int(sphere_config.ac_substeps)
    if substeps != 4:
        raise ValueError("C1 custom VJP requires four Allen-Cahn substeps")
    dt = float(model_config.dt)

    @jax.custom_vjp
    def integrate(
        eta,
        temperature_previous,
        temperature_next,
        parameters,
        fraction_start,
        fraction_end,
    ):
        del parameters
        return _fractional_subcycled_ac_baseline(
            eta,
            temperature_previous,
            temperature_next,
            fixed_parameters,
            fraction_start,
            fraction_end,
            rhs=rhs,
            substeps=substeps,
            dt=dt,
        )

    def integrate_forward(
        eta,
        temperature_previous,
        temperature_next,
        parameters,
        fraction_start,
        fraction_end,
    ):
        del parameters
        output = _fractional_subcycled_ac_baseline(
            eta,
            temperature_previous,
            temperature_next,
            fixed_parameters,
            fraction_start,
            fraction_end,
            rhs=rhs,
            substeps=substeps,
            dt=dt,
        )
        residual = (
            eta,
            temperature_previous,
            temperature_next,
            fraction_start,
            fraction_end,
        )
        return output, residual

    def integrate_backward(residual, output_cotangent):
        (
            eta,
            temperature_previous,
            temperature_next,
            fraction_start,
            fraction_end,
        ) = residual
        temperature_previous_flat = jnp.asarray(
            jnp.reshape(temperature_previous, (-1,)), dtype=eta.dtype
        )
        temperature_next_flat = jnp.asarray(
            jnp.reshape(temperature_next, (-1,)), dtype=eta.dtype
        )
        start = jnp.asarray(fraction_start, dtype=eta.dtype)
        end = jnp.asarray(fraction_end, dtype=eta.dtype)

        with jax.named_scope("pf_primal_rebuild"):
            pullbacks = []
            current = eta
            for index in range(substeps):
                def one_substep(
                    current_eta,
                    current_previous,
                    current_next,
                    current_start,
                    current_end,
                ):
                    return _fractional_allen_cahn_substep(
                        index,
                        current_eta,
                        current_previous,
                        current_next,
                        fixed_parameters,
                        current_start,
                        current_end,
                        rhs=rhs,
                        substeps=substeps,
                        dt=dt,
                    )

                current, pullback = jax.vjp(
                    one_substep,
                    current,
                    temperature_previous_flat,
                    temperature_next_flat,
                    start,
                    end,
                )
                pullbacks.append(pullback)

        with jax.named_scope("pf_reverse"):
            eta_cotangent = output_cotangent
            previous_cotangent = jnp.zeros_like(temperature_previous_flat)
            next_cotangent = jnp.zeros_like(temperature_next_flat)
            start_cotangent = jnp.zeros_like(start)
            end_cotangent = jnp.zeros_like(end)
            for pullback in reversed(pullbacks):
                (
                    eta_cotangent,
                    previous_add,
                    next_add,
                    start_add,
                    end_add,
                ) = pullback(eta_cotangent)
                previous_cotangent = previous_cotangent + previous_add
                next_cotangent = next_cotangent + next_add
                start_cotangent = start_cotangent + start_add
                end_cotangent = end_cotangent + end_add

        return (
            eta_cotangent,
            jnp.reshape(previous_cotangent, temperature_previous.shape),
            jnp.reshape(next_cotangent, temperature_next.shape),
            None,
            start_cotangent,
            end_cotangent,
        )

    integrate.defvjp(integrate_forward, integrate_backward)
    return integrate
