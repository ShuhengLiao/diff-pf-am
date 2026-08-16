"""Subcycled Allen-Cahn integration with separated kinetic scaling."""
import jax
import jax.numpy as jnp

from src.pf.allen_cahn import make_allen_cahn_rhs


def make_subcycled_ac_integrator(model_config, sphere_config):
    rhs = make_allen_cahn_rhs(model_config)
    substeps = int(sphere_config.ac_substeps)
    dt_sub = float(model_config.dt) / substeps

    def integrate(
        eta,
        temperature_previous,
        temperature_next,
        parameters,
    ):
        temperature_previous_flat = jnp.asarray(
            jnp.reshape(temperature_previous, (-1,)), dtype=eta.dtype
        )
        temperature_next_flat = jnp.asarray(
            jnp.reshape(temperature_next, (-1,)), dtype=eta.dtype
        )
        dt_sub_value = jnp.asarray(dt_sub, dtype=eta.dtype)
        kinetic_scale = jnp.asarray(
            parameters.kinetic_scale, dtype=eta.dtype
        )

        def one_substep(index, values):
            fraction = (
                jnp.asarray(index, dtype=values.dtype) + 0.5
            ) / substeps
            temperature_sub = temperature_previous_flat + fraction * (
                temperature_next_flat - temperature_previous_flat
            )
            return values + (
                dt_sub_value
                * kinetic_scale
                * rhs(values, temperature_sub, parameters)
            )

        return jax.lax.fori_loop(0, substeps, one_substep, eta)

    return integrate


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
        temperature_previous_flat = jnp.asarray(
            jnp.reshape(temperature_previous, (-1,)), dtype=eta.dtype
        )
        temperature_next_flat = jnp.asarray(
            jnp.reshape(temperature_next, (-1,)), dtype=eta.dtype
        )
        start = jnp.asarray(fraction_start, dtype=eta.dtype)
        end = jnp.asarray(fraction_end, dtype=eta.dtype)
        dt_value = jnp.asarray(dt, dtype=eta.dtype)
        kinetic_scale = jnp.asarray(parameters.kinetic_scale, dtype=eta.dtype)
        substeps_value = jnp.asarray(substeps, dtype=eta.dtype)

        def one_substep(index, values):
            lower = jnp.asarray(index, dtype=eta.dtype) / substeps_value
            upper = (
                jnp.asarray(index, dtype=eta.dtype) + 1.0
            ) / substeps_value
            segment_start = jnp.maximum(start, lower)
            segment_end = jnp.minimum(end, upper)
            duration_fraction = jnp.maximum(
                segment_end - segment_start,
                jnp.asarray(0.0, dtype=eta.dtype),
            )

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

            return jax.lax.cond(duration_fraction > 0.0, advance, lambda x: x, values)

        return jax.lax.fori_loop(0, substeps, one_substep, eta)

    return integrate
