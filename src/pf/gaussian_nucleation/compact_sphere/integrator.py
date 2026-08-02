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
