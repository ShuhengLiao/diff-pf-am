"""Unmodified 0eae814 fixed-parameter VJP, retained only for regression tests."""
import jax
import jax.numpy as jnp
from src.pf.allen_cahn import make_allen_cahn_rhs
from src.pf.gaussian_nucleation.compact_sphere.integrator import (
    _fractional_allen_cahn_substep, _fractional_subcycled_ac_baseline,
)

def make_fractional_subcycled_ac_custom_vjp_integrator(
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
