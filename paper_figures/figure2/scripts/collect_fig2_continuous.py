"""Small continuous thermal and PF VJP checks, with no nucleation in PF."""
import json
import numpy as np
from fig2_collect_common import (derivative_metrics, fixed_directions,
                                load_physics, parser, write_csv, write_json)


def main():
    args = parser(__doc__).parse_args()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    directions = fixed_directions(2, 6, 20260915)
    eps = .003
    metadata = dict(seed=20260915, directions=directions.tolist(), epsilon=eps,
        sensitivity_steps=[eps/2, eps, 2*eps], precision="float32",
        thermal=dict(step=4167, input="fractional power perturbations of the first/second 67 emission bins, baseline 150 W",
                     output="mean(T(x)-T(0))/mean(T(0)-300 K)"),
        pf=dict(input="fractional amplitudes of even/odd orientation channels of frozen initial eta",
                output="mean(eta_out(x)^2-eta_out(0)^2)/mean(eta_out(0)^2)",
                advance="one production four-substep PF step, fixed material parameters and uniform cooling background; no event/nucleation call"))
    write_json(args.output_dir / "fig2d_continuous_metadata.json", metadata)
    problem, parameters, _ = load_physics(args)
    metadata["production_commit"] = json.loads(
        (args.frozen / "output/reports/config.json").read_text())["production_commit"]
    metadata["frozen_inputs"] = str(args.frozen / "inputs")
    import jax
    import jax.numpy as jnp
    from src.pf.gaussian_nucleation.compact_sphere.integrator import make_fractional_subcycled_ac_custom_vjp_integrator
    zero = jnp.zeros(2, dtype=jnp.float32)
    temperature = problem["temperature_for_process"]
    bin_groups = jnp.arange(134)//67
    baseline_temperature = temperature(4167, jnp.full(134, 150., dtype=jnp.float32))
    thermal_scale = jnp.mean(baseline_temperature-300.)
    assert float(thermal_scale) > 0

    def thermal(x):
        power = 150.*(1.+x[bin_groups])
        return jnp.mean(temperature(4167, power)-baseline_temperature)/thermal_scale

    eta = jnp.asarray(problem["initial_eta"], dtype=jnp.float32)
    groups = jnp.arange(eta.shape[1]) % 2
    previous = jnp.full(eta.shape[0], float(problem["config"].material.melting_temperature)-20., dtype=jnp.float32)
    following = previous-2.
    integrate = make_fractional_subcycled_ac_custom_vjp_integrator(problem["config"], problem["sphere_config"], parameters)
    pf_base = integrate(eta, previous, following, parameters, jnp.float32(0), jnp.float32(1))
    pf_scale = jnp.mean(pf_base**2)

    def pf(x):
        result = integrate(eta*(1.+x[groups])[None, :], previous, following,
                           parameters, jnp.float32(0), jnp.float32(1))
        return jnp.mean(result**2-pf_base**2)/pf_scale

    metadata.update(shape_zyx=list(problem["shape_zyx"]),
                    thermal_normalization_K=float(thermal_scale), pf_normalization=float(pf_scale),
                    pf_temperature_previous_K=float(previous[0]), pf_temperature_next_K=float(following[0]))
    rows = []
    metadata["results"] = {}
    for name, objective in (("thermal", thermal), ("pf", pf)):
        compiled = jax.jit(objective).lower(zero).compile()
        derivative = jax.jit(jax.value_and_grad(objective)).lower(zero).compile()
        value, gradient = jax.device_get(derivative(zero))
        direct = float(compiled(zero))
        assert np.isfinite(gradient).all()
        np.testing.assert_allclose(value, direct, rtol=1e-5, atol=1e-6)
        fd_values, ad_values = [], []
        for index, direction in enumerate(directions, 1):
            values = {}
            for label, h in (("half", eps/2), ("main", eps), ("double", 2*eps)):
                plus = float(compiled(jnp.asarray(h*direction, dtype=jnp.float32)))
                minus = float(compiled(jnp.asarray(-h*direction, dtype=jnp.float32)))
                values[label] = (plus-minus)/(2*h)
            ad = float(np.asarray(gradient, float)@direction)
            rows.append(dict(module=name, direction_id=index, epsilon=eps,
                             fd=values["main"], ad=ad, fd_half=values["half"], fd_double=values["double"]))
            fd_values.append(values["main"])
            ad_values.append(ad)
        metadata["results"][name] = dict(derivative_metrics(fd_values, ad_values),
            gradient=np.asarray(gradient).tolist(), base_value=float(value),
            relative_l2_error=float(np.linalg.norm(np.asarray(ad_values)-fd_values)/np.linalg.norm(fd_values)))
        print(json.dumps(dict(module=name, result=metadata["results"][name])), flush=True)
    write_csv(args.output_dir / "fig2d_thermal_pf_ad_fd.csv", rows)
    write_json(args.output_dir / "fig2d_continuous_metadata.json", metadata)


if __name__ == "__main__":
    main()
