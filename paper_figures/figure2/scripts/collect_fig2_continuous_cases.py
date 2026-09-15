"""One preselected thermal or continuous-PF state, six fixed directions."""
import json
from pathlib import Path
import numpy as np
from fig2_collect_common import parser, load_physics, write_json, write_csv, derivative_metrics
from fig2_case_inputs import load_fixture

CASES = ('thermal_heating', 'thermal_peak', 'thermal_cooling', 'pf_evolved', 'pf_multistep')


def main():
    cli = parser(__doc__)
    cli.add_argument('--protocol', type=Path, required=True)
    cli.add_argument('--case', choices=CASES, required=True)
    args = cli.parse_args()
    args.output_dir = args.output_dir.resolve()
    protocol = json.loads(args.protocol.resolve().read_text())
    assert protocol['status'] == 'complete'
    args.output_dir.mkdir(parents=True, exist_ok=False)
    directions = np.asarray(protocol['d_directions'])
    eps = protocol['epsilon']
    module = args.case.split('_')[0]
    metadata = dict(case_id=args.case, module=module, directions=directions.tolist(), epsilon=eps,
                    sensitivity_direction_ids=protocol['d_sensitivity_ids'],
                    production_commit=protocol['production_commit'], finite=True)
    meta_path = args.output_dir/'metadata.json'
    write_json(meta_path, metadata)
    problem, parameters, _ = load_physics(args)
    import jax
    import jax.numpy as jnp
    zero = jnp.zeros(2, dtype=jnp.float32)
    temperature = problem['temperature_for_process']
    power = jnp.full(134,150.,dtype=jnp.float32)
    if module == 'thermal':
        step = protocol['thermal_steps'][args.case.removeprefix('thermal_')]
        xyz = np.asarray(problem['centroids'])*1000.
        roi = jnp.asarray(np.flatnonzero(np.all((xyz >= [240,80,80]) & (xyz <= [280,120,100]), axis=1)))
        groups = jnp.arange(134)//67
        baseline = temperature(step, power)[roi]
        scale = jnp.mean(baseline-300.)
        assert float(scale) > 0
        def objective(x):
            return jnp.mean(temperature(step,150.*(1.+x[groups]))[roi]-baseline)/scale
        metadata.update(step=step, normalization_K=float(scale), roi_um=protocol['roi_um'],
                        input='fractional power amplitudes of first/second 67 bins',
                        output='mean ROI temperature change / baseline mean ROI temperature rise')
    else:
        incoming, _, step = load_fixture(protocol['fixtures'][args.case]['path'], problem)
        eta = incoming[0]
        from src.pf.gaussian_nucleation.compact_sphere.integrator import make_fractional_subcycled_ac_custom_vjp_integrator
        integrate = make_fractional_subcycled_ac_custom_vjp_integrator(problem['config'],problem['sphere_config'],parameters)
        steps = 1 if args.case == 'pf_evolved' else 32
        def advance(values, index):
            previous = temperature(index,power)
            following = temperature(index+1,power)
            return integrate(values,previous,following,parameters,jnp.float32(0),jnp.float32(1)),None
        def propagate(values):
            return jax.lax.scan(jax.checkpoint(advance),values,jnp.arange(step,step+steps))[0]
        baseline = jax.jit(propagate)(eta)
        baseline.block_until_ready()
        scale = jnp.mean(baseline**2)
        assert float(scale) > 0
        if args.case == 'pf_evolved':
            previous, following = temperature(step,power),temperature(step+1,power)
            def objective(x):
                result = integrate(eta,previous+x[0]*(previous-300.),following+x[1]*(following-300.),
                                   parameters,jnp.float32(0),jnp.float32(1))
                return jnp.mean(result**2-baseline**2)/scale
            input_description = 'fractional temperature rise amplitudes of previous/next nonuniform fields'
        else:
            groups = jnp.arange(eta.shape[1]) % 2
            def objective(x):
                result = propagate(eta*(1.+x[groups])[None,:])
                return jnp.mean(result**2-baseline**2)/scale
            input_description = 'fractional amplitudes of even/odd incoming eta orientation channels'
        metadata.update(step=step, steps=steps, normalization=float(scale), input=input_description,
                        output='mean eta_out squared change / baseline mean eta_out squared',
                        nucleation_in_validation_window=False)
    write_json(meta_path, metadata)
    forward = jax.jit(objective).lower(zero).compile()
    adjoint = jax.jit(jax.value_and_grad(objective)).lower(zero).compile()
    value, gradient = jax.device_get(adjoint(zero))
    np.testing.assert_allclose(value,float(forward(zero)),rtol=1e-5,atol=1e-6)
    assert np.isfinite(gradient).all() and np.isfinite(value)
    rows=[]
    for i,direction in enumerate(directions,1):
        values={}
        scales=[('main',eps)]
        if i in protocol['d_sensitivity_ids']:
            scales += [('half',eps/2),('double',eps*2)]
        for label,h in scales:
            plus=float(forward(jnp.asarray(h*direction,dtype=jnp.float32)))
            minus=float(forward(jnp.asarray(-h*direction,dtype=jnp.float32)))
            assert np.isfinite(plus) and np.isfinite(minus), (args.case, i, h, plus, minus)
            values[label]=(plus-minus)/(2*h)
        rows.append(dict(case_id=args.case,module=module,direction_id=i,epsilon=eps,
            fd=values['main'],ad=float(np.asarray(gradient,float)@direction),
            sensitivity_checked=i in protocol['d_sensitivity_ids'],
            fd_half=values.get('half',''),fd_double=values.get('double','')))
        write_csv(args.output_dir/'directions.csv',rows)
    metadata.update(gradient=gradient.tolist(), base_value=float(value), complete=True,
                    metrics=derivative_metrics([r['fd'] for r in rows],[r['ad'] for r in rows]))
    fd=np.asarray([r['fd'] for r in rows]);ad=np.asarray([r['ad'] for r in rows])
    metadata['metrics']['relative_l2_error']=float(np.linalg.norm(ad-fd)/np.linalg.norm(fd)) if np.linalg.norm(fd) else None
    write_csv(args.output_dir/'directions.csv',rows)
    write_json(meta_path,metadata)
    print(json.dumps(dict(event='continuous_case_complete',case=args.case,metrics=metadata['metrics'])),flush=True)


if __name__ == '__main__':
    main()
