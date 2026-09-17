"""Eight held-out IN718 forwards using the frozen beta20 calibration model.

Run from the retained calibration code root with its canonical environment.
Full fields stay on the compute host; only YZ slices and small records are needed
by prepare_data.py. This entry point cannot launch a calibration or seed sweep.
"""
import argparse
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from src.allen_cahn import make_get_T
from src.pf.calibration import in718_wd as model
from src.pf.gaussian_nucleation.compact_sphere.threshold import truncated_gaussian_undercooling
from src.pf.orientations import build_orientation_bank


CONDITIONS = ((285., 960.), (285., 1200.), (285., 800.), (325., 960.), (245., 960.))


def temperature_adapter(centroids, power, speed):
    get_t = make_get_T(centroids, power, speed, alpha=3.2, rho=8.19e-6, cp=435.,
        total_time=1.5e-3, t_off=1.5e-3, dt=model.DT, integral_steps=100,
        z_surface=.2, y_track=.1, x_start=-.1, T0=300., T_cap=2000.)
    return lambda step, thermal: get_t(jnp.asarray(step, jnp.float32) * jnp.float32(model.DT), *thermal)


def required_capacity(temperature, bank, thermal, config):
    """Reuse the production guard count on the frozen candidate sites only."""
    critical = truncated_gaussian_undercooling(bank.threshold_uniform,
        config['nucleation']['mean_undercooling_K'], config['nucleation']['std_undercooling_K'])
    initial = temperature(0, thermal).reshape(-1)

    def step(carry, n):
        previous, peak, resolved, maximum = carry
        current = temperature(n + 1, thermal).reshape(-1)
        peak = jnp.maximum(peak, current - 1609.)
        g0, g1 = 1533. - previous - critical, 1533. - current - critical
        near = (g0 < 1.) & (g1 >= -1.) & ((g1 - g0) > -2.)
        potential = (~resolved) & near & (peak >= -1.)
        count = jnp.sum(potential, dtype=jnp.int32)
        exact = (g0 < 0.) & (g1 >= 0.) & (g1 > g0) & (peak >= 0.)
        return (current, peak, resolved | exact, jnp.maximum(maximum, count)), None

    run = jax.jit(lambda: jax.lax.scan(step,
        (initial, initial - 1609., jnp.zeros(initial.shape, bool), jnp.int32(0)),
        jnp.arange(model.N_STEPS, dtype=jnp.int32))[0][-1])
    return max(config['physics']['capacity'], int(run()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads((args.calibration / 'summary.json').read_text())
    config = summary['frozen_config']
    selected = summary['best']
    assert selected['model_update'] == 27 and summary['beta'] == 20
    with np.load(args.calibration / 'numpy/accepted_027.npz', allow_pickle=False) as z:
        assert int(z['iteration']) == 27
        np.testing.assert_array_equal(z['u'], [selected['u_m'], selected['u_kappa']])
    if jax.config.jax_enable_x64 or jax.devices()[0].platform != 'gpu':
        raise RuntimeError('The frozen model requires the retained FP32 GPU environment')
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'numpy').mkdir()
    (args.output / 'full').mkdir()
    sphere = model.SPHERE._replace(**config['nucleation']['sphere'])
    problem = model.build_problem(config['fixed_inputs'], sphere_config=sphere,
        mean_undercooling_K=config['nucleation']['mean_undercooling_K'],
        std_undercooling_K=config['nucleation']['std_undercooling_K'])
    fixed, bank = model.load_frozen(config['fixed_inputs'])
    thermal = jnp.asarray(config['thermal']['parameters'], jnp.float32)
    # Export the exact orientation definition used inside the retained RHS.
    orientations = build_orientation_bank(config['physics']['orientations'], seed=1)
    np.savez_compressed(args.output / 'numpy/observation_inputs.npz',
        mask=fixed['mask'], target_boundary=fixed['target_boundary'], bbox=fixed['bbox'],
        experiment_full=fixed['experiment_full'], experiment_melt=fixed['experiment_melt'],
        euler_angles=orientations.euler_angles, ipf_z_colors=orientations.ipf_z_colors,
        orientation_matrices=orientations.orientation_matrices)
    sites = fixed['centroids'][np.asarray(bank.site_linear_indices)]
    original = model.temperature_for_process(sites)
    check0 = temperature_adapter(sites, *CONDITIONS[0])
    for n in (0, 1000, 1500, 3000, 7500):
        np.testing.assert_array_equal(original(n, thermal), check0(n, thermal))
    record = dict(status='running', model_source=str(Path(model.__file__).resolve()),
        code_revision=summary['experiment_commit'], frozen_inputs=config['fixed_inputs'],
        calibration=str(args.calibration), selected_update=27, global_selected_update=77,
        selected_parameters={k: selected[k] for k in ('m_g', 'kappa_g')},
        frozen_config=config, runtime=model.runtime_metadata(), cases=[])
    model.write_json(args.output / 'run.json', record)
    original_parameters = problem['parameters']
    for case_id in range(1, 5):
        power, speed = CONDITIONS[case_id]
        site_temperature = temperature_adapter(sites, power, speed)
        capacity = required_capacity(site_temperature, bank, thermal, config)
        probe = np.asarray(site_temperature(1500, thermal))
        assert not np.array_equal(probe, np.asarray(check0(1500, thermal)))
        problem['temperature_for_process'] = temperature_adapter(fixed['centroids'], power, speed)
        forward = jax.jit(model.build_forward(problem, capacity))
        for role in ('initial', 'calibrated'):
            parameters = original_parameters
            if role == 'calibrated':
                parameters = parameters._replace(m_g=jnp.float32(selected['m_g']),
                                                  kappa_g=jnp.float32(selected['kappa_g']))
            started = time.monotonic()
            print(json.dumps(dict(stage='running', case_id=case_id, role=role,
                power_W=power, velocity_mm_s=speed, capacity=capacity)), flush=True)
            result = jax.device_get(forward(thermal, parameters))
            health = {k: int(result[k]) for k in ('overflow_count', 'invalid_time_count',
                'ordering_error_count', 'maximum_opportunities')}
            health['finite'] = bool(result['finite'])
            if not health['finite'] or any(health[k] for k in
                    ('overflow_count', 'invalid_time_count', 'ordering_error_count')):
                raise RuntimeError(f'STOP: case {case_id} {role}: {health}')
            eta = np.asarray(result['eta'])
            assert eta.shape == (1000000, 30) and eta.dtype == np.float32
            common = dict(schema_version=np.int32(1), role=np.asarray(role), case_id=np.int32(case_id),
                power_W=np.float64(power), velocity_mm_s=np.float64(speed),
                m_g=np.asarray(parameters.m_g), kappa_g=np.asarray(parameters.kappa_g),
                shape_zyx=np.array([100]*3, np.int32), spacing_mm=np.array([.002]*3),
                x_index=np.int32(50), final_time_s=np.float64(.0015),
                thermal_parameters=np.asarray(thermal), fired=np.asarray(result['state'].fired),
                resolved=np.asarray(result['state'].resolved), blocked=np.asarray(result['blocked']),
                **{k: np.asarray(v) for k, v in health.items()})
            stem = f'case{case_id}_{role}'
            np.savez_compressed(args.output / 'full' / f'{stem}.npz', eta=eta,
                temperature=np.asarray(result['temperature']), **common)
            np.savez_compressed(args.output / 'numpy' / f'{stem}_yz.npz',
                eta_yz=eta.reshape(100,100,100,30)[:,:,50,:],
                temperature_yz=np.asarray(result['temperature']).reshape(100,100,100)[:,:,50], **common)
            entry = dict(case_id=case_id, role=role, power_W=power, velocity_mm_s=speed,
                m_g=float(parameters.m_g), kappa_g=float(parameters.kappa_g), capacity=capacity,
                elapsed_seconds=time.monotonic()-started, fired=int(result['state'].fired.sum()),
                blocked=int(result['blocked'].sum()), **health)
            record['cases'].append(entry)
            model.write_json(args.output / 'run.json', record)
            print(json.dumps(dict(stage='completed', **entry)), flush=True)
        del forward
        jax.clear_caches()
    assert len(record['cases']) == 8
    record['status'] = 'complete'
    model.write_json(args.output / 'run.json', record)


if __name__ == '__main__':
    main()
