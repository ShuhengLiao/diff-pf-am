"""Exactly one complete IN718 production forward, without a full backward."""
import argparse
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.calibration import in718_wd as case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--code-commit', required=True)
    parser.add_argument('--radius-um', type=float)
    parser.add_argument('--profile-width-um', type=float)
    parser.add_argument('--insertion-alpha', type=float)
    parser.add_argument('--record-site-history', action='store_true')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    sphere = case.SPHERE._replace(**config['nucleation']['sphere'])
    if args.radius_um is not None:
        sphere = sphere._replace(radius_um=args.radius_um)
    if args.profile_width_um is not None:
        sphere = sphere._replace(interface_width_um=args.profile_width_um)
    if args.insertion_alpha is not None:
        sphere = sphere._replace(insertion_alpha=args.insertion_alpha)
    config['nucleation']['sphere'] = sphere._asdict()
    config['nucleation']['bank_reused_without_resampling'] = True
    if not config['tests_passed'] or jax.config.jax_enable_x64 or jax.devices()[0].platform != 'gpu':
        raise RuntimeError('Passing compute checks and FP32 GPU are required')
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    metadata = dict(**case.runtime_metadata(), code_commit=args.code_commit,
                    config=str(args.config.resolve()), full_pf_F=1, full_pf_G=0)
    problem = case.build_problem(config['fixed_inputs'], sphere_config=sphere,
        mean_undercooling_K=config['nucleation']['mean_undercooling_K'],
        std_undercooling_K=config['nucleation']['std_undercooling_K'])
    if 'material_parameters' in config:
        problem['parameters'] = problem['parameters']._replace(**{
            name: jnp.asarray(config['material_parameters'][name], jnp.float32)
            for name in ('m_g', 'kappa_g')})
    metadata['actual_material_parameters'] = {name: float(getattr(problem['parameters'], name))
        for name in ('m_g', 'kappa_g', 'kinetic_scale')}
    case.write_json(out/'config.json', dict(config, reference_run=metadata))
    bank = problem['bank']
    def observe(eta, state):
        sites = eta[bank.site_linear_indices]
        return dict(amplitude=sites[jnp.arange(bank.accepted_count), bank.orientations],
                    q=jnp.sum(sites * sites, axis=-1),
                    fired=state.fired[:bank.accepted_count])
    forward = jax.jit(case.build_forward(problem, config['physics']['capacity'],
        observe_step=observe if args.record_site_history else None))
    process, parameters = jnp.asarray(case.THERMAL,jnp.float32), problem['parameters']
    start = time.monotonic()
    compiled = forward.lower(process, parameters).compile()
    compile_seconds = time.monotonic()-start
    print(json.dumps(dict(stage='reference_running', compile_seconds=compile_seconds,
                          F=1,G=0,steps=case.N_STEPS)),flush=True)
    start = time.monotonic()
    result = jax.device_get(compiled(process, parameters))
    forward_seconds = time.monotonic()-start
    health = {k:int(result[k]) for k in ('overflow_count','invalid_time_count',
                                       'ordering_error_count','maximum_opportunities')}
    health['finite'] = bool(result['finite'])
    if not health['finite'] or any(health[k] for k in ('overflow_count','invalid_time_count','ordering_error_count')):
        print(json.dumps(dict(stage='reference_failed',**health)),flush=True)
        raise RuntimeError('Production health check failed; do not rerun automatically')
    if args.record_site_history:
        np.savez_compressed(out/'site_history.npz', **result['observations'])
    eta = np.asarray(result['eta'])
    temperature = np.asarray(result['temperature'])
    if eta.dtype != np.float32 or eta.shape != (1000000,30):
        raise ValueError('Unexpected reference state')
    yz = eta.reshape(100,100,100,30)[:,:,50,:].copy()
    temperature_yz = temperature.reshape(100,100,100)[:,:,50].copy()
    common = dict(schema_version=np.int32(1), role=np.asarray('reference'),
        shape_zyx=np.asarray([100,100,100],np.int32), spacing_mm=np.asarray([.002]*3),
        x_index=np.int32(50), final_time_s=np.asarray(.0015),
        fired=np.asarray(result['state'].fired), resolved=np.asarray(result['state'].resolved),
        eligible=np.asarray(result['state'].melt_peak_margin_K >= 0),
        blocked=np.asarray(result['blocked']), **{k:np.asarray(v) for k,v in health.items()})
    np.savez_compressed(out/'reference_full.npz', eta=eta, temperature=temperature, **common)
    np.savez_compressed(out/'reference_yz.npz', eta_yz=yz, temperature_yz=temperature_yz, **common)
    q = np.sum(yz*yz,axis=-1)
    metadata.update(compile_seconds=compile_seconds,forward_seconds=forward_seconds,
        **health,fired_count=int(result['state'].fired.sum()),blocked_count=int(result['blocked'].sum()),
        eligible_count=int(np.count_nonzero(result['state'].melt_peak_margin_K >= 0)),
        resolved_count=int(result['state'].resolved.sum()),
        eta_min=float(eta.min()), eta_max=float(eta.max()),
        final_yz_temperature_max_K=float(temperature_yz.max()),
        final_yz_above_solidus_pixels=int(np.count_nonzero(temperature_yz>=1533.)),
        final_yz_q_min=float(q.min()), final_yz_q_max=float(q.max()), completed=True)
    case.write_json(out/'config.json',dict(config,reference_run=metadata))
    print(json.dumps(dict(stage='reference_completed',**metadata)),flush=True)


if __name__ == '__main__':
    main()
