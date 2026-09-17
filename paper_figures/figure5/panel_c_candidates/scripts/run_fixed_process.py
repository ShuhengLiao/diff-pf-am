"""One fixed-Target-process forward using the retained Recover production code.

Run in the archived production directory, with JAX_ENABLE_X64=0 set beforehand.
Full fields remain on the compute host; only the center-XZ bundle is collected.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np


def read(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('production-code', 'loss-code', 'input-dir', 'formal-config',
                 'target', 'target-source', 'tesr', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    args = parser.parse_args()
    sys.path[:0] = [str(args.production_code.resolve()), str(args.loss_code.resolve())]
    import jax
    import jax.numpy as jnp
    from src.pf.tasks.stochastic_gradient import run_mirror_morphology_design_2um as run
    from src.pf.tasks.stochastic_gradient.run_hard_v2_fixed_bbox_different_init_50step_2um import build_different_init_problems
    from src.pf.ss316l_design.roi_vgg_design import emission_schedule_from_process
    from src.pf.orientations import build_orientation_bank
    from unified_full_domain import full_boundary, make_visual, validate_target

    assert Path(run.__file__).resolve().is_relative_to(args.production_code.resolve())
    assert not jax.config.jax_enable_x64 and jax.devices()[0].platform == 'gpu'
    formal = json.loads(args.formal_config.read_text())
    frozen = json.loads((args.input_dir/'forward/reports/run_config.json').read_text())
    assert formal['physics'] == frozen['physics'] == run.reference.PHYSICS
    target = read(args.target)
    validate_target(target)
    power = target['process_values']
    np.testing.assert_array_equal(power, np.r_[np.full(67, 600.), np.full(67, 100.)])
    with np.load(args.target_source, allow_pickle=False) as source:
        np.testing.assert_array_equal(power, source['P_active'])
        tau = source['tau_active'].copy()
        assert int(source['target_seed']) == 1
    _, times, positions, interval = emission_schedule_from_process(
        jnp.asarray(power), 134, fixed_velocity_mm_per_s=700.)
    np.testing.assert_allclose(tau, np.asarray(times)/(0.4/700), rtol=2e-7, atol=1e-7)

    args.output.mkdir(parents=True, exist_ok=False)
    candidate, _, provenance = build_different_init_problems(args.tesr)
    for name in ('crn', 'target') + (('initial',) if args.seed == 2 else ()):
        actual = run.base._jsonable({k: v for k, v in provenance[name].items() if k != 'path'})
        expected = {k: v for k, v in frozen['source_metadata'][name].items() if k != 'path'}
        assert actual == expected, name
    # The archived builder accepts any validated TESR but its prose hardcodes 2.
    provenance['initial']['neper_seed'] = args.seed
    provenance['sole_scientific_change'] = f'initial Neper structure seed 1 to seed {args.seed}'
    problem, primal, maximum = run.reference.build_forward(candidate)
    colors = np.asarray(build_orientation_bank(20, seed=1).ipf_z_colors)

    def forward(p):
        result = primal(p)
        boundary = full_boundary(result['eta'].reshape((50, 100, 260, 20))[:, 50])
        return result, boundary

    print(json.dumps(dict(stage='forward_started', seed=args.seed)), flush=True)
    started = time.monotonic()
    result, boundary = jax.device_get(jax.jit(forward)(jnp.asarray(power)))
    seconds = time.monotonic() - started
    health = {key: np.asarray(result[key]) for key in run.reference.HEALTH}
    assert bool(health['finite']) and all(np.all(health[key] == 0) for key in run.reference.HEALTH[1:])
    eta = np.asarray(result['eta'])
    assert eta.shape == (1300000, 20) and eta.dtype == np.float32 and np.isfinite(eta).all()
    tmax = np.asarray(maximum(jnp.asarray(power))).reshape(-1)
    assert tmax.dtype == np.float32 and np.isfinite(tmax).all()
    visual = make_visual(run, target, args.output/'unused_normalization.json')
    visual.freeze_scales(dict(wd0=formal['WD0'], density0=1.))
    with visual.torch.no_grad():
        raw, _, _ = visual.raw_terms(visual.torch.tensor(boundary[None]))
        self_raw, _, _ = visual.raw_terms(visual.torch.tensor(target['boundary'][None]))
    wd = float(raw)
    assert np.isfinite(wd) and abs(float(self_raw)) < 1e-10
    common = dict(schema_version=np.int32(1), state_role=np.asarray('fixed_process_final'),
        realization=np.int32(args.seed), power_W=power, tau_active=tau,
        emission_time_s=np.asarray(times), emission_interval_s=np.asarray(interval),
        source_x_mm=np.asarray(positions), fixed_velocity_mm_per_s=np.float32(700),
        shape_zyx=np.array([50, 100, 260], np.int32), spacing_mm=np.array([.002]*3),
        xz_index=np.int32(50), physical_extent_xz_um=np.array([0., 520., 0., 100.]),
        colors=colors, liquidus_temperature=np.asarray(problem['config'].nucleation.liquidus_temperature),
        wd_raw=np.float32(wd), boundary_full=boundary,
        eta_xz=eta.reshape((50, 100, 260, 20))[:, 50].copy(),
        maximum_temperature_xz=tmax.reshape((50, 100, 260))[:, 50].copy(),
        initial_labels_xz=np.asarray(candidate['initial_orientation_indices']).reshape((50, 100, 260))[:, 50],
        source_archive=np.asarray(str(args.output/'full_fields.npz')),
        target_archive=np.asarray(str(args.target)), **health)
    np.savez_compressed(args.output/'full_fields.npz', **common, eta=eta,
                        maximum_temperature=tmax, fired=np.asarray(result['state'].fired),
                        blocked=np.asarray(result['blocked']))
    np.savez_compressed(args.output/'center_xz.npz', **common)
    with (args.output/'wd.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['realization', 'WD', 'source'])
        writer.writeheader()
        writer.writerow(dict(realization=args.seed, WD=wd, source=str(args.output/'full_fields.npz')))
    config = dict(realization=args.seed, source_metadata=provenance,
        production_code=str(args.production_code), loss_code=str(args.loss_code),
        formal_config=str(args.formal_config), physics=formal['physics'],
        initial_tesr=str(args.tesr), target=str(args.target), raw_WD=wd,
        target_self_WD=float(self_raw), forward_seconds=seconds,
        pf_forward_calls=1, gradient_calls=0, optimization_updates=0,
        versions=dict(jax=jax.__version__, numpy=np.__version__, torch=visual.torch.__version__))
    (args.output/'config.json').write_text(json.dumps(config, indent=2)+'\n')
    print(json.dumps(dict(stage='complete', seed=args.seed, WD=wd, seconds=seconds)), flush=True)


if __name__ == '__main__':
    main()
