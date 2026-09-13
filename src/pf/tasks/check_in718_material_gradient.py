"""Two coordinate central differences for the frozen IN718 WD objective."""
import argparse
import json
from pathlib import Path
import time

# Keep the production PETSc/JAX library import order, including in the gate.
from petsc4py import PETSc
import jax
import jax.numpy as jnp
import numpy as np

from src.pf.calibration import in718_wd as case
from src.pf.tasks.benchmark_in718_calibration import make_objective


DEFAULT_RATIO_BOUNDS = ((.25, 4.), (.25, 4.))


def material_from_u(u, ratio_bounds=DEFAULT_RATIO_BOUNDS):
    u = jnp.asarray(u, jnp.float32)
    bounds = jnp.asarray(ratio_bounds, jnp.float32)
    s = jnp.log(bounds[:, 0]) + u * jnp.log(bounds[:, 1]/bounds[:, 0])
    return jnp.asarray([case.M0, case.K0], jnp.float32) * jnp.exp(s)


def coordinate_gradients(material, physical_gradient, ratio_bounds=DEFAULT_RATIO_BOUNDS):
    gs = np.asarray(material, np.float32) * np.asarray(physical_gradient, np.float32)
    bounds = np.asarray(ratio_bounds, np.float32)
    return gs, gs * np.log(bounds[:, 1]/bounds[:, 0])


def u_from_ratios(ratios, ratio_bounds=DEFAULT_RATIO_BOUNDS):
    bounds = np.asarray(ratio_bounds, np.float32)
    return ((np.log(np.asarray(ratios, np.float32))-np.log(bounds[:, 0])) /
            np.log(bounds[:, 1]/bounds[:, 0])).astype(np.float32)


def direction_check(ad, fd):
    finite = bool(np.isfinite([ad, fd]).all())
    comparable = finite and ad != 0 and fd != 0
    ratio = abs(ad / fd) if comparable else None
    same_sign = comparable and bool(np.sign(ad) == np.sign(fd))
    scale = max(abs(ad), abs(fd)) if finite else 0.
    return dict(ad=float(ad), fd=float(fd), same_sign=bool(same_sign),
        absolute_magnitude_ratio=ratio,
        relative_difference=abs(ad-fd)/scale if scale else None,
        passed=bool(same_sign and .5 <= ratio <= 2.))


def health_record(aux):
    result = {key: np.asarray(value).tolist() for key, value in aux.items()}
    result['counts'] = {key: int(np.count_nonzero(aux[key]))
                        for key in ('eligible', 'resolved', 'fired', 'blocked')}
    result['counts']['candidates'] = len(aux['fired'])
    if not bool(aux['finite']) or any(int(aux[key]) for key in
            ('overflow_count', 'invalid_time_count', 'ordering_error_count')):
        raise RuntimeError('Forward health failure; no automatic rerun')
    return result


def event_changes(a, b):
    return {key: np.flatnonzero(np.asarray(a[key]) != np.asarray(b[key])).tolist()
            for key in ('eligible', 'resolved', 'fired', 'blocked')}


def read_configuration(config_path, preview_path):
    config = json.loads(Path(config_path).read_text())
    config['nucleation']['sphere']['single_cell'] = False
    n = config['nucleation']
    assert (n['proposal_density_m3'], n['accepted_count'], n['mean_undercooling_K'],
            n['std_undercooling_K']) == (7e13, 156, 9.5, 2.)
    assert config['physics']['steps'] == 7500
    preview = json.loads(Path(preview_path).read_text())
    denominator = next(r['reference_denominator'] for r in preview['rows'] if r['beta'] == 50)
    return config, denominator


def reusable_reference(archive, archive_code, config, denominator, runtime):
    saved = json.loads(Path(archive).read_text())
    assert saved['denominator'] == denominator
    assert saved['fixed_config']['fixed_inputs'] == config['fixed_inputs']
    for key in ('physics', 'material', 'thermal', 'nucleation', 'anisotropy', 'wd', 'observation'):
        assert saved['fixed_config'][key] == config[key], key
    assert saved['runtime']['versions'] == runtime['versions']
    root = Path(case.__file__).resolve().parents[3]
    paths = [Path(path).relative_to(root) for path in runtime['import_paths'].values()]
    paths += [Path('src/pf/calibration/in718_wd.py'),
              Path('src/pf/tasks/benchmark_in718_calibration.py')]
    for path in paths:
        if (root/path).read_bytes() != (Path(archive_code)/path).read_bytes():
            raise ValueError(f'Reference gradient source differs: {path}')
    record = saved['calls']['FG_warm']
    np.testing.assert_array_equal(np.asarray(record['material'], np.float32),
                                  np.array([case.M0, case.K0], np.float32))
    health_record(record['aux'])
    assert np.isfinite(record['gradient']).all() and np.isfinite(record['value'])
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'preview-config', 'reference-gradient', 'reference-code', 'output-dir'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--code-commit', required=True)
    args = parser.parse_args()
    out = args.output_dir
    config, denominator = read_configuration(args.config, args.preview_config)
    runtime = case.runtime_metadata()
    assert PETSc.Sys.getVersion() == (3, 25, 5)
    assert not jax.config.jax_enable_x64 and jax.devices()[0].platform == 'gpu'
    reference = reusable_reference(args.reference_gradient, args.reference_code,
                                   config, denominator, runtime)
    out.mkdir(parents=True, exist_ok=False)
    gs, gu = coordinate_gradients(reference['material'], reference['gradient'])
    report = dict(source_revision=args.code_commit, runtime=runtime, config=config,
        denominator=denominator, reference_gradient_source=str(args.reference_gradient),
        reference_gradient_reused=True, reference=reference,
        reference_gradient_s=gs.tolist(), reference_gradient_u=gu.tolist(),
        step=.01, F_only=0, G=0, calls=[], directions=[], completed=False, passed=False)
    def save(stage):
        report['stage'] = stage
        case.write_json(out/'gate.json', report)
        print(json.dumps(dict(stage=stage, F_only=report['F_only'], G=0)), flush=True)
    save('reference_gradient_verified')
    started = time.perf_counter()
    objective, *_ = make_objective(config, denominator)
    p0 = jnp.asarray(reference['material'], jnp.float32)
    before = time.perf_counter()
    compiled = jax.jit(objective).lower(p0).compile()
    report['compile_seconds'] = time.perf_counter()-before
    save('F_compile_completed')
    for direction in range(2):
        calls = []
        for sign in (1, -1):
            s = jnp.zeros(2, jnp.float32).at[direction].set(sign * .01)
            material = p0 * jnp.exp(s)
            before = time.perf_counter()
            value, aux = jax.device_get(jax.block_until_ready(compiled(material)))
            report['F_only'] += 1
            record = dict(direction=direction, sign=sign, s=np.asarray(s).tolist(),
                material=np.asarray(material).tolist(), value=float(value),
                raw_wd=float(value)*denominator, seconds=time.perf_counter()-before,
                health=health_record(aux), changed_sites=event_changes(reference['aux'], aux))
            if not np.isfinite(value):
                raise FloatingPointError('Nonfinite loss; no automatic rerun')
            calls.append(record)
            report['calls'].append(record)
            save(f'coordinate_{direction}_{sign:+d}_completed')
        fd = (calls[0]['value']-calls[1]['value'])/(2*report['step'])
        check = direction_check(float(gs[direction]), fd)
        check.update(coordinate=('m', 'kappa')[direction],
            changed_sites_plus_minus=event_changes(calls[0]['health'], calls[1]['health']))
        check['hard_event_switching'] = any(check['changed_sites_plus_minus'].values())
        report['directions'].append(check)
        print(json.dumps(check), flush=True)
    report.update(completed=True, passed=all(r['passed'] for r in report['directions']),
                  wall_seconds=time.perf_counter()-started)
    save('passed' if report['passed'] else 'stopped_gradient_gate')


if __name__ == '__main__':
    main()
