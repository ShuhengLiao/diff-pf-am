"""Synchronized IN718 material F/F+G benchmark; no optimizer or finite differences."""
import argparse
import json
import subprocess
import threading
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.calibration import in718_wd as case
from src.pf.vgg_design.local_wd_density_loss import LocalWassersteinDensity


def measured(function):
    # Same 0.2 s nvidia-smi sampling method as the existing remat benchmarks.
    stopped = threading.Event()
    samples = []
    def sample():
        while not stopped.is_set():
            value = subprocess.check_output(['nvidia-smi', '--id=0',
                '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True)
            samples.append(float(value.strip()))
            stopped.wait(.2)
    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    start = time.perf_counter()
    try:
        result = function()
        jax.block_until_ready(result)
    finally:
        seconds = time.perf_counter() - start
        stopped.set(); thread.join()
    return result, dict(seconds=seconds, peak_gpu_memory_mib=max(samples, default=None))


def make_objective(config, denominator, *, retain_yz=False):
    sphere = case.SPHERE._replace(**config['nucleation']['sphere'])
    assert (sphere.radius_um, sphere.interface_width_um, sphere.insertion_alpha,
            sphere.single_cell) == (4., 4., 1., False)
    problem = case.build_problem(config['fixed_inputs'], sphere_config=sphere,
        mean_undercooling_K=9.5, std_undercooling_K=2.)
    fixed, _ = case.load_frozen(config['fixed_inputs'])
    forward = case.build_forward(problem, config['physics']['capacity'])
    visual = LocalWassersteinDensity(fixed['target_boundary'][None],
        scales=dict(wd0=denominator, density0=1.), density_enabled=False, vertical_flip=False)
    callback_records = []
    original_evaluate = visual.evaluate
    def timed_evaluate(boundary, need_grad=False):
        start = time.perf_counter()
        result = original_evaluate(boundary, need_grad)
        callback_records.append(dict(need_grad=need_grad, seconds=time.perf_counter()-start,
                                     input_bytes=boundary.size * boundary.dtype.itemsize))
        return result
    visual.evaluate = timed_evaluate
    process = jnp.asarray(case.THERMAL, jnp.float32)
    mask = jnp.asarray(fixed['mask'])
    traces = []
    def objective(material):
        traces.append('objective_trace')
        parameters = problem['parameters']._replace(m_g=material[0], kappa_g=material[1])
        result = forward(process, parameters)
        yz = result['eta'].reshape(100, 100, 100, 30)[:, :, 50, :]
        image = case.observation(yz, mask, beta=50)
        value = visual.loss(image[None])[0]
        aux = {name: result[name] for name in ('finite', 'overflow_count',
            'invalid_time_count', 'ordering_error_count', 'blocked')}
        aux.update(fired=result['state'].fired, resolved=result['state'].resolved,
            eligible=result['state'].melt_peak_margin_K >= 0)
        if retain_yz:
            aux['eta_yz'] = yz
        return value, aux
    return objective, problem, forward, visual, callback_records, traces, mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--preview-config', type=Path, required=True)
    parser.add_argument('--retained-yz', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--code-commit', required=True)
    args = parser.parse_args()
    out = args.output_dir; out.mkdir(parents=True, exist_ok=False)
    config = json.loads(args.config.read_text())
    config['nucleation']['sphere']['single_cell'] = False
    preview = json.loads(args.preview_config.read_text())
    denominator = next(row['reference_denominator'] for row in preview['rows'] if row['beta']==50)
    assert not jax.config.jax_enable_x64 and jax.devices()[0].platform == 'gpu'
    start = time.perf_counter()
    objective, problem, forward, visual, callbacks, traces, mask = make_objective(config, denominator)
    jax.block_until_ready(problem['initial_eta'])
    report = dict(source_revision=args.code_commit, runtime=case.runtime_metadata(),
        fixed_config=config, denominator=denominator, setup_seconds=time.perf_counter()-start,
        remat=dict(inner=32, chunks_per_block=64), calls={}, full_F=0, full_G=0)
    def save(stage):
        report['stage'] = stage
        case.write_json(out/'config.json', report)
        print(json.dumps(dict(stage=stage, full_F=report['full_F'], full_G=report['full_G'])), flush=True)
    save('setup_completed')
    p0 = jnp.array([case.M0, case.K0], jnp.float32)
    p1 = p0 * jnp.array([1.01, .99], jnp.float32)
    for kind, function in [('F', objective), ('FG', jax.value_and_grad(objective, has_aux=True))]:
        fn = jax.jit(function)
        save(kind+'_compile_started')
        start = time.perf_counter()
        lowered = fn.lower(p0)
        lower_seconds = time.perf_counter()-start
        compiled, compilation = measured(lowered.compile)
        memory = compiled.memory_analysis()
        report[kind] = dict(lower_seconds=lower_seconds, compilation=compilation,
            compiled_temp_bytes=memory.temp_size_in_bytes,
            compiled_output_bytes=memory.output_size_in_bytes,
            compiled_argument_bytes=memory.argument_size_in_bytes)
        save(kind+'_compile_completed')
        for label, material in [('cold_execution', p0), ('warm', p0), ('perturbed', p1), ('return', p0)]:
            save(kind+'_'+label+'_started')
            count_before = len(callbacks)
            result, timing = measured(lambda: compiled(material))
            report['full_F'] += 1; report['full_G'] += int(kind=='FG')
            result = jax.device_get(result)
            (value, aux), gradient = result if kind=='FG' else (result, None)
            record = dict(**timing, value=float(value), material=np.asarray(material).tolist(),
                gradient=None if gradient is None else np.asarray(gradient).tolist(),
                aux={k:np.asarray(v).tolist() for k,v in aux.items()},
                callback=callbacks[count_before:], trace_count=len(traces))
            report['calls'][kind+'_'+label] = record
            save(kind+'_'+label+'_completed')
            if not np.isfinite(value) or (gradient is not None and not np.isfinite(gradient).all()):
                raise RuntimeError('Nonfinite F/G; stop without automatic rerun')
            if not aux['finite'] or any(aux[k] for k in ('overflow_count','invalid_time_count','ordering_error_count')):
                raise RuntimeError('Forward health failure; stop without automatic rerun')
        report[kind]['cold_total_seconds'] = lower_seconds + compilation['seconds'] + report['calls'][kind+'_cold_execution']['seconds']
        # Compiled executable accepts both dynamic FP32 materials without rebuilding the factory.
        report[kind]['dynamic_input_no_recompile'] = len({report['calls'][kind+'_'+k]['trace_count']
            for k in ('cold_execution','warm','perturbed','return')}) == 1
        save(kind+'_completed')
        del compiled, lowered, fn
    with np.load(args.retained_yz, allow_pickle=False) as archive:
        eta_yz = jnp.asarray(archive['eta_yz'])
    renderer = jax.jit(lambda eta: case.observation(eta, mask, beta=50))
    image = renderer(eta_yz); jax.block_until_ready(image)
    _, report['renderer_warm'] = measured(lambda: renderer(eta_yz))
    image_loss = jax.jit(lambda b: visual.loss(b[None])[0])
    image_loss(image).block_until_ready()
    _, report['wd_bridge_warm'] = measured(lambda: image_loss(image))
    report['backward_increment_seconds_approx'] = report['calls']['FG_warm']['seconds'] - report['calls']['F_warm']['seconds']
    report['completed'] = True
    save('completed')


if __name__ == '__main__':
    main()
