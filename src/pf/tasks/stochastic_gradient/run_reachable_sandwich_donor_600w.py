"""One constant-600 W forward using the retained e6ad632 donor implementation."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--production-code', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.production_code.resolve()))
    os.environ['JAX_ENABLE_X64'] = '0'
    import jax
    import jax.numpy as jnp
    from src.pf.tasks.stochastic_gradient import run_power_programmability_screen_2um as donor
    from src.pf.tasks.stochastic_gradient.run_hard_v2_pv_cet_map_2um import build_2um_problem
    from src.pf.gaussian_nucleation.hard_v2.solver import make_hard_v2_forward
    from src.pf.ss316l_design.roi_vgg_design import make_differentiable_temperature
    from src.pf.orientations import build_orientation_bank

    assert Path(donor.__file__).resolve().is_relative_to(args.production_code.resolve())
    assert jax.devices()[0].platform == 'gpu' and not jax.config.jax_enable_x64
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    (out/'numpy').mkdir()
    problem = dict(build_2um_problem())
    shape = tuple(problem['shape_zyx'])
    assert shape == (50, 100, 260)
    problem['temperature_for_process'] = make_differentiable_temperature(
        problem['centroids'], 134, kernel=problem.get('thermal_kernel', 'dense'),
        shape_zyx=shape, fixed_velocity_mm_per_s=700.)
    power = np.full(134, 600., np.float32)
    forward = make_hard_v2_forward(problem, n_steps=14167, capacity=16, q_occ_max=.1)
    print(json.dumps(dict(stage='compiling', power_W=600, seed=1, shape_zyx=shape,
                         source_commit='e6ad632', pf_calls=1)), flush=True)
    compiled = jax.jit(lambda p: forward(p, problem['parameters'])).lower(jnp.asarray(power)).compile()
    result, seconds = donor._run_compiled(compiled, power)
    eta, maximum = np.asarray(result['eta']), np.asarray(result['maximum_temperature'])
    assert bool(result['finite']) and np.isfinite(eta).all() and np.isfinite(maximum).all()
    for key in ('overflow_count', 'invalid_time_count', 'ordering_error_count'):
        if key in result:
            assert np.all(np.asarray(result[key]) == 0), key
    index = int(problem['xz_index'])
    eta_xz = eta.reshape((*shape, 20))[:, index].copy()
    maximum_xz = maximum.reshape(shape)[:, index].copy()
    fields = dict(schema_version=np.int32(1), profile_slug=np.asarray('constant_600'),
        source_commit=np.asarray('e6ad632'), initial_structure=np.asarray('neper_seed_1'),
        P_active=power, fixed_velocity_mm_per_s=np.float64(700), n_steps=np.int32(14167),
        shape_zyx=np.asarray(shape, np.int32), spacing_mm=np.asarray(problem['config'].spacing),
        xz_index=np.int32(index), liquidus_temperature=np.asarray(problem['config'].nucleation.liquidus_temperature),
        orientation_colors=np.asarray(build_orientation_bank(20, seed=1).ipf_z_colors, np.float32),
        eta_xz=eta_xz, dominant_xz=np.argmax(eta_xz, axis=-1).astype(np.int16),
        maximum_temperature_xz=maximum_xz,
        melted_xz=maximum_xz >= problem['config'].nucleation.liquidus_temperature)
    full = out/'numpy/constant_600_full.npz'
    fields['source_archive'] = np.asarray(str(full.resolve()))
    np.savez_compressed(full, **fields, eta=eta, maximum_temperature=maximum)
    np.savez_compressed(out/'numpy/constant_600_xz.npz', **fields)
    summary = dict(complete=True, pf_calls=1, backward_calls=0, optimizer_updates=0,
        power_min_W=float(power.min()), power_max_W=float(power.max()),
        forward_seconds=seconds, finite=True, shape_zyx=list(shape),
        fired=int(np.count_nonzero(result['state'].fired)),
        blocked=int(np.count_nonzero(result['blocked'])), source_archive=str(full))
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
