"""Run bounded compute checks and freeze the single IN718 configuration."""
import argparse
import json
from pathlib import Path
import time
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.calibration import in718_wd as case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--source-revision', required=True)
    args = parser.parse_args()
    if jax.config.jax_enable_x64 or jax.devices()[0].platform != 'gpu':
        raise RuntimeError('Run the checks on compute in FP32')
    metadata = case.runtime_metadata()
    print(json.dumps(dict(stage='small_tests', **metadata)), flush=True)
    suite = unittest.defaultTestLoader.loadTestsFromName('src.pf.tests.test_in718_material_vjp')
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
    centers = np.asarray([[.101,.101,.199],[.101,.101,.1],[.101,.001,.001],
                          [.001,.101,.15],[.199,.101,.15]], np.float32)
    adapter = case.temperature_for_process(centers)
    original = case.temperature_model(centers)
    process = jnp.asarray(case.THERMAL, jnp.float32)
    thermal_checks = []
    for n in (0, 1499, 1500, 3000, 7500):
        actual = np.asarray(adapter(n, process))
        expected = np.asarray(original(jnp.float32(n) * jnp.float32(case.DT), *process))
        np.testing.assert_array_equal(actual, expected)
        middle = np.asarray(original((jnp.float32(n)+.5) * jnp.float32(case.DT), *process))
        linear = .5 * (actual + np.asarray(adapter(n+1, process)))
        row = dict(step=n, temperature_min=float(actual.min()), temperature_max=float(actual.max()),
            adapter_max_absolute_error=float(np.max(np.abs(actual-expected))),
            midpoint_interpolation_max_absolute_error_K=float(np.max(np.abs(middle-linear))))
        thermal_checks.append(row)
        print(json.dumps(dict(check='thermal', **row)), flush=True)
    # This comparison isolates the cast; it does not change production precision.
    with jax.experimental.enable_x64():
        full_precision = case.temperature_model(centers.astype(np.float64))
        reference64 = np.asarray(full_precision(jnp.float64(1500 * case.DT),
            *jnp.asarray(case.THERMAL, jnp.float64)))
    fp32 = np.asarray(adapter(1500, process))
    cast_error = float(np.max(np.abs(fp32-reference64)))
    print(json.dumps(dict(check='thermal_fp32_cast', max_absolute_error_K=cast_error)), flush=True)
    fixed, arrays, bank = case.freeze_inputs(args.output_dir)
    loaded, loaded_bank = case.load_frozen(fixed)
    for key in arrays:
        np.testing.assert_array_equal(arrays[key], loaded[key])
    capacity = case.guard_capacity(arrays['centroids'], loaded_bank)
    # Thermal-only timing at one full-grid instant. No PF trajectory is executed.
    thermal = jax.jit(case.temperature_for_process(arrays['centroids']))
    start = time.monotonic()
    compiled = thermal.lower(jnp.int32(1500), process).compile()
    thermal_compile = time.monotonic()-start
    elapsed = []
    for n in (1500, 1501, 1502):
        start = time.monotonic()
        jax.block_until_ready(compiled(jnp.int32(n), process))
        elapsed.append(time.monotonic()-start)
    from src.pf.anisotropy import build_anisotropy_coefficients
    h = np.asarray(build_anisotropy_coefficients(30, epsilon=1., dtype=jnp.float32))
    config = dict(schema_version=1, source_revision=args.source_revision,
        restored_production_source='0eae814db3faeea490a4376ce3c4ad75a6bd2715',
        **metadata, material=case.model_config().material._asdict(),
        parameter_reference=case.parameter_record([0.,0.]),
        bounds_ratios=[[.25,4.],[.25,4.]], kinetic_scale=1.,
        anisotropy=dict(config_anisotropy_epsilon=1., parameters_anisotropy_epsilon=None,
            formula='h_i=(1+epsilon*S_i)/mean(1+epsilon*S_i)',
            h_min=float(h.min()), h_max=float(h.max()), h_mean=float(h.mean())),
        thermal=dict(parameters=case.THERMAL, parameter_source='data/logs/full_run_20260703-195737.log:8',
            precision_source='printed log values only', integral_steps=100,
            power_W=285., velocity_mm_s=960., cap_K=2000.,
            endpoint_interpolation='original quarter-substep/event-segment midpoint',
            checks=thermal_checks, fp32_cast_error_K=cast_error,
            full_grid_compile_seconds=thermal_compile, full_grid_sample_seconds=elapsed),
        physics=dict(shape_zyx=[100,100,100], spacing_mm=[.002]*3, orientations=30,
            dt_s=case.DT, steps=case.N_STEPS, final_time_s=.0015, ac_substeps=4,
            backward_kind='time_only', capacity=capacity, precision='FP32',
            remat_inner_steps=32, remat_chunks_per_block=64),
        nucleation=dict(assumption='new fixed uncalibrated IN718 hard-V2 hypothesis',
            bank_seed=0, proposal_density_m3=7e13, reference_proposal_density_m3=1e14,
            accepted_count=int(bank.accepted_count), effective_density_m3=bank.effective_density_m3,
            mean_undercooling_K=12., std_undercooling_K=6., distribution='normal truncated at zero',
            sphere=case.SPHERE._asdict(), q_occ_max=.1, melting_eligibility_K=1609., crossing_base_K=1533.),
        observation=dict(bbox=case.BBOX, shape=[151,157], pixel_spacing_um=1.,
            x_index=50, x_coordinate_um=float(arrays['centroids'].reshape(100,100,100,3)[0,0,50,0]*1000),
            surface_up=True, wd_vertical_flip=False, mask='fixed experimental exp0 mask after boundary rendering',
            beta_candidates=[20,50,100], beta_candidate=50),
        wd=dict(official_commit='32e3da1b22b2a42c3f8a1cd6d1909732b47b284f',
            log2_sigma=4, num_scales=3, num_levels=5, density_enabled=False,
            preprocessing='WD internal VGG16/ImageNet/grayscale expansion; no extra resize'),
        fixed_inputs=str(fixed.resolve()), tests_passed=True, full_pf_F=0, full_pf_G=0)
    case.write_json(args.output_dir/'config.json',config)
    print(json.dumps(dict(stage='prepared', capacity=capacity, accepted_count=int(bank.accepted_count),
        thermal_sample_seconds=elapsed, anisotropy=config['anisotropy'], output=str(args.output_dir))),flush=True)


if __name__ == '__main__':
    main()
