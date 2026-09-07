"""Frozen Sandwich observation and 100-control-point production B-spline."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from src.pf.tasks.stochastic_gradient import mirror_morphology_2um as mirror
from src.pf.tasks.stochastic_gradient.diagnose_bspline_time_control_2um import _build_basis

N_CTRL = 100
N_UPDATES = 10
INITIAL_POWER_W = 190.
POWER_SCALE_W = mirror.POWER_SCALE_W
BBOX, SHAPE = mirror.BBOX, mirror.SHAPE
CUTS = (0, 158, 343, 499)
SEGMENTS = ('left', 'middle', 'right')


def initial_q():
    return np.full(N_CTRL, INITIAL_POWER_W / POWER_SCALE_W, np.float32)


def controls():
    import jax.numpy as jnp
    from src.pf.ss316l_design.roi_vgg_design import emission_schedule_from_process
    tau, knots, basis, greville = _build_basis(N_CTRL)
    _, times, source_x, dt = emission_schedule_from_process(jnp.full(134, INITIAL_POWER_W), 134,
                                                           fixed_velocity_mm_per_s=700.)
    seams = np.asarray([8. + CUTS[1], 8. + CUTS[2]])
    x = np.asarray(source_x) * 1000
    return dict(basis_tau=tau, knots=knots, basis_matrix=basis.astype(np.float32), greville=greville,
                tau_active=(np.arange(134) + .5) / 134, time_active_s=np.asarray(times),
                source_x_um=x, emission_dt_s=np.asarray(dt), seam_x_um=seams,
                seam_time_s=np.interp(seams, x, np.asarray(times)),
                segment_index=np.searchsorted(seams, x, side='right'),
                power_scale_W=np.asarray(POWER_SCALE_W, np.float32))


def validate_target(target):
    for key in ('boundary', 'hard_boundary'):
        a = target[key]
        if a.shape != (101, 499) or a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError('invalid locked boundary shape/dtype/finite')
    np.testing.assert_array_equal(target['fixed_observation_bbox'], BBOX)
    np.testing.assert_array_equal(target['boundary_extent_xz_um'], [8, 506, 0, 100])
    np.testing.assert_array_equal(target['segment_boundaries_px'], CUTS)
    np.testing.assert_array_equal(target['source_windows_xz_px'], [[74,232,0,100],[50,235,0,100],[227,383,0,100]])
    if (not bool(target['target_locked']) or float(target['boundary_beta']) != 10
            or int(target['feather_width_px']) != 4 or not bool(target['vgg_vertical_flip'])):
        raise ValueError('locked Target semantics changed')
    if np.array_equal(target['boundary'], target['hard_boundary']):
        raise ValueError('expected final feathered boundary')
    if any(k in target for k in ('eta', 'q', 'P_active', 'maximum_temperature', 'melt_mask_roi')):
        raise ValueError('synthetic target cannot supply a physical process/support')


def power_diagnostics(power, control):
    p = np.asarray(power, np.float64)
    return dict(P_std=float(p.std()), P_peak_to_peak=float(np.ptp(p)),
                **{f'P_{name}_mean':float(p[control['segment_index'] == i].mean())
                   for i, name in enumerate(SEGMENTS)})


def at_common_bound(power):
    p = np.asarray(power)
    return bool(np.all(p <= mirror.POWER_ATOL_W) or np.all(p >= POWER_SCALE_W - mirror.POWER_ATOL_W))


def controller_sanity(output):
    import jax.numpy as jnp
    from scipy.optimize import lsq_linear
    from src.pf.tasks.stochastic_gradient.analyze_sandwich_100d_2um import expressivity_plot
    output = Path(output)
    (output / 'reports').mkdir(parents=True, exist_ok=True)
    (output / 'numpy').mkdir(exist_ok=True)
    c = controls()
    reference = np.interp(c['basis_tau'], [0,.22,.24,.40,.42,.67,.69,.77,.79,1],
                          [250,250,650,650,100,100,400,400,280,280])
    report, arrays = {}, dict(reference_power_W=reference, **c)
    for n in (12, N_CTRL):
        tau, knots, basis, _ = _build_basis(n)
        singular = np.linalg.svd(basis, compute_uv=False)
        rank = int(np.linalg.matrix_rank(basis))
        if rank != n or not np.isfinite(basis).all():
            raise ValueError('STOP: deficient/nonfinite spline basis')
        p = np.asarray(mirror.power_from_q(basis, jnp.full(n, INITIAL_POWER_W/POWER_SCALE_W, jnp.float32)))
        np.testing.assert_allclose(p, INITIAL_POWER_W, rtol=0, atol=mirror.POWER_ATOL_W)
        fit = lsq_linear(POWER_SCALE_W * basis, reference, bounds=(0,1), method='bvls', tol=1e-12)
        if not fit.success:
            raise ValueError('bounded controller-space fit failed')
        fitted = POWER_SCALE_W * basis @ fit.x
        arrays[f'fit_{n}_W'], arrays[f'initial_{n}_W'] = fitted, p
        report[str(n)] = dict(shape=list(basis.shape), rank=rank, condition_number=float(singular[0]/singular[-1]),
            row_sum_range=[float(basis.sum(1).min()),float(basis.sum(1).max())],
            basis_min=float(basis.min()), basis_max=float(basis.max()), nonzero_per_sample=(basis > 0).sum(1).tolist(),
            first_nonzero=np.flatnonzero(basis[0]).tolist(), last_nonzero=np.flatnonzero(basis[-1]).tolist(),
            P_min=float(p.min()), P_mean=float(p.mean()), P_max=float(p.max()), P_std=float(p.std()),
            fit_rms_W=float(np.sqrt(np.mean((fitted-reference)**2))), fit_max_error_W=float(np.max(np.abs(fitted-reference))))
    np.testing.assert_allclose(arrays['initial_12_W'], arrays['initial_100_W'], rtol=0, atol=mirror.POWER_ATOL_W)
    report.update(reference_kind='controller-space diagnostic, not a physical target or optimizer initialization',
                  seam_x_um=c['seam_x_um'].tolist(), seam_time_us=(c['seam_time_s']*1e6).tolist())
    (output / 'reports/controller_sanity.json').write_text(json.dumps(report, indent=2))
    np.savez_compressed(output / 'numpy/controller_sanity.npz', **arrays)
    expressivity_plot(arrays, output / 'figures/spline_12d_vs_100d_expressivity.png')
    print(json.dumps(report), flush=True)
    return report


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    controller_sanity(parser.parse_args().output_dir)
