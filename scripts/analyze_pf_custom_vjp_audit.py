"""Localize derivative discrepancies using retained boundaries and event rows."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.pf.vgg_design.local_wd_density_loss import LocalWassersteinDensity


def read(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def event_time_check(before, after):
    """Check the crossing quotient against observed thermal-margin changes."""
    m0, m1 = before['resolved'], after['resolved']
    _, i0, i1 = np.intersect1d(before['event_id'][m0], after['event_id'][m1], return_indices=True)
    ia, ib = np.flatnonzero(m0)[i0], np.flatnonzero(m1)[i1]
    same = before['step'][ia] == after['step'][ib]
    ia, ib = ia[same], ib[same]
    g0, g1 = before['g0'][ia].astype(float), before['g1'][ia].astype(float)
    dg0, dg1 = after['g0'][ib].astype(float) - g0, after['g1'][ib].astype(float) - g1
    predicted = (-g1 * dg0 + g0 * dg1) / (g1 - g0)**2
    actual = after['tau'][ib].astype(float) - before['tau'][ia].astype(float)
    return dict(same_interval_resolved_events=len(ia),
                tau_linearization_relative_l2_error=float(np.linalg.norm(actual - predicted) / np.linalg.norm(actual)),
                tau_linearization_max_abs_error=float(np.max(np.abs(actual - predicted))))


def run(root):
    destinations = [root / 'reports/image_projection.csv', root / 'reports/image_projection.json']
    destinations += [root / f'{power}w/numpy/image_cotangent.npz' for power in (150, 300)]
    for destination in destinations:
        if destination.exists():
            raise FileExistsError(destination)
    cfg = json.loads((root / '150w/reports/ad.json').read_text())['source_config']
    with np.load(cfg['target_archive'], allow_pickle=False) as target:
        target_boundary = target['boundary']
    visual = LocalWassersteinDensity(target_boundary[None], scales=cfg['normalization'])
    if visual.metadata != cfg['visual_loss']:
        raise RuntimeError('visual configuration changed')
    rows, metadata = [], {}
    for power in (150, 300):
        directory = root / f'{power}w/numpy'
        ad, baseline = read(directory / 'ad.npz'), read(directory / 'base.npz')
        image = visual.evaluate(ad['rectangular_boundary'][None], need_grad=True)
        gradient = image['gradient'].astype(np.float64)[0]
        np.testing.assert_allclose(image['total'], ad['loss'], rtol=0, atol=1e-6)
        current_baseline = visual.evaluate(baseline['boundary'][None])['total']
        metadata[str(power)] = dict(
            image_gradient_norm=float(np.linalg.norm(gradient)),
            recomputed_ad_loss=float(image['total']), saved_ad_loss=float(ad['loss']),
            recomputed_forward_baseline_loss=float(current_baseline),
            saved_forward_baseline_loss=float(baseline['loss']),
            baseline_image_offset_projection=float(np.sum(gradient * (
                baseline['boundary'].astype(np.float64) - ad['rectangular_boundary']))))
        np.savez_compressed(directory / 'image_cotangent.npz', gradient=image['gradient'])
        before = read(directory / 'base_events.npz')
        for path in sorted(directory.glob('*.npz')):
            if path.name.endswith('_events.npz') or not path.name.startswith(('grad_', 'fit_')):
                continue
            name, epsilon = path.stem.split('_')
            epsilon = float(epsilon)
            state = read(path)
            projected = float(np.sum(gradient * (state['boundary'].astype(np.float64)
                                                - baseline['boundary'])) / epsilon)
            predicted = float(ad['gradient_q'].astype(np.float64) @ (
                state['q'].astype(np.float64) - ad['q']) / epsilon)
            row = dict(power_W=power, direction=name, epsilon=epsilon,
                ad_slope=predicted, boundary_cotangent_slope=projected,
                projection_relative_error=(projected - predicted) / abs(predicted),
                scalar_loss_slope=float((float(state['loss']) - float(baseline['loss'])) / epsilon))
            if epsilon == 1e-5:
                row.update(event_time_check(before, read(path.with_name(path.stem + '_events.npz'))))
            rows.append(row)
    output = root / 'reports/image_projection.csv'
    with output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    (root / 'reports/image_projection.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata), flush=True)
    for row in rows:
        if row['epsilon'] == 1e-5:
            print(json.dumps(row), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    run(parser.parse_args().output_dir)
