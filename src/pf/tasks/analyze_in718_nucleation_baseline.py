"""Compare one fixed-bank radius candidate with the retained IN718 reference."""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy import ndimage

from src.pf.calibration import in718_wd as case
from src.pf.gaussian_nucleation.compact_sphere.threshold import truncated_gaussian_undercooling
from src.pf.tasks.analyze_vgg_boundary_statistics import count_true_runs, thin_boundary


def boundary_metrics(boundary, mask):
    """Pooled intercepts; no artificial intersection on a boundary-free line."""
    mask = np.asarray(mask, bool)
    skeleton = thin_boundary((np.asarray(boundary) > 0) & mask)
    counts = [sum(count_true_runs(row & region) for row, region in zip(b, m))
              for b, m in ((skeleton, mask), (skeleton.T, mask.T))]
    length = int(mask.sum())  # All input pixels have the frozen 1 um spacing.
    scales = [length / n if n else None for n in counts]
    return dict(intercept_y_um=scales[0], intercept_z_um=scales[1],
                intercept_y_count=counts[0], intercept_z_count=counts[1],
                measured_length_per_direction_um=length,
                boundary_density_per_um=sum(counts) / (2 * length) if length else None), skeleton


def component_counts(labels, mask, *, cut_boundary=None):
    """Four-connected same-label sections, including separately counted edge cuts."""
    structure = ndimage.generate_binary_structure(2, 1)
    rim = (mask & ~ndimage.binary_erosion(mask, structure=structure, border_value=0)
           if cut_boundary is None else cut_boundary)
    total = cut = 0
    for value in np.unique(labels[mask]):
        components, count = ndimage.label(mask & (labels == value), structure=structure)
        total += count
        cut += np.count_nonzero(np.unique(components[rim]))
    return dict(section_component_count=int(total), mask_cut_component_count=int(cut),
                interior_component_count=int(total - cut))


def scale_decision(experiment, candidate):
    keys = ('intercept_y_um', 'intercept_z_um', 'boundary_density_per_um')
    ratios = {key: candidate[key] / experiment[key]
              if candidate[key] is not None and experiment[key] not in (None, 0) else None
              for key in keys}
    return 'descriptive_only_not_a_nucleation_acceptance_test', ratios


def candidate_crossing_times(fixed, bank, mean=12., std=6.):
    """Recover one-shot crossing times from site thermal history, without PF."""
    temperature = case.temperature_for_process(fixed['centroids'][np.asarray(bank.site_linear_indices)])
    process = jnp.asarray(case.THERMAL, jnp.float32)
    critical = truncated_gaussian_undercooling(bank.threshold_uniform, mean, std)
    initial = temperature(0, process).reshape(-1)

    def step(carry, n):
        previous, peak, times = carry
        current = temperature(n + 1, process).reshape(-1)
        peak = jnp.maximum(peak, current - 1609.)
        g0, g1 = 1533. - previous - critical, 1533. - current - critical
        crossing = (g0 < 0) & (g1 >= 0) & (g1 > g0) & (peak >= 0) & (times < 0)
        fraction = -g0 / jnp.where(g1 > g0, g1 - g0, 1.)
        times = jnp.where(crossing, (n + fraction) * case.DT, times)
        return (current, peak, times), None

    return np.asarray(jax.jit(lambda: jax.lax.scan(step,
        (initial, initial - 1609., jnp.full(initial.shape, -1., jnp.float32)),
        jnp.arange(case.N_STEPS, dtype=jnp.int32))[0][2])())


def simulation_metrics(path, mask, times):
    with np.load(path, allow_pickle=False) as archive:
        if int(archive['schema_version']) != 1 or str(archive['role']) != 'reference':
            raise ValueError('Unexpected reference archive')
        eta = archive['eta_yz'].copy()
        fired, blocked, resolved = (archive[name][:times.size].copy()
                                    for name in ('fired', 'blocked', 'resolved'))
    if eta.shape != (100, 100, 30) or eta.dtype != np.float32 or not np.isfinite(eta).all():
        raise ValueError('Invalid retained YZ state')
    hard = np.asarray(case.observation(eta, mask, hard=True))
    metrics, skeleton = boundary_metrics(hard, mask)
    # Edge-renderer cell centers occupy odd indices on the native 201 grid.
    full_mask = np.zeros((201, 201), bool)
    r0, r1, c0, c1 = case.BBOX
    full_mask[r0:r1, c0:c1] = mask
    native_mask = full_mask[1:200:2, 1:200:2]
    ids = np.argmax(eta, axis=-1)[::-1]
    metrics.update(component_counts(ids, native_mask))
    q = np.sum(eta * eta, axis=-1)[::-1]
    selected = q[native_mask]
    fire_times = times[fired]
    if np.any(fire_times < 0) or not np.array_equal(resolved, times >= 0):
        raise ValueError('Thermal crossing reconstruction disagrees with retained lifecycle')
    metrics.update(fired_count=int(fired.sum()), blocked_count=int(blocked.sum()),
        resolved_count=int(resolved.sum()), q_roi_min=float(selected.min()),
        q_roi_max=float(selected.max()), q_roi_below_0p1_fraction=float(np.mean(selected < .1)),
        q_roi_below_0p5_fraction=float(np.mean(selected < .5)),
        fired_time_range_us=[float(fire_times.min() * 1e6), float(fire_times.max() * 1e6)]
            if fire_times.size else None)
    return metrics, dict(eta_yz=eta, hard_boundary=hard, skeleton=skeleton,
                        fired=fired, blocked=blocked, resolved=resolved)


def plot_comparison(output, arrays, radius, mean=12., std=6., labels=None, filename='morphology_comparison.png'):
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from figures.icces_figs.plot_style import apply_relative_frame_style

    installed = {font.name for font in font_manager.fontManager.ttflist}
    font = next(name for name in ('Arial', 'Helvetica', 'DejaVu Sans') if name in installed)
    plt.rcParams.update({'font.family': font, 'font.size': 12, 'axes.labelsize': 13,
        'mathtext.fontset': 'custom', 'mathtext.rm': font, 'mathtext.it': font + ':italic',
        'mathtext.bf': font + ':bold', 'mathtext.fallback': 'stix', 'axes.grid': False,
        'axes.edgecolor': '#202020', 'text.color': '#202020', 'savefig.facecolor': 'white'})
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8), constrained_layout=True)
    for ax, key, title in zip(axes, ('experiment', 'old_hard_boundary', 'candidate_hard_boundary'),
                             labels or ('a  Experiment', 'b  Old r = 8 µm, 12 ± 6 K',
                              f'c  New r = {radius:g} µm, {mean:g} ± {std:g} K')):
        ax.imshow(arrays[key], cmap='gray_r', vmin=0, vmax=1, origin='upper',
                  extent=(22, 178, 150, 0), interpolation='nearest')
        ax.text(.01, 1.035, title, transform=ax.transAxes, ha='left', va='bottom')
        ax.set_xlabel('y (µm)'); ax.set_ylabel('Depth (µm)')
        ax.tick_params(direction='in', top=False, right=False)
    apply_relative_frame_style(axes)
    fig.savefig(output / filename, dpi=600)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--old-reference', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--old-label')
    parser.add_argument('--candidate-label')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    candidate_config = json.loads((args.candidate.parent / 'config.json').read_text())
    radius = candidate_config['nucleation']['sphere']['radius_um']
    fixed, bank = case.load_frozen(config['fixed_inputs'])
    mask = fixed['mask'].astype(bool)
    experiment = fixed['target_boundary']
    exp_metrics, exp_skeleton = boundary_metrics(experiment, mask)
    # This is a boundary-image segmentation count, not EBSD grain reconstruction.
    exp_metrics.update(component_counts(np.zeros(mask.shape, np.int32),
        mask & ~(experiment > 0), cut_boundary=mask & ~ndimage.binary_erosion(mask)))
    exp_metrics['component_count_definition'] = '4-connected boundary-free regions; open boundaries can merge grains'
    old_config = json.loads((args.old_reference.parent / 'config.json').read_text())
    times = candidate_crossing_times(fixed, bank,
        old_config['nucleation']['mean_undercooling_K'],
        old_config['nucleation']['std_undercooling_K'])
    old_metrics, old = simulation_metrics(args.old_reference, mask, times)
    candidate_times = candidate_crossing_times(fixed, bank,
        candidate_config['nucleation']['mean_undercooling_K'],
        candidate_config['nucleation']['std_undercooling_K'])
    new_metrics, new = simulation_metrics(args.candidate, mask, candidate_times)
    decision, ratios = scale_decision(exp_metrics, new_metrics)
    health = candidate_config['reference_run']
    if (not health['finite'] or any(health[k] for k in
            ('overflow_count', 'invalid_time_count', 'ordering_error_count'))
            or health['eta_min'] < -1e-5 or health['eta_max'] > 1 + 1e-5):
        decision = 'stop_numerical_health'
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    arrays = dict(mask=mask, experiment=experiment, experiment_skeleton=exp_skeleton,
        crossing_times_s=times, bbox=np.asarray(case.BBOX),
        **{'old_' + k: v for k, v in old.items()},
        **{'candidate_' + k: v for k, v in new.items()})
    np.savez_compressed(out / 'comparison.npz', **arrays)
    summary = dict(experiment=exp_metrics, old_reference=old_metrics, candidate=new_metrics,
        candidate_to_experiment=ratios, decision=decision, radius_um=radius,
        profile_width_um=candidate_config['nucleation']['sphere']['interface_width_um'],
        bank_accepted_count=int(bank.accepted_count), bank_spacing_um=float(bank.minimum_center_spacing_um),
        config=str(args.config.resolve()), old_reference_path=str(args.old_reference.resolve()),
        candidate_path=str(args.candidate.resolve()), runtime=case.runtime_metadata(),
        health=health, full_pf_F=0, full_pf_G=0)
    case.write_json(out / 'config.json', summary)
    figures = out / 'figures'
    figures.mkdir()
    plot_comparison(figures, arrays, radius,
        candidate_config['nucleation']['mean_undercooling_K'],
        candidate_config['nucleation']['std_undercooling_K'],
        labels=('a  Experiment', args.old_label, args.candidate_label)
            if args.old_label and args.candidate_label else None)
    print(json.dumps(summary, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
