"""Read one retained IN718 forward; seed survival is distinct from PF calibration."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from src.pf.calibration import in718_wd as case
from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    build_compact_sphere_stencil, compact_kernel_weight,
)
from src.pf.gaussian_nucleation.compact_sphere.threshold import truncated_gaussian_undercooling
from src.pf.tasks.analyze_in718_nucleation_baseline import candidate_crossing_times


def quantiles(values):
    return np.quantile(values, [0, .25, .5, .75, 1]).tolist() if np.size(values) else []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((args.reference_dir / 'config.json').read_text())
    nuc = config['nucleation']
    fixed, bank = case.load_frozen(config['fixed_inputs'])
    n = int(bank.accepted_count)
    sphere = case.SPHERE._replace(**nuc['sphere'])
    stencil = build_compact_sphere_stencil(case.model_config(), bank, sphere)
    targets = np.asarray(stencil.target_cell_indices[:n])
    zz, yy, xx = np.unravel_index(targets, (100, 100, 100))
    critical = np.asarray(truncated_gaussian_undercooling(bank.threshold_uniform,
        nuc['mean_undercooling_K'], nuc['std_undercooling_K']))
    times = candidate_crossing_times(fixed, bank, nuc['mean_undercooling_K'], nuc['std_undercooling_K'])
    with np.load(args.reference_dir / 'reference_yz.npz', allow_pickle=False) as data:
        eta = data['eta_yz']
        fired, resolved, blocked, eligible = [data[k][:n] for k in ('fired', 'resolved', 'blocked', 'eligible')]
    with np.load(args.reference_dir / 'site_history.npz', allow_pickle=False) as data:
        amplitude, site_q, history_fired = [data[k] for k in ('amplitude', 'q', 'fired')]
    assert np.array_equal(resolved, times >= 0)
    assert np.array_equal(history_fired[-1], fired)
    assert amplitude.shape == site_q.shape == history_fired.shape == (7500, n)
    assert amplitude.dtype == site_q.dtype == eta.dtype == np.float32
    assert np.isfinite(amplitude).all() and np.isfinite(site_q).all()
    fired_ids = np.flatnonzero(fired)
    first = np.argmax(history_fired[:, fired], axis=0)
    # First observation is at the end of the macrostep containing the insertion.
    offsets = np.asarray([0, 1, 10, 50, 100], np.int32)
    selected_steps = np.minimum(first[:, None] + offsets, 7499)
    sample_amplitude = amplitude[selected_steps, fired_ids[:, None]]
    sample_q = site_q[selected_steps, fired_ids[:, None]]
    ids = np.argmax(eta, axis=-1)
    on_yz = (xx == 50) & np.asarray(stencil.target_valid[:n])
    touching = fired & np.any(on_yz, axis=1)
    retained_ids, retained_regions, retained_pixels = [], set(), set()
    for site in np.flatnonzero(touching):
        ori = int(bank.orientations[site])
        components, _ = ndimage.label(ids == ori)
        hit = on_yz[site]
        regions = np.unique(components[zz[site, hit], yy[site, hit]])
        regions = regions[regions > 0]
        if regions.size:
            retained_ids.append(int(site))
            retained_regions.update((ori, int(region)) for region in regions)
        retained_pixels.update(zip(zz[site, hit].tolist(), yy[site, hit].tolist()))
    full_mask = np.zeros((201, 201), bool)
    a,b,c,d = case.BBOX
    full_mask[a:b,c:d] = fixed['mask']
    native_mask = full_mask[1:200:2, 1:200:2]
    q = np.sum(eta*eta, axis=-1)[::-1][native_mask]
    summary = dict(eligible=int(eligible.sum()), resolved=int(resolved.sum()),
        fired=int(fired.sum()), blocked=int(blocked.sum()),
        quantile_order=['min', 'q25', 'median', 'q75', 'max'],
        firing_time_us_quantiles=quantiles(times[fired]*1e6),
        firing_undercooling_K_quantiles=quantiles(critical[fired]),
        undercooling_definition='1533 K minus T, not liquidus minus T',
        post_insertion_macrostep_offsets=offsets.tolist(),
        assigned_center_eta_quantiles=[quantiles(sample_amplitude[:, i]) for i in range(len(offsets))],
        final_assigned_center_eta_quantiles=quantiles(amplitude[-1, fired]),
        insertion_alpha=sphere.insertion_alpha,
        radial_distance_um=[0, 1, 2, 3, 4, 5, 6],
        radial_w=[compact_kernel_weight(r, sphere.radius_um, sphere.interface_width_um) for r in range(7)],
        radial_alpha_w=[sphere.insertion_alpha*compact_kernel_weight(r, sphere.radius_um, sphere.interface_width_um) for r in range(7)],
        core_cells=int(np.count_nonzero(np.asarray(stencil.kernel_weights[0]) == 1)),
        support_cells=int(stencil.num_offsets), core_radius_um=sphere.radius_um-sphere.interface_width_um/2,
        support_radius_um=sphere.radius_um+sphere.interface_width_um/2,
        fired_support_volume_fraction=float(fired.sum()*stencil.num_offsets/1000000),
        fired_supports_intersecting_center_yz=int(touching.sum()),
        final_support_associated_nuclei_count=len(retained_ids),
        final_support_associated_regions_count=len(retained_regions),
        yz_original_seed_support_pixels=len(retained_pixels),
        lineage_limit='Same orientation connected regions intersecting seed supports; channel reuse prevents exact lineage attribution.',
        q_roi_quantiles=quantiles(q), q_roi_below_0p1_fraction=float(np.mean(q < .1)),
        q_roi_below_0p5_fraction=float(np.mean(q < .5)),
        health=config['reference_run'], acceptance_basis='Events, insertion survival and numerical health; morphology scales and WD are descriptive only',
        full_pf_F=0, full_pf_G=0)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    case.write_json(out/'config.json', summary)
    np.savez_compressed(out/'event_samples.npz', fired_site_ids=fired_ids,
        firing_times_s=times[fired], critical_undercooling_K=critical[fired],
        sampled_step_indices=selected_steps, assigned_center_eta=sample_amplitude, site_q=sample_q,
        final_assigned_center_eta=amplitude[-1, fired], final_q=site_q[-1, fired],
        yz_intersecting_site_ids=np.flatnonzero(touching), retained_site_ids=np.asarray(retained_ids),
        dominant_yz=ids, q_yz=np.sum(eta*eta, axis=-1), schema_version=np.int32(1))
    import matplotlib.pyplot as plt
    from figures.icces_figs.plot_style import apply_relative_frame_style
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':12, 'axes.grid':False})
    figures = out/'figures'
    figures.mkdir()
    r = np.linspace(0, 8, 161)
    weights = [compact_kernel_weight(x, sphere.radius_um, sphere.interface_width_um) for x in r]
    fig, ax = plt.subplots(figsize=(4.5,3.5), constrained_layout=True)
    ax.plot(r, weights, color='#888888', linewidth=2, label='w')
    ax.plot(r, np.asarray(weights)*sphere.insertion_alpha, color='#2166ac', linewidth=2, label='αw')
    ax.legend(frameon=False)
    ax.set(xlabel='Radius (µm)', ylabel='Insertion weight', ylim=(-.03,1.05))
    apply_relative_frame_style([ax])
    fig.savefig(figures/'insertion_profile.png', dpi=600)
    plt.close(fig)
    print(json.dumps(summary, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
