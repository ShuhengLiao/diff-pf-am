"""Single-writer, CPU-only A/B/C scoring, gradient aggregation and offline PNGs."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "0"

import numpy as np

from src.pf.tasks.stochastic_gradient import dists_abc_gradient_common as common
from src.pf.tasks.stochastic_gradient.run_dists_structure_10step_2um import validate_state


METRICS = ("melt_iou", "geometry_dice_loss", "boundary_mse")
COLORS = {"A": "#2166AC", "B": "#D95F02", "C": "#1B9E77", "T": "#7570B3", "S": "#E7298A"}


def compare_metrics(candidate, reference):
    deltas = {k: float(candidate[k] - reference[k]) for k in METRICS}
    gains = [deltas['melt_iou'], -deltas['geometry_dice_loss'], -deltas['boundary_mse']]
    return {"deltas_candidate_minus_reference": deltas,
            "numerically_non_degrading": all(v >= -1e-6 for v in gains),
            "at_least_one_improvement": any(v > 1e-6 for v in gains),
            "numerical_candidate_for_improvement": all(v >= -1e-6 for v in gains) and any(v > 1e-6 for v in gains),
            "all_tied": all(abs(v) <= 1e-6 for v in gains),
            "visual_review": "pending", "scientific_conclusion": "pending actual morphology review"}


def aggregate_gradients(args, root):
    source = root / "00_common/gpu"
    saved = common.geometry.read_arrays(source / "numpy/u0_gradients.npz")
    images = {k: saved[f'image_gradient_{k}'] for k in common.KINDS}
    gradients = {k: saved[f'q_gradient_{k}'] for k in common.KINDS}
    rows, components, _ = common.gradient_diagnostics(images, gradients, saved['q0'], saved['q_fit'], saved['basis'],
                                                      saved['power0_W'], saved['power_fit_W'])
    checks = {"CPU": common.read_json(root / '00_common/cpu/reports/gradient_checks.json'),
              "A_q": common.read_json(source / 'reports/gradient_checks.json')['A_q'],
              "q_reference_rule": "atol=1e-6 + rtol=1e-4 times absolute reference, all 12 components",
              "cancellation_R_is_not_a_closure_test": True}
    for group in common.GROUPS:
        run = Path(args.a_run) if group == 'A' else root / common.RUN_NAMES[group]
        first = run / 'numpy/update_00.npz'
        if group != 'A':
            path = run / 'reports/u0_check.json'
            checks[f'{group}_u0'] = common.read_json(path) if path.exists() else {"status": "not_started"}
            direct_path = run / 'numpy/u0_direct_gradient.npz'
            if direct_path.exists():
                direct = common.geometry.read_arrays(direct_path)
                saved[f'direct_q_gradient_{group}'] = direct['gradient_q']
                saved[f'direct_q_gradient_source_{group}'] = np.asarray(str(direct_path))
        if first.exists():
            step = common.geometry.read_arrays(first)
            common.add_actual_step(rows, components, group, step, gradients, saved['q0'], saved['q_fit'], saved['power0_W'], saved['power_fit_W'])
            saved.update({f'actual_{group}_first_step_{k}': v for k, v in step.items()})
            saved[f'actual_{group}_first_step_source'] = np.asarray(str(first))
    normalized_power = [{'kind': k, 'bin': i + 1, 'delta_P_W': float(v)}
                        for k in common.KINDS for i, v in enumerate(saved[f'normalized_delta_P_W_{k}'])]
    actual_power = [{'group': g, 'bin': i + 1, 'delta_P_W': float(v),
                     'power_before_W': float(saved['power0_W'][i]),
                     'power_after_W': float(saved[f'actual_{g}_first_step_next_power_W'][i])}
                    for g in common.GROUPS if f'actual_{g}_first_step_delta_P_W' in saved
                    for i, v in enumerate(saved[f'actual_{g}_first_step_delta_P_W'])]
    common.io.write_csv(root / 'reports/normalized_power_directions.csv', normalized_power)
    common.io.write_csv(root / 'reports/adam_first_step_power.csv', actual_power)
    common.io.write_csv(root / 'reports/gradient_components.csv', components)
    common.io.write_csv(root / 'reports/gradient_metrics.csv', rows)
    common.io.write_json(root / 'reports/gradient_checks.json', checks)
    common.write_new_arrays(root / 'numpy/u0_gradients.npz', saved)
    return saved


def state_metrics(group, path, visual, target, fit):
    state = common.geometry.read_arrays(path)
    if group != 'A':
        validate_state(state)
    scores, _ = common.offline.score_boundary(visual, state['boundary'], state_name=f'{group}_u{int(state["update"]):02d}')
    training_error = abs(scores[f'total_{group}'] - float(state['total_loss']))
    if training_error > 1e-6:
        raise RuntimeError(f'retained training score did not reproduce: {group} {path.name} ({training_error})')
    power = state['power_W'].astype(np.float64)
    result = {'group': group, 'update': int(state['update']), 'training_loss': float(state['total_loss']),
              'training_rescore_error': training_error, 'raw_T': scores['texture_A'], 'raw_S': scores['structure_A'],
              **scores, **common.offline.common_metrics(state, target, fit),
              'P_min_W': float(power.min()), 'P_max_W': float(power.max()), 'P_mean_W': float(power.mean()),
              'P_front_mean_W': float(power[:67].mean()), 'P_back_mean_W': float(power[67:].mean()),
              'P_front_minus_back_W': float(power[:67].mean() - power[67:].mean()),
              'power_slew_L2_W': float(np.linalg.norm(np.diff(power))), 'power_total_variation_W': float(np.abs(np.diff(power)).sum()),
              'q_distance_to_fit': float(np.linalg.norm(state['q'].astype(np.float64) - fit['coefficients_W'] / 700.)),
              'state_path': str(path), 'finite': bool(state['finite']),
              **{k: int(state[k]) for k in common.offline.HEALTH[1:]},
              'fired': int(np.count_nonzero(state['fired'])), 'blocked': int(np.count_nonzero(state['blocked']))}
    result.update({f'q_{i + 1:02d}': float(v) for i, v in enumerate(state['q'])})
    result.update({f'P_bin_{i + 1:03d}_W': float(v) for i, v in enumerate(power)})
    return result


def morphology_state(args, root, group, update):
    if group == 'A':
        path = Path(args.a_run) / 'numpy/morphology_forward_states.npz'
        with np.load(path, allow_pickle=False) as archive:
            index = list(archive['candidate_updates']).index(update)
            state = {k: archive[k] for k in ('shape_zyx', 'xz_index', 'spacing_mm', 'colors', 'liquidus_temperature')}
            state.update(eta=archive['eta'][index], maximum_temperature=archive['maximum_temperature'][index],
                         power_W=archive['power_schedules_W'][index])
        small = common.geometry.read_arrays(Path(args.a_run) / f'numpy/u{update:02d}.npz')
    else:
        path = root / common.RUN_NAMES[group] / f'numpy/full_u{update:02d}.npz'
        if not path.exists():
            return None
        state = common.geometry.read_arrays(path)
        validate_state(state, full=True)
        small = common.geometry.read_arrays(root / common.RUN_NAMES[group] / f'numpy/u{update:02d}.npz')
    if not np.array_equal(state['power_W'], small['power_W']):
        raise RuntimeError('morphology and power state association changed')
    return state


def plot_results(args, root, groups, target, fit, gradients):
    import matplotlib.pyplot as plt
    from src.pf.tasks.stochastic_gradient.analyze_bspline_dists_region_vgg_2um import figure_style, save_figure
    from src.pf.tasks.stochastic_gradient.plot_normalized_bspline_roi_design_50step_2um import _morphology_fields

    figure_style()
    all_rows = [row for rows in groups.values() for row in rows]
    score_max = max(row[f'total_{g}'] for row in all_rows for g in common.GROUPS) * 1.1
    metric_limits = {}
    for key in METRICS:
        values = [row[key] for row in all_rows]
        margin = max((max(values) - min(values)) * .08, .005)
        metric_limits[key] = (max(0, min(values) - margin), max(values) + margin)
    paths = []
    for group, rows in groups.items():
        output = root / common.RUN_NAMES[group] / 'figures'
        output.mkdir(parents=True, exist_ok=True)
        x = [r['update'] for r in rows]
        fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
        for objective in common.GROUPS:
            axes[0].plot(x, [r[f'total_{objective}'] for r in rows], marker='o', color=COLORS[objective], label=objective)
        for key, label, color in ((f'texture_{group}', 'Texture', COLORS['T']), (f'structure_{group}', 'Structure', COLORS['S'])):
            axes[1].plot(x, [r[key] for r in rows], marker='o', label=label, color=color)
        for ax, label in zip(axes, ('DISTS loss', 'Training loss contribution')):
            ax.set(xlabel='Update', ylabel=label, xlim=(0, 10), ylim=(0, score_max), xticks=range(0, 11, 2))
            ax.legend(frameon=False)
        path = output / 'scores_and_contributions.png'
        save_figure(fig, axes, path)
        paths.append(str(path))
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
        for ax, key, label in zip(axes, METRICS, ('Target melt IoU', 'Target soft Dice loss', 'Target boundary MSE')):
            ax.plot(x, [r[key] for r in rows], marker='o', color=COLORS[group])
            ax.set(xlabel='Update', ylabel=label, xlim=(0, 10), ylim=metric_limits[key], xticks=range(0, 11, 2))
        path = output / 'target_metrics.png'
        save_figure(fig, axes, path)
        paths.append(str(path))
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for key, label, color in (('P_front_mean_W', 'Front', COLORS['A']), ('P_back_mean_W', 'Back', COLORS['B'])):
            axes[0].plot(x, [r[key] for r in rows], marker='o', label=label, color=color)
        front_back = [r[k] for r in all_rows for k in ('P_front_mean_W', 'P_back_mean_W')]
        axes[0].set(xlabel='Update', ylabel='Mean power (W)', xlim=(0, 10),
                    ylim=(min(front_back) - 5, max(front_back) + 5), xticks=range(0, 11, 2))
        for update, color in ((0, '#777777'), (1, COLORS['A']), (10, COLORS['B'])):
            row = next((r for r in rows if r['update'] == update), None)
            if row:
                axes[1].plot(np.linspace(0, 1, 134), [row[f'P_bin_{i + 1:03d}_W'] for i in range(134)], label=f'u{update}', color=color)
        axes[1].plot(np.linspace(0, 1, 134), fit['power_W'], color=COLORS['C'], linestyle='--', label='Power fit')
        axes[1].plot(np.linspace(0, 1, 134), target['power_W'], color='#202124', linestyle=':', label='Target step')
        axes[1].set(xlabel='Normalized time', ylabel='Power (W)', ylim=(0, 700), xlim=(0, 1))
        for ax in axes:
            ax.legend(frameon=False, fontsize=8)
        path = output / 'power_evolution.png'
        save_figure(fig, axes, path)
        paths.append(str(path))
        for update in (1, 10):
            state = morphology_state(args, root, group, update)
            if state is None:
                continue
            fig, axes = plt.subplots(1, 2, figsize=(11.8, 2.6))
            for ax, one, label in zip(axes, (state, target), (f'{group} u{update}', 'Target')):
                data = {**one, 'eta': one['eta'][None], 'maximum_temperature': one['maximum_temperature'][None]}
                fields = _morphology_fields(data, 0)
                for key in ('orientation_rgb', 'boundary_rgba'):
                    ax.imshow(fields[key], origin='lower', interpolation='nearest', extent=(0, 520, 0, 100), aspect='equal')
                ax.set(xlim=(0, 520), ylim=(0, 100), xlabel=r'$x$ (µm)', ylabel=r'$z$ (µm)')
                ax.text(.5, 1.06, label, transform=ax.transAxes, ha='center', va='bottom')
            path = output / f'morphology_u{update:02d}_target.png'
            save_figure(fig, axes, path)
            paths.append(str(path))
    diagnostic_figures = root / '00_common/figures'
    diagnostic_figures.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for kind in common.KINDS:
        ax.plot(range(1, 13), gradients[f'q_gradient_{kind}'], marker='o', color=COLORS[kind], label=kind)
    ax.set(xlabel='Control point', ylabel='q gradient', xticks=range(1, 13))
    ax.legend(frameon=False, ncol=5, fontsize=8)
    path = diagnostic_figures / 'q_gradients.png'
    save_figure(fig, [ax], path)
    paths.append(str(path))
    # Native boundary coordinates and one common signed color scale.
    limit = max(float(np.abs(gradients[f'image_gradient_{k}']).max()) for k in common.KINDS)
    fig, axes = plt.subplots(5, 1, figsize=(8.4, 10.8))
    for ax, kind in zip(axes, common.KINDS):
        heatmap = ax.imshow(gradients[f'image_gradient_{kind}'], origin='lower', cmap='RdBu_r',
                  vmin=-limit if limit else -1, vmax=limit if limit else 1, aspect='auto', interpolation='nearest')
        fig.colorbar(heatmap, ax=ax, pad=.02, label='Image gradient')
        ax.set(xlabel='Boundary x index', ylabel='Boundary z index')
        ax.text(.5, 1.04, kind, transform=ax.transAxes, ha='center', va='bottom')
    path = diagnostic_figures / 'native_image_gradients.png'
    save_figure(fig, axes, path)
    paths.append(str(path))
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('ab-root', 'a-run', 'fit-archive', 'target-boundary', 'output-root'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--source-commit', required=True)
    args = parser.parse_args()
    root = args.output_root
    if (root / 'reports/analysis_summary.json').exists() or (root / 'numpy/u0_gradients.npz').exists():
        raise FileExistsError('unified postprocessing output already exists')
    cfg, _, _, fit, target_boundary = common.load_inputs(args)
    from src.pf.tasks.stochastic_gradient.evaluate_bspline_hard_target_reachability_2um import load_hard_target
    target = load_hard_target(cfg['target']['path'], expected_sha256=cfg['target']['sha256'])
    target.update(boundary=target_boundary, power_W=target['P_active'],
                  maximum_temperature_xz=target['maximum_temperature'].reshape(target['shape_zyx'])[:, int(target['xz_index'])])
    visual = common.load_visual(target_boundary, root, 1, 4)
    gradients = aggregate_gradients(args, root)
    groups, statuses = {}, {}
    for group in common.GROUPS:
        source = args.a_run if group == 'A' else root / common.RUN_NAMES[group]
        paths = sorted((source / 'numpy').glob('u[0-9][0-9].npz'))
        if not paths:
            statuses[group] = {'complete': False, 'status': 'no_saved_states'}
            continue
        groups[group] = [state_metrics(group, path, visual, target, fit) for path in paths]
        destination = root / common.RUN_NAMES[group]
        common.io.write_csv(destination / 'reports/state_metrics.csv', groups[group])
        original_summary = common.read_json(source / 'reports/summary.json')
        statuses[group] = {'complete': True if group == 'A' else original_summary['complete'],
                           'source': str(source), 'original_status': original_summary['status'],
                           'source_commit': original_summary['source_commit'],
                           'available_updates': [r['update'] for r in groups[group]],
                           'historical_archive_recovery': str(source / 'reports/archive_recovery.json') if group == 'A' else None}
        if group == 'A':
            common.io.write_json(destination / 'reports/source.json', statuses[group])
    comparisons = {}
    for left, right in (('B', 'A'), ('C', 'A'), ('C', 'B')):
        candidates = [next((r for r in groups.get(g, []) if r['update'] == 10), None) for g in (left, right)]
        comparisons[f'{left}_versus_{right}'] = compare_metrics(*candidates) if all(candidates) else {'available': False, 'reason': 'u10 missing'}
    for group, rows in groups.items():
        last = next((r for r in rows if r['update'] == 10), None)
        comparisons[f'{group}_u10_versus_u0'] = compare_metrics(last, rows[0]) if last else {'available': False}
    paths = plot_results(args, root, groups, target, fit, gradients)
    common.io.write_json(root / 'reports/comparisons.json', comparisons)
    common.io.write_json(root / 'reports/analysis_summary.json', {'complete': True, 'formal_runs_all_complete': all(s['complete'] for s in statuses.values()),
                         'groups': statuses, 'source_commit': args.source_commit, 'figures': paths,
                         'reference_for_unqualified_metrics': 'original Target',
                         'scientific_decision': 'pending human review of u1/u10 actual morphology',
                         'new_pf_evaluations_in_postprocessing': 0})
    print(f'Postprocessed A/B/C retained states; rendered {len(paths)} PNGs; no PF calls', flush=True)


if __name__ == '__main__':
    main()
