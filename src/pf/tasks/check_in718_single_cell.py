"""Local insertion-map check and discrete kernel slice; no PF evolution or AD."""
import argparse
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt

from src.pf.calibration import in718_wd as case
from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    build_compact_sphere_stencil, compact_sphere_offsets,
)
from src.pf.gaussian_nucleation.hard_v2.event import implant_nucleus
from figures.icces_figs.plot_style import apply_relative_frame_style


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    _, bank = case.load_frozen(cfg['fixed_inputs'])
    sphere = case.SPHERE._replace(**cfg['nucleation']['sphere'])
    assert sphere.single_cell and sphere.insertion_alpha == 1
    model = case.model_config()
    actual = build_compact_sphere_stencil(model, bank, sphere)
    n = bank.accepted_count
    np.testing.assert_array_equal(actual.target_cell_indices[:n, 0], bank.site_linear_indices)
    np.testing.assert_array_equal(actual.kernel_weights[:n], np.ones((n, 1)))
    assert actual.num_offsets == 1
    assert case.SPHERE.single_cell is False
    small_model = case.model_config((9, 9, 9))
    center = np.ravel_multi_index((4, 4, 4), (9, 9, 9))
    small_bank = bank._replace(site_linear_indices=jnp.array([center]), accepted_count=1,
        threshold_uniform=bank.threshold_uniform[:1], orientations=bank.orientations[:1],
        priority=bank.priority[:1])
    stencil = build_compact_sphere_stencil(small_model, small_bank, sphere)
    before = jnp.full((729, 30), .02, dtype=jnp.float32)
    after = np.asarray(implant_nucleus(before, 0, stencil, insertion_alpha=1.))
    expected = np.asarray(before).copy()
    expected[center] = 0
    expected[center, int(bank.orientations[0])] = 1
    np.testing.assert_array_equal(after, expected)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    figdir = out/'figures'
    figdir.mkdir()
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.grid': False})
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.5), layout='constrained')
    counts = []
    for ax, kernel, label in zip(axes, (sphere._replace(single_cell=False), sphere),
                                ('r4 / width4', 'Single cell')):
        offsets = compact_sphere_offsets(model, kernel)
        counts.append(len(offsets))
        plane = np.zeros((7, 7))
        for dz, dy, dx, weight in offsets:
            if dx == 0:
                plane[dz + 3, dy + 3] = weight
        im = ax.imshow(plane, origin='lower', extent=(-7, 7, -7, 7),
                       vmin=0, vmax=1, cmap='viridis', interpolation='nearest')
        ax.set_title(label)
        ax.set_xlabel('y offset (µm)'); ax.set_ylabel('z offset (µm)')
        ax.tick_params(direction='in', top=False, right=False)
    assert counts == [93, 1]
    fig.colorbar(im, ax=list(axes), shrink=.8, label='Insertion weight')
    apply_relative_frame_style(axes)
    fig.savefig(figdir/'single_cell_kernel.png', dpi=600)
    plt.close(fig)
    result = dict(passed=True, r4_nonzero_points=counts[0], single_cell_nonzero_points=counts[1],
        center_weight=1., other_weights=0., cell_size_um=[2, 2, 2], bank_sites=n,
        insertion_map_exact=True, surrounding_cells_unchanged=True, full_pf_F=0, full_pf_G=0)
    case.write_json(out/'config.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
