"""Extract retained Recover Target/u0/Best XZ labels on the archive host."""
import argparse
import json
from pathlib import Path
import numpy as np


def collect(run_dir, output):
    summary = json.loads((run_dir/'output/summary.json').read_text())
    assert summary['task'] == 'recover' and summary['finished']
    best = int(summary['best_update'])
    paths = [Path(summary['target']), run_dir/'output/numpy/u00.npz',
             run_dir/f'output/numpy/u{best:02d}.npz']
    labels, colors = [], []
    for i, path in enumerate(paths):
        with np.load(path, allow_pickle=False) as a:
            eta = a['eta_xz']
            assert eta.shape == (50,260,20) and np.isfinite(eta).all()
            labels.append(eta.argmax(-1).astype(np.int16))
            np.testing.assert_array_equal(a['shape_zyx'], [50,100,260])
            np.testing.assert_allclose(a['spacing_mm'], .002)
            assert int(a['xz_index']) == 50
            colors.append(a['colors'])
            if i == 0:
                boundary = a['boundary'].copy()
                np.testing.assert_array_equal(a['boundary_extent_xz_um'], [0,520,0,100])
                assert str(a['task']) == 'recover' and bool(a['target_locked'])
            else:
                assert int(a['update']) == (0 if i == 1 else best)
    for color in colors[1:]:
        np.testing.assert_allclose(colors[0], color)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output, states=np.array(['Target','u0',f'u{best}']),
                        labels_xz=np.stack(labels), target_boundary=boundary,
                        spacing_zx_um=np.array([2.,2.]), domain_xz_um=np.array([0.,520.,0.,100.]),
                        source_archives=np.array([str(p) for p in paths]),
                        experiment_commit=np.array(summary['experiment_commit']),
                        orientation_colors=colors[0], best_update=np.int32(best))
    print(output)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    collect(args.run_dir,args.output)
