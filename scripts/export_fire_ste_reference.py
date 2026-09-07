"""Export small frozen-u0 inputs; retain full morphology on its original host."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from src.pf.vgg_design.local_wd_density_loss import LocalWassersteinDensity


def export(source, output):
    if output.exists():
        raise FileExistsError(output)
    cfg = json.loads((source / 'reports/run_config.json').read_text())
    with np.load(source / 'numpy/u00.npz', allow_pickle=False) as archive:
        state = {k: archive[k] for k in archive.files}
    with np.load(cfg['target_archive'], allow_pickle=False) as archive:
        target = {k: archive[k] for k in archive.files}
    visual = LocalWassersteinDensity(target['boundary'][None], scales=cfg['loss']['normalization'])
    if visual.metadata != cfg['visual_loss']:
        raise RuntimeError('source visual configuration changed')
    evaluated = visual.evaluate(state['boundary'][None], need_grad=True)
    np.testing.assert_array_equal(evaluated['total'], state['total_loss'])
    # One raw-array digest verifies exact full-eta identity across hosts without
    # transferring the large morphology archive. No archive/file hashing.
    with np.load(source / 'numpy/morphology/u00.npz', allow_pickle=False) as archive:
        eta = np.ascontiguousarray(archive['eta'])
        digest = dict(shape=list(eta.shape), dtype=str(eta.dtype),
                      sha256=hashlib.sha256(memoryview(eta).cast('B')).hexdigest())
    (output / 'reports').mkdir(parents=True)
    (output / 'numpy').mkdir()
    (output / 'inputs').mkdir()
    shutil.copyfile(source / 'reports/run_config.json', output / 'reports/run_config.json')
    shutil.copyfile(source / 'numpy/controller.npz', output / 'numpy/controller.npz')
    shutil.copyfile(Path(cfg['input_dir']) / 'seed2_raster.tesr', output / 'inputs/seed2_raster.tesr')
    np.savez_compressed(output / 'numpy/u00.npz', **state)
    np.savez_compressed(output / 'numpy/target.npz', **target)
    np.savez_compressed(output / 'numpy/image_gradient.npz', gradient=evaluated['gradient'])
    (output / 'reports/eta_identity.json').write_text(json.dumps(digest,indent=2)+'\n')
    print(json.dumps(dict(source=str(source), output=str(output), loss=float(evaluated['total']),
                         gradient_norm=float(np.linalg.norm(evaluated['gradient'])),pf_calls=0)),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    export(a.source,a.output)
