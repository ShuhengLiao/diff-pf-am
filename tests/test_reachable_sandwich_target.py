"""Native mapping and seam checks without a PF solve."""
import sys
from pathlib import Path

import numpy as np

TASKS = Path(__file__).parents[1]/'src/pf/tasks/stochastic_gradient'
sys.path.insert(0, str(TASKS))
import build_new_reachable_sandwich_target as builder
from run_full_domain_tao import configure_normalization


def test_crops_and_endpoint_are_exact_outside_four_sample_seams():
    arrays = [np.broadcast_to(np.arange(521, dtype=np.float32)+1000*i,(101,521)).copy() for i in range(3)]
    hard, mixed = builder.compose(arrays)
    assert hard.shape == mixed.shape == (101,521)
    np.testing.assert_array_equal(hard[:,:200], arrays[0][:,20:220])
    np.testing.assert_array_equal(hard[:,200:320], arrays[1][:,60:180])
    np.testing.assert_array_equal(hard[:,320:], arrays[2][:,300:501])
    outside = np.ones(521,bool)
    for seam in (200,320): outside[seam-2:seam+2] = False
    np.testing.assert_array_equal(mixed[:,outside],hard[:,outside])
    np.testing.assert_array_equal(mixed[:,-1], arrays[2][:,500])


def test_native_mapping_and_archive_roundtrip(tmp_path):
    labels = np.broadcast_to(np.arange(260)%20,(50,260)).astype(np.int16)
    donors = {n:dict(labels=labels,eta_xz=np.eye(20,dtype=np.float32)[labels],
                    colors=np.ones((20,3),np.float32),melted=np.ones((50,260),bool),source=n+'.npz')
              for n in set(builder.SOURCES)}
    target=builder.construct(donors)
    expected=np.concatenate([labels[:,10:110],labels[:,30:90],labels[:,10:110][:,::-1]],axis=1)
    np.testing.assert_array_equal(target['native_labels_xz'],expected)
    np.testing.assert_array_equal(target['translations_xz_px'],[[-20,0],[140,0],[540,0]])
    np.testing.assert_array_equal(target['scale_factors_xz'],[[1,1],[1,1],[-1,1]])
    np.testing.assert_array_equal(target['native_labels_xz'][:,160:],target['native_labels_xz'][:,:100][:,::-1])
    path=tmp_path/'target.npz'
    np.savez_compressed(path,**target)
    with np.load(path,allow_pickle=False) as saved:
        for key,value in target.items():
            np.testing.assert_array_equal(saved[key],value)
            assert saved[key].dtype == np.asarray(value).dtype
    reference=builder.construct(donors,(40,160))
    np.testing.assert_array_equal(reference['native_labels_xz'][:,100:160],labels[:,20:80])


def test_replacement_leaves_scale_for_first_callback_and_legacy_freezes():
    from types import SimpleNamespace
    for fresh in (True,False):
        visual=SimpleNamespace(scales=None,freeze_count=0)
        visual.freeze_scales=lambda v:setattr(visual,'scales',v)
        configure_normalization(visual,18.,fresh)
        assert visual.freeze_count == (0 if fresh else 1)
        assert visual.scales == (None if fresh else dict(wd0=18.,density0=1.))


def test_launcher_forwards_one_fresh_sandwich_50_update_job(tmp_path):
    import subprocess
    root=tmp_path/'run'
    (root/'code').mkdir(parents=True)
    (root/'code/launch_full_domain_tao.sh').write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    target=tmp_path/'target.npz'
    target.touch()
    command=['bash',str(TASKS/'launch_new_reachable_sandwich_50iter.sh'),
             str(root),'baseline','python','commit','petsc','blas','torch',str(target),'0']
    result=subprocess.run(command,check=True,text=True,capture_output=True)
    assert result.stdout.splitlines() == [str(root),'baseline','python','commit','sandwich',
                                         'petsc','','torch','0','50','',str(target)]
    result=subprocess.run(command+['existing-runtime'],check=True,text=True,capture_output=True)
    assert result.stdout.splitlines() == [str(root),'baseline','python','commit','sandwich',
                                         'petsc','existing-runtime','torch','0','50','',str(target)]
