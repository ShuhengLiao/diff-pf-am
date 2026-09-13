"""Prepare one higher-density bank with the archived generation geometry."""
import argparse
import json
from pathlib import Path
import numpy as np
from src.pf.calibration import in718_wd as case
from src.pf.gaussian_nucleation.compact_sphere.bank import build_compact_sphere_bank, summarize_compact_sphere_bank
from src.pf.gaussian_nucleation.compact_sphere.stencil import build_compact_sphere_stencil


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference-config',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args()
    config=json.loads(args.reference_config.read_text())
    fixed,old=case.load_frozen(config['fixed_inputs'])
    # The retained 156-site bank was generated at r=8/w=4, before insertion r=4.
    generation_sphere=case.SPHERE._replace(radius_um=8.,interface_width_um=4.,insertion_alpha=1.)
    kwargs=dict(model_config=case.model_config(),sphere_config=generation_sphere,
        initial_orientation_indices=fixed['initial_orientation_indices'],seed=config['nucleation']['bank_seed'])
    reproduced=build_compact_sphere_bank(**kwargs,proposal_density_m3=old.proposal_density_m3,
        reference_proposal_density_m3=old.reference_proposal_density_m3)
    for field in old._fields:
        np.testing.assert_array_equal(getattr(old,field),getattr(reproduced,field))
    bank=build_compact_sphere_bank(**kwargs,proposal_density_m3=2e14,reference_proposal_density_m3=2e14)
    assert bank.minimum_center_spacing_um==old.minimum_center_spacing_um==22.
    sphere=case.SPHERE._replace(**config['nucleation']['sphere'])._replace(insertion_alpha=1.)
    stencil=build_compact_sphere_stencil(case.model_config(),bank,sphere)
    assert stencil.num_offsets==93
    out=args.output_dir
    out.mkdir(parents=True,exist_ok=False)
    arrays={**fixed,**{'bank_'+field:np.asarray(getattr(bank,field)) for field in bank._fields}}
    np.savez_compressed(out/'fixed_inputs.npz',**arrays)
    restored,_=case.load_frozen(out/'fixed_inputs.npz')
    for key,value in arrays.items():
        np.testing.assert_array_equal(value,restored[key])
        assert value.dtype==restored[key].dtype
    config['fixed_inputs']=str((out/'fixed_inputs.npz').resolve())
    for key in ('baseline_acceptance','committed_source_revision','reference_run'):
        config.pop(key,None)
    config['source_revision']='c19acb7+higher_density'
    config['nucleation'].update(**summarize_compact_sphere_bank(bank),sphere=sphere._asdict(),
        frozen=False,bank_reused_without_resampling=False,
        bank_generation_sphere=generation_sphere._asdict(),
        assumption='single higher-density IN718 candidate; alpha restored to 1')
    config['physics']['capacity']=case.guard_capacity(fixed['centroids'],bank,9.5,2.)
    config['tests_passed']=True
    config.update(case.runtime_metadata())
    case.write_json(out/'config.json',config)
    print(json.dumps(dict(old=summarize_compact_sphere_bank(old),new=summarize_compact_sphere_bank(bank),
        old_bank_reproduction='exact',roundtrip='passed',stencil_support_cells=stencil.num_offsets,
        capacity=config['physics']['capacity'],insertion_alpha=sphere.insertion_alpha)),flush=True)


if __name__=='__main__':
    main()
