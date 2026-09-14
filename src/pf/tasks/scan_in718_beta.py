"""Offline beta scan on archived IN718 states; no PF construction or execution."""
import argparse
import json
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from src.pf.calibration import in718_wd as case
from src.pf.vgg_design.local_wd_density_loss import LocalWassersteinDensity
from src.pf.tasks.plot_in718_wd_tao import panel, style
from src.pf.tasks.diagnose_in718_gradient_layers import norms


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('best-run','final-run','output'):
        p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    config=json.loads((args.best_run/'config.json').read_text())
    fixed,_=case.load_frozen(config['frozen_config']['fixed_inputs'])
    mask,target=fixed['mask'],fixed['target_boundary']
    visual=LocalWassersteinDensity(target[None],scales=dict(wd0=1.,density0=1.),density_enabled=False,vertical_flip=False)
    args.output.mkdir(exist_ok=False)
    arrays=dict(mask=mask,target=target)
    rows=[]
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,4,figsize=(13.6,7.5),layout='constrained')
    for i,(role,root,file_role) in enumerate((('Previous Best',args.best_run,'best'),('Final',args.final_run,'final'))):
        with np.load(root/'numpy'/f'{file_role}.npz',allow_pickle=False) as z:
            eta=z['eta_yz'].copy()
        for j,beta in enumerate((5.,10.,20.,50.)):
            b,pullback=jax.vjp(lambda e:case.observation(e,mask,beta=beta),jnp.asarray(eta))
            score=visual.evaluate(np.asarray(b)[None],need_grad=True)
            gb=score['gradient'][0]
            ge=np.asarray(pullback(jnp.asarray(gb))[0])
            row=dict(role=role,beta=beta,raw_wd=float(score['wd_raw']),dWD_dBoundary=norms(gb),dWD_dEta=norms(ge))
            rows.append(row)
            arrays[f'{file_role}_beta{int(beta)}']=np.asarray(b)
            panel(axes[i,j],np.asarray(b),f'{role}, β = {int(beta)}')
            print(json.dumps(row),flush=True)
    style(axes)
    fig.savefig(args.output/'beta_comparison.png',dpi=600)
    plt.close(fig)
    np.savez_compressed(args.output/'boundaries.npz',**arrays)
    case.write_json(args.output/'scan.json',dict(completed=True,rows=rows,
        best_run=str(args.best_run),final_run=str(args.final_run),frozen_config=config['frozen_config'],full_F=0,full_G=0))


if __name__=='__main__':
    main()
