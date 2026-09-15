"""One original production forward at the literal 150 W diagnostic input."""
from pathlib import Path
import numpy as np
from fig2_collect_common import parser, load_physics, write_json
from fig2_case_inputs import N_STEPS


def main():
    args=parser(__doc__).parse_args()
    args.output_dir=args.output_dir.resolve()
    args.output_dir.mkdir(parents=True,exist_ok=False)
    problem,parameters,solver=load_physics(args)
    import jax
    import jax.numpy as jnp
    power=jnp.full(134,150.,dtype=jnp.float32)
    forward=solver.make_hard_v2_backward_forward(problem,n_steps=N_STEPS,capacity=16,
        backward_kind='time_only',q_occ_max=.1,pf_integrator='custom_vjp',fixed_pf_parameters=parameters,
        remat_mode='three_level',remat_inner_steps=32,remat_chunks_per_block=64)
    result=jax.device_get(jax.jit(lambda p:forward(p,parameters))(power))
    assert result['finite'] and all(int(result[k])==0 for k in ('overflow_count','invalid_time_count','ordering_error_count'))
    values=dict(eta=np.asarray(result['eta']),fired=np.asarray(result['state'].fired),
                blocked=np.asarray(result['blocked']),power_W=np.asarray(power),schema_version=np.asarray(1,np.int32))
    np.savez_compressed(args.output_dir/'state.npz',**values)
    with np.load(args.output_dir/'state.npz',allow_pickle=False) as archive:
        for key,value in values.items():
            assert archive[key].dtype==value.dtype and archive[key].shape==value.shape
            np.testing.assert_array_equal(archive[key],value)
    write_json(args.output_dir/'metadata.json',dict(complete=True,input='134 literal float32 150 W bins',
        production_commit='0eae814db3faeea490a4376ce3c4ad75a6bd2715',
        scheduler='unchanged production three_level 32 x 64',
        fields={k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in values.items()}))
    print('Exact-input production primal saved; one forward, no AD/FD',flush=True)


if __name__=='__main__':
    main()
