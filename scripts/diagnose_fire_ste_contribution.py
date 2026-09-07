"""Frozen-state triangular_joint diagnostic; no optimizer or production edits."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from src.pf.tasks.stochastic_gradient import run_300w300w_wd_50step_2um as production

base, wd, reference = production.base, production.wd, production.reference
DELTA = .015  # Historical all-eligible triangular_joint, unit gain, no 1/delta.


class FrozenU0Cotangent(wd.LocalWassersteinDensity):
    """Reuse the source host's exact image pullback at this one frozen point."""

    def __init__(self, target, scales, state, image_gradient):
        super().__init__(target, scales=scales)
        self.frozen_state = state
        self.frozen_image_gradient = image_gradient

    def evaluate(self, boundary, need_grad=False):
        if not need_grad:
            return super().evaluate(boundary, need_grad=False)
        np.testing.assert_array_equal(boundary, self.frozen_state['boundary'][None])
        return dict(total=np.float32(self.frozen_state['total_loss']),
            **{k: np.float32(self.frozen_state[k]) for k in self.names},
            gradient=self.frozen_image_gradient)


def cosine(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denominator) if denominator else None


def decomposition(time, joint, basis, scale, q, fit=None):
    gradients = dict(time=np.asarray(time, float), joint=np.asarray(joint, float))
    gradients['fire'] = gradients['joint'] - gradients['time']
    directions = {k: -float(scale) * (np.asarray(basis, float) @ g) for k, g in gradients.items()}
    ratio = float(np.linalg.norm(gradients['fire']) / np.linalg.norm(gradients['time']))
    pairs = {f'cos_{a}_{b}': cosine(gradients[a], gradients[b])
             for a, b in (('time', 'joint'), ('time', 'fire'), ('joint', 'fire'))}
    rows = []
    for mode in ('time', 'fire', 'joint'):
        power = directions[mode]
        front, back = float(power[:len(power)//2].mean()), float(power[len(power)//2:].mean())
        rows.append(dict(mode=mode, grad_norm=float(np.linalg.norm(gradients[mode])),
            fire_time_ratio=ratio, front_dP=front, back_dP=back, front_minus_back_dP=front-back,
            fit_cosine=cosine(-gradients[mode], fit-q) if fit is not None else None,
            power_fit_cosine=cosine(power, scale * basis @ (fit-q)) if fit is not None else None))
    return gradients, directions, rows, pairs


def load_case(case):
    source = Path(case['source_output'])
    cfg = json.loads((source / 'reports/run_config.json').read_text())
    frozen, controls, _, _, _ = production.load_inputs(Path(case['input_dir']))
    # Both production objectives cast the saved fitting basis to FP32 before B@q.
    controls['basis_matrix'] = controls['basis_matrix'].astype(np.float32)
    if 'controller_archive' in case:
        actual_controls = wd.read(Path(case['controller_archive']))
        np.testing.assert_array_equal(actual_controls['basis_matrix'], controls['basis_matrix'])
    target = wd.read(Path(case.get('target_archive', cfg['target_archive'])))
    saved = wd.read(Path(case['time_archive']))
    scale = float(cfg['controller']['power_scale_W'])
    scales = cfg['loss']['normalization'] if case['kind'] == 'mirror' else cfg['normalization']
    if 'image_gradient_archive' in case:
        original_gradient = wd.read(Path(case['image_gradient_archive']))['gradient']
        visual = FrozenU0Cotangent(target['boundary'][None], scales, saved, original_gradient)
    else:
        visual = wd.LocalWassersteinDensity(target['boundary'][None], scales=scales)
    if visual.metadata != cfg['visual_loss'] or cfg['physics'] != reference.PHYSICS:
        raise RuntimeError('frozen loss or physics differs')
    np.testing.assert_allclose(saved['power_W'], scale * (controls['basis_matrix'] @ saved['q']), rtol=0, atol=1e-4)
    return cfg, frozen, controls, target, saved, visual, scale


def make_objective(case, mode, frozen, controls, target, visual, scale):
    import jax
    import jax.numpy as jnp
    from src.pf.tasks.stochastic_gradient.run_hard_v2_fixed_bbox_different_init_50step_2um import build_different_init_problems
    from src.pf.gaussian_nucleation.hard_v2.backward_solver import make_hard_v2_backward_forward
    from src.pf.ss316l_design.roi_vgg_design import roi_soft_boundary

    candidate, _, provenance = build_different_init_problems(Path(case['input_dir']) / 'seed2_raster.tesr')
    for name in ('crn', 'initial', 'target'):
        actual = base._jsonable({k: v for k, v in provenance[name].items() if k != 'path'})
        expected = {k: v for k, v in frozen['source_metadata'][name].items() if k != 'path'}
        if actual != expected:
            raise RuntimeError(f'changed frozen input {name}')
    problem, _, _ = reference.build_forward(candidate)
    parameters = problem['parameters']._replace(mean_undercooling_K=8., std_undercooling_K=4.)
    primal = make_hard_v2_backward_forward(problem, n_steps=14167, capacity=16, q_occ_max=.1,
        backward_kind='triangular_joint' if mode == 'joint' else 'time_only',
        triangular_delta=DELTA if mode == 'joint' else None,
        remat_mode='three_level', remat_chunk_steps=320, remat_inner_steps=32,
        remat_chunks_per_block=64, pf_integrator='custom_vjp', fixed_pf_parameters=parameters)
    basis = jnp.asarray(controls['basis_matrix'], jnp.float32)
    roi = np.zeros(reference.SHAPE[::2], np.float32)
    z0, z1, x0, x1 = reference.BBOX
    roi[z0:z1, x0:x1] = 1.
    roi_device, target_boundary = jnp.asarray(roi), jnp.asarray(target['boundary'])

    def objective(q):
        power = jnp.float32(scale) * (basis @ q)
        result = primal(power, parameters)
        eta_xz = result['eta'].reshape((*reference.SHAPE, -1))[:, 50]
        boundary = roi_soft_boundary(eta_xz, roi_device, reference.BBOX, beta=10.)
        total, parts = visual.loss(boundary[None])
        return total, dict(**parts, eta=result['eta'], power_W=power,
            rectangular_boundary=boundary,
            objective_boundary_mse=jnp.mean((boundary-target_boundary)**2),
            fired=result['state'].fired, blocked=result['blocked'],
            maximum_opportunities=result['maximum_opportunities'],
            **{k: result[k] for k in reference.HEALTH})
    return objective


def run(case, output, stage, epsilon):
    import jax
    import jax.numpy as jnp
    if jax.config.jax_enable_x64 or jax.devices()[0].platform != 'gpu':
        raise RuntimeError('original FP32 GPU configuration required')
    cfg, frozen, controls, target, saved, visual, scale = load_case(case)
    root = output / case['state']
    path = root / ('numpy/joint.npz' if stage == 'gradient' else f'numpy/forward_joint_{epsilon:.0e}.npz')
    if path.exists():
        raise FileExistsError(path)
    q = saved['q']
    objective = make_objective(case, 'joint' if stage == 'gradient' else 'time',
                               frozen, controls, target, visual, scale)
    if stage == 'gradient':
        wd.event('joint_gradient_started', state=case['state'], delta=DELTA)
        compiled = jax.jit(jax.value_and_grad(objective, has_aux=True)).lower(jnp.asarray(q)).compile()
        result, seconds = base._run_compiled(compiled, jnp.asarray(q))
        (loss, aux), gradient = jax.device_get(result)
        kept = {k: np.asarray(v) for k, v in aux.items() if k != 'eta'}
        base._atomic_savez(path, q=q, gradient_q=gradient, loss=np.asarray(loss), **kept)
        base._atomic_savez(root / 'numpy/joint_eta.npz', eta=np.asarray(aux['eta']), q=q,
            shape_zyx=np.asarray(reference.SHAPE, np.int32), schema_version=np.asarray(1,np.int32))
        if 'eta_identity' in case:
            identity = json.loads(Path(case['eta_identity']).read_text())
            eta = np.ascontiguousarray(aux['eta'].reshape(identity['shape']))
            eta_exact = (str(eta.dtype) == identity['dtype'] and
                         hashlib.sha256(memoryview(eta).cast('B')).hexdigest() == identity['sha256'])
            eta_error = 0. if eta_exact else None
        else:
            with np.load(case['morphology_archive'], allow_pickle=False) as archive:
                eta0 = archive['eta']
            eta_exact = bool(np.array_equal(aux['eta'].reshape(eta0.shape), eta0))
            eta_error = float(np.max(np.abs(aux['eta'].reshape(eta0.shape)-eta0)))
        boundary0 = saved['rectangular_boundary'] if 'rectangular_boundary' in saved else saved['boundary']
        loss0 = saved['loss'] if 'loss' in saved else saved['total_loss']
        parity = dict(loss_exact=bool(float(loss)==float(loss0)),
            boundary_exact=bool(np.array_equal(aux['rectangular_boundary'], boundary0)),
            boundary_max_abs_error=float(np.max(np.abs(aux['rectangular_boundary']-boundary0))),
            eta_exact=eta_exact, eta_max_abs_error=eta_error,
            health_exact=all(np.array_equal(aux[k], saved[k]) for k in reference.HEALTH),
            events_exact=all(np.array_equal(aux[k], saved[k]) for k in ('fired', 'blocked')))
        base._atomic_json(root / 'reports/parity.json', parity)
        if not all(parity[k] for k in ('loss_exact','boundary_exact','eta_exact','health_exact','events_exact')):
            raise RuntimeError(f'primal exact parity failed: {parity}; fire difference not accepted')
        if not np.isfinite(gradient).all() or not bool(aux['finite']) or any(int(aux[k]) for k in reference.HEALTH[1:]):
            raise RuntimeError('nonfinite gradient or PF health failure')
        fit = controls['q_fit'].astype(float) if case['kind'] != 'mirror' else None
        gradients, directions, rows, pairs = decomposition(saved['gradient_q'], gradient,
            controls['basis_matrix'], scale, q.astype(float), fit)
        for row in rows:
            row.update(state=case['state'], **{k: np.asarray(aux[k]).item() for k in reference.HEALTH})
        base._atomic_csv(root / 'reports/gradient_summary.csv', rows, tuple(rows[0]))
        base._atomic_json(root / 'reports/component_cosines.json', pairs)
        base._atomic_savez(root / 'numpy/decomposition.npz', q=q, basis=controls['basis_matrix'],
            scale=np.asarray(scale), **{f'g_{k}': v for k,v in gradients.items()},
            **{f'dP_{k}': v for k,v in directions.items()},
            **{f'sign_{k}': np.sign(v).astype(np.int8) for k,v in gradients.items()})
        base._atomic_json(root / 'reports/run.json', dict(case=case, source_config=cfg,
            delta=DELTA, gain=1., seconds=seconds, new_pf_backwards=1, reused_time_backwards=1,
            reused_source_image_cotangent='image_gradient_archive' in case,
            optimizer_updates=0, parity=parity, component_cosines=pairs, rows=rows))
        wd.event('joint_gradient_complete', state=case['state'], seconds=seconds, rows=rows, **pairs)
    else:
        joint = wd.read(root / 'numpy/joint.npz')['gradient_q']
        compiled = jax.jit(objective).lower(jnp.asarray(q)).compile()
        rows = []
        for mode, g in (('time', saved['gradient_q']), ('joint', joint)):
            destination = root / f'numpy/forward_{mode}_{epsilon:.0e}.npz'
            if destination.exists():
                raise FileExistsError(destination)
            d = -g.astype(float) / np.linalg.norm(g.astype(float))
            qp = (q.astype(float)+epsilon*d).astype(np.float32)
            if not np.all((qp>0)&(qp<1)):
                raise ValueError('q step reaches clip boundary')
            result, seconds = base._run_compiled(compiled, jnp.asarray(qp))
            value, aux = jax.device_get(result)
            kept = {k: np.asarray(v) for k,v in aux.items() if k != 'eta'}
            base._atomic_savez(destination, q=qp, loss=np.asarray(value), **kept)
            original_loss = float(saved['loss'] if 'loss' in saved else saved['total_loss'])
            row = dict(mode=mode, epsilon=epsilon, loss=float(value), delta_loss=float(value)-original_loss,
                fired=int(np.count_nonzero(aux['fired'])), blocked=int(np.count_nonzero(aux['blocked'])),
                resolved=int(np.count_nonzero(aux['fired']|aux['blocked'])), seconds=seconds,
                **{k: float(aux[k]) for k in visual.names},
                **{k: np.asarray(aux[k]).item() for k in reference.HEALTH})
            rows.append(row)
            base._atomic_json(root / f'reports/forward_{epsilon:.0e}.json', rows)
            wd.event('direction_forward_complete', state=case['state'], **row)
            if not bool(aux['finite']) or any(int(aux[k]) for k in reference.HEALTH[1:]):
                raise RuntimeError('PF health failure')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stage', choices=('gradient','forward'), default='gradient')
    parser.add_argument('--epsilon', type=float, default=1e-4)
    args = parser.parse_args()
    case = json.loads(args.case.read_text())
    try:
        run(case, args.output, args.stage, args.epsilon)
    except Exception as exc:
        base._atomic_json(args.output / case['state'] / 'reports/error.json', dict(error=str(exc),stage=args.stage))
        raise


if __name__ == '__main__':
    main()
