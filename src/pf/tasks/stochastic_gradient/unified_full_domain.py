"""Simulation-full-domain observation for this Recover/Mirror experiment only."""
from __future__ import annotations

import json
import numpy as np

BOUNDARY_SHAPE = (101, 521)
EXTENT = (0., 520., 0., 100.)
DOMAIN_STATEMENT = ('This Recover/Mirror optimization uses no ROI or spatial mask. '
                    'The WD objective is evaluated over the complete '
                    'x=0–520 µm simulation domain.')


def validate_target(target):
    assert str(target['schema_name']) == 'simulation_full_domain_pf_target'
    assert int(target['schema_version']) == 1 and bool(target['target_locked'])
    assert str(target['task']) in ('recover', 'mirror')
    for key in ('boundary', 'hard_boundary'):
        value = target[key]
        assert value.shape == BOUNDARY_SHAPE and value.dtype == np.float32
        assert np.isfinite(value).all() and np.all((value >= 0) & (value <= 1))
    np.testing.assert_array_equal(target['boundary_extent_xz_um'], EXTENT)
    assert target['eta_xz'].shape == (50, 260, 20)
    assert target['maximum_temperature_xz'].shape == (50, 260)
    assert float(target['boundary_beta']) == 10. and bool(target['vgg_vertical_flip'])


def initial_controls(run):
    controls = run.mirror.basis_data(100)
    q = run.mirror.initial_q(100)
    np.testing.assert_array_equal(q, np.full(100, .1875, np.float32))
    assert run.mirror.POWER_SCALE_W == 800. and run.mirror.INITIAL_POWER_W == 150.
    power = np.asarray(run.mirror.power_from_q(controls['basis_matrix'], q))
    assert power.shape == (134,) and controls['basis_matrix'].shape == (134, 100)
    np.testing.assert_allclose(power, 150., rtol=0, atol=1e-4)
    return controls, q, power


def full_boundary(eta_xz):
    """All native center-XZ cells, with no spatial selection or weighting."""
    from src.pf.calibration.boundary import soft_boundary_from_eta, EDGE_CENTERED_RENDERER

    assert eta_xz.shape == (50, 260, 20)
    result = soft_boundary_from_eta(eta_xz, beta=10., eps=1e-3,
                                    boundary_renderer=EDGE_CENTERED_RENDERER)
    assert result.shape == BOUNDARY_SHAPE
    return result


def make_visual(run, target, normalization_path):
    """Keep the frozen WD arithmetic and VJP; initialize its full-size caches."""
    class FullDomainWD(run.wd.LocalWassersteinDensity):
        def __init__(self):
            import torch
            from src.pf.vgg_design._wasserstein_distortion_official import (
                MultiscaleTruncatedVGG16, WassersteinDistortionFeature)

            self.torch = torch
            torch.set_num_threads(4)
            self.kind = 'unified_simulation_full_domain_wd_only'
            self.target_boundary = np.asarray(target['boundary'][None], np.float32)
            assert self.target_boundary.shape == (1, *BOUNDARY_SHAPE)
            self.model = MultiscaleTruncatedVGG16().eval().requires_grad_(False)
            self.feature_wd = WassersteinDistortionFeature(num_levels=5).eval()
            self.names = ('wd_raw', 'wd_normalized', 'density_raw', 'density_normalized',
                          'density_5px', 'density_15px', 'density_31px')
            self.scales = None
            self.freeze_count = 0
            self.density_enabled = True  # measured, never added to the objective
            self.metadata = dict(target_representation='simulation_soft_beta10_float32', candidate_representation='soft_beta10', kind=self.kind, device='cpu', threads=4,
                official_commit='32e3da1b22b2a42c3f8a1cd6d1909732b47b284f',
                log2_sigma=4, num_scales=3, num_levels=5, pooling='average',
                input_shape=list(BOUNDARY_SHAPE), vertical_flip=True,
                preprocessing='official ImageNet mean/std; grayscale expansion',
                density_role='diagnostic_only', density_sizes_px=[5,15,31],
                target_statistics_cached=True, loss_domain='simulation_full_domain',
                physical_extent_xz_um=list(EXTENT))
            with torch.no_grad():
                tensor = torch.tensor(self.target_boundary)
                self.target_features = self.model(self.prepare(tensor), num_scales=3)
                self.target_stats = [self.feature_wd.multi_level_stats(f) for f in self.target_features]
                self.target_density = self.density_maps(tensor)
                height, width = BOUNDARY_SHAPE
                sigma = torch.full((1, 1, height, width), 4.)
                self.weights = []
                for feature in self.target_features:
                    # Original WD scale interpolation, not a spatial selection mask.
                    ls = torch.nn.functional.interpolate(sigma, size=feature.shape[-2:],
                                                         mode='bilinear', antialias=True)
                    ratio = (np.log2(height/feature.shape[-2]) + np.log2(width/feature.shape[-1]))/2
                    ls = torch.relu(ls-ratio)
                    weights = []
                    for level in range(6):
                        weights.append(torch.relu(1-torch.abs(ls-level)))
                        if level > 0:
                            ls = self.feature_wd.lowpass(ls, stride=2)
                    self.weights.append(weights)
            self.loss = self.make_jax_loss()

        def evaluate_torch(self, boundary):
            assert tuple(boundary.shape) == self.target_boundary.shape == (1, *BOUNDARY_SHAPE)
            wd, density, components = self.raw_terms(boundary)
            if self.scales is None:
                wd0 = float(wd.detach())
                if not np.isfinite(wd0) or wd0 <= 0:
                    raise RuntimeError('STOP: WD0_full must be positive and finite')
                self.freeze_scales(dict(wd0=wd0, density0=1.))
                self.freeze_count += 1
                check = dict(WD0_full=wd0, candidate_shape=list(boundary.shape[1:]),
                    target_shape=list(self.target_boundary.shape[1:]),
                    physical_extent_xz_um=list(EXTENT), normalized_w0_loss=1.,
                    normalization_freeze_count=self.freeze_count,
                    source='original u0 initialization callback; detached before backward',
                    extra_pf_calls=0, domain_statement=DOMAIN_STATEMENT)
                run.base._atomic_json(normalization_path, check)
                print(json.dumps(dict(stage='normalization_frozen', **check)), flush=True)
            wn = wd/self.scales['wd0']
            density = density.detach()
            return wn, dict(zip(self.names, (wd.detach(), wn.detach(), density, density,
                                             *components.detach()), strict=True))

    return FullDomainWD()


def build_experiment(run, args, target, visual, *, compile_gradient=True):
    import jax
    import jax.numpy as jnp
    from src.pf.orientations import build_orientation_bank
    from src.pf.tasks.stochastic_gradient.run_hard_v2_fixed_bbox_different_init_50step_2um import build_different_init_problems

    frozen = json.loads((args.input_dir/'forward/reports/run_config.json').read_text())
    assert frozen['physics'] == run.reference.PHYSICS
    controls, q0, initial_power = initial_controls(run)
    candidate, _, provenance = build_different_init_problems(args.input_dir/'seed2_raster.tesr')
    for name in ('crn', 'initial', 'target'):
        actual = run.base._jsonable({k:v for k,v in provenance[name].items() if k != 'path'})
        expected = {k:v for k,v in frozen['source_metadata'][name].items() if k != 'path'}
        assert actual == expected, f'Frozen physical input changed: {name}'
    problem, primal, maximum = run.reference.build_forward(candidate)
    basis = jnp.asarray(controls['basis_matrix'])
    target_boundary = jnp.asarray(target['boundary'])

    def objective(q):
        power = run.mirror.power_from_q(basis, q)
        result = primal(power)
        eta_xz = result['eta'].reshape((50,100,260,20))[:,50]
        boundary = full_boundary(eta_xz)
        value, terms = visual.loss(boundary[None])
        return value, dict(**terms, eta=result['eta'], power_W=power, boundary_full=boundary,
            objective_boundary_mse=jnp.mean((boundary-target_boundary)**2),
            fired=result['state'].fired, blocked=result['blocked'],
            maximum_opportunities=result['maximum_opportunities'],
            **{k:result[k] for k in run.reference.HEALTH})

    q0 = jnp.asarray(q0)
    forward = jax.jit(objective).lower(q0).compile()
    gradient = (jax.jit(jax.value_and_grad(objective, has_aux=True)).lower(q0).compile()
                if compile_gradient else None)
    colors = np.asarray(build_orientation_bank(20, seed=1).ipf_z_colors)
    return dict(problem=problem, shape=(50,100,260), controls=controls,
        forward_compiled=forward, gradient_compiled=gradient, full_maximum=maximum,
        source_metadata=provenance, colors=colors,
        liquidus_temperature=problem['config'].nucleation.liquidus_temperature)


def capture_state(run, exp, visual, index, q, value, aux, seconds, gradient):
    """Archive the full observation without the old fixed-size state helper."""
    boundary = np.asarray(aux['boundary_full'])
    assert boundary.shape == BOUNDARY_SHAPE and boundary.dtype == np.float32
    q, power = np.asarray(q), np.asarray(aux['power_W'])
    state = dict(schema_version=np.asarray(1,np.int32),
        schema_name=np.asarray('unified_simulation_full_domain_state'),
        update=np.asarray(index,np.int32), q=q, power_W=power, boundary_full=boundary,
        total_loss=np.asarray(value,np.float32), gradient_q=np.asarray(gradient),
        eta_xz=np.asarray(aux['eta']).reshape((50,100,260,20))[:,50].copy(),
        shape_zyx=np.asarray(exp['shape'],np.int32), xz_index=np.asarray(50,np.int32),
        spacing_mm=np.asarray(exp['problem']['config'].spacing), colors=exp['colors'],
        physical_extent_xz_um=np.asarray(EXTENT),
        liquidus_temperature=np.asarray(exp['liquidus_temperature']),
        fired=np.asarray(aux['fired']), blocked=np.asarray(aux['blocked']),
        **{k:np.asarray(aux[k]) for k in (*visual.names,*run.reference.HEALTH)})
    row = dict(update=index, total_loss=float(value),
        **{k:float(aux[k]) for k in visual.names},
        P_min=float(power.min()), P_max=float(power.max()), P_mean=float(power.mean()),
        state_runtime_seconds=seconds, q_gradient_l2=float(np.linalg.norm(gradient)),
        P_front_mean=float(power[:67].mean()), P_back_mean=float(power[67:].mean()))
    row.update({f'q_{i:02d}':float(v) for i,v in enumerate(q,1)})
    return state, row
