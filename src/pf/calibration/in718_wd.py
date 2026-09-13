"""Frozen IN718 inputs and observation for the shared production PF/WD path."""
import importlib
import importlib.metadata
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.allen_cahn import make_get_T
from src.pf.calibration import boundary, data_alignment
from src.pf.gaussian_nucleation.compact_sphere.bank import (
    CompactSphereBank, build_compact_sphere_bank,
)
from src.pf.gaussian_nucleation.compact_sphere.config import (
    CompactSphereConfig, CompactSphereParameters,
)
from src.pf.gaussian_nucleation.compact_sphere.threshold import truncated_gaussian_undercooling
from src.pf.gaussian_nucleation.config import (
    GaussianMaterialConfig, GaussianModelConfig, GaussianNucleationConfig,
)
from src.pf.gaussian_nucleation.hard_v2.backward_solver import make_hard_v2_backward_forward


M0 = 2.4e-4
K0 = 2.77e-9
DT = 2e-7
N_STEPS = 7500
THERMAL = (0.5125791, 0.23314066, 0.71339273)
BBOX = data_alignment.DEFAULT_BBOX
SPHERE = CompactSphereConfig(radius_um=8., interface_width_um=4., ac_substeps=4)


def model_config(shape=(100, 100, 100)):
    return GaussianModelConfig(
        grid_shape=tuple(shape), spacing=(.002, .002, .002), dt=DT,
        num_orientations=30,
        material=GaussianMaterialConfig(L0=3.5e12, Qg=1.4e5, gas_const=8.314,
                                       melting_temperature=1533.),
        nucleation=GaussianNucleationConfig(liquidus_temperature=1609.,
                                           solidus_temperature=1533.),
        anisotropy_epsilon=1.,
    )


def parameters_from_s(s):
    s = jnp.asarray(s, dtype=jnp.float32)
    return CompactSphereParameters(m_g=jnp.float32(M0) * jnp.exp(s[0]),
        kappa_g=jnp.float32(K0) * jnp.exp(s[1]), kinetic_scale=1.,
        mean_undercooling_K=12., std_undercooling_K=6., anisotropy_epsilon=None)


def parameters_from_u(u):
    return parameters_from_s(jnp.log(jnp.float32(.25)) +
                             jnp.asarray(u, jnp.float32) * jnp.log(jnp.float32(16.)))


def parameter_record(s):
    s = np.asarray(s, np.float64)
    m, k = M0 * np.exp(s[0]), K0 * np.exp(s[1])
    return dict(s=s.tolist(), u=((s - np.log(.25)) / np.log(16.)).tolist(),
                m_g=float(m), kappa_g=float(k), L0_ref=3.5e12,
                a_pf=3.5e12 * float(m), b_pf=3.5e12 * float(k),
                ell_mm=float(np.sqrt(k / m)))


def temperature_model(centroids):
    return make_get_T(centroids, 285., 960., alpha=3.2, rho=8.19e-6, cp=435.,
        total_time=1.5e-3, t_off=1.5e-3, dt=DT, integral_steps=100,
        z_surface=.2, y_track=.1, x_start=-.1, T0=300., T_cap=2000.)


def temperature_for_process(centroids):
    original = temperature_model(centroids)

    def temperature(step, process):
        return original(jnp.asarray(step, jnp.float32) * jnp.float32(DT), *process)

    return temperature


def runtime_metadata():
    modules = ['src.pf.allen_cahn', 'src.allen_cahn',
        'src.pf.gaussian_nucleation.compact_sphere.integrator',
        'src.pf.gaussian_nucleation.hard_v2.backward_solver',
        'src.pf.calibration.boundary', 'src.pf.vgg_design.local_wd_density_loss',
        'src.pf.vgg_design._wasserstein_distortion_official']
    paths = {name: str(Path(importlib.import_module(name).__file__).resolve()) for name in modules}
    code_root = Path(__file__).resolve().parents[3]
    if not all(Path(path).is_relative_to(code_root) for path in paths.values()):
        raise RuntimeError('Mixed production import roots')
    return dict(import_paths=paths, versions={name: importlib.metadata.version(name)
        for name in ('jax', 'jaxlib', 'numpy', 'torch', 'torchvision')},
        devices=[str(d) for d in jax.devices()], x64=bool(jax.config.jax_enable_x64))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def load_frozen(path):
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    if int(data['schema_version']) != 1:
        raise ValueError('Unknown frozen-input schema')
    if data['initial_orientation_indices'].shape != (1000000,):
        raise ValueError('IN718 initial shape changed')
    if data['centroids'].shape != (1000000, 3):
        raise ValueError('IN718 coordinates changed')
    bank = CompactSphereBank(**{name: jnp.asarray(data['bank_' + name])
        if name in ('site_linear_indices', 'threshold_uniform', 'orientations', 'priority')
        else data['bank_' + name].item() for name in CompactSphereBank._fields})
    if bank.threshold_uniform.dtype != jnp.float32 or bank.priority.dtype != jnp.float32:
        raise ValueError('Frozen bank dtype changed')
    return data, bank


def build_problem(path, *, sphere_config=SPHERE, mean_undercooling_K=12., std_undercooling_K=6.):
    data, bank = load_frozen(path)
    config = model_config()
    return dict(config=config, sphere_config=sphere_config, bank=bank,
        shape_zyx=config.grid_shape,
        initial_eta=jax.nn.one_hot(jnp.asarray(data['initial_orientation_indices']), 30,
                                  dtype=jnp.float32),
        temperature_for_process=temperature_for_process(data['centroids']),
        parameters=parameters_from_s(jnp.zeros(2, jnp.float32))._replace(
            mean_undercooling_K=mean_undercooling_K, std_undercooling_K=std_undercooling_K))


def build_forward(problem, capacity, n_steps=N_STEPS, integrator='custom_vjp', observe_step=None):
    return make_hard_v2_backward_forward(problem, n_steps=n_steps, capacity=capacity,
        backward_kind='time_only', q_occ_max=.1, remat_mode='three_level',
        remat_inner_steps=32, remat_chunks_per_block=64,
        pf_integrator=integrator, fixed_pf_parameters=problem['parameters'], observe_step=observe_step)


def freeze_inputs(output):
    """Create the newly authorized seed-0 bank once, never recreate on resume."""
    from src.pf.calibration.ambbench_case0 import configure_mesh_arguments
    from src.neper_mesh import neper_domain
    output = Path(output)
    path = output / 'numpy' / 'fixed_inputs.npz'
    if path.exists():
        raise FileExistsError(path)
    raster = Path('data/neper/full1/raster.tesr')
    if not raster.is_file():
        raise FileNotFoundError('Frozen full1 raster is required; regeneration is forbidden')
    configure_mesh_arguments()
    poly = neper_domain('full1', 64000, .2, .2, .2, 100, 100, 100,
                        seed=1, regenerate=False)
    ids = np.asarray(poly.mesh.cell_data['ori_inds'], np.int32)
    centers = np.asarray(poly.mesh.cell_centers().points, np.float32)
    bank = build_compact_sphere_bank(model_config(), SPHERE, ids, 7e13, 0,
                                   reference_proposal_density_m3=1e14)
    real, exp, mask, _ = data_alignment.load_real_and_mask(BBOX)
    target = data_alignment.crop(real, BBOX) * mask
    arrays = dict(schema_version=np.int32(1), initial_orientation_indices=ids,
        centroids=centers, experiment_full=real, experiment_melt=exp,
        mask=mask, target_boundary=target.astype(np.float32), bbox=np.asarray(BBOX, np.int32),
        **{'bank_' + name: np.asarray(getattr(bank, name)) for name in bank._fields})
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return path, arrays, bank


def guard_capacity(centroids, bank, mean_undercooling_K=12., std_undercooling_K=6.):
    """Count the actual hard-V2 guard opportunities on candidate sites only."""
    temp = temperature_for_process(centroids[np.asarray(bank.site_linear_indices)])
    process = jnp.asarray(THERMAL, jnp.float32)
    critical = truncated_gaussian_undercooling(bank.threshold_uniform, mean_undercooling_K, std_undercooling_K)
    initial = temp(0, process).reshape(-1)

    def step(carry, n):
        previous, peak, resolved, maximum = carry
        current = temp(n + 1, process).reshape(-1)
        peak = jnp.maximum(peak, current - 1609.)
        g0, g1 = 1533. - previous - critical, 1533. - current - critical
        near = (g0 < 1.) & (g1 >= -1.) & ((g1 - g0) > -2.)
        potential = (~resolved) & near & (peak >= -1.)
        count = jnp.sum(potential, dtype=jnp.int32)
        exact = (g0 < 0.) & (g1 >= 0.) & (g1 > g0) & (peak >= 0.)
        return (current, peak, resolved | exact, jnp.maximum(maximum, count)), None

    run = jax.jit(lambda: jax.lax.scan(step,
        (initial, initial - 1609., jnp.zeros(initial.shape, bool), jnp.int32(0)),
        jnp.arange(N_STEPS, dtype=jnp.int32))[0][-1])
    return max(1, int(run()))


def observation(eta_yz, mask, beta=50., hard=False):
    renderer = boundary.EDGE_CENTERED_RENDERER
    image = (boundary.hard_boundary_from_eta(eta_yz, boundary_renderer=renderer)
             if hard else boundary.soft_boundary_from_eta(eta_yz, beta=beta,
                    eps=1e-3, boundary_renderer=renderer))
    image = jnp.flip(image, axis=0)
    r0, r1, c0, c1 = BBOX
    return image[r0:r1, c0:c1] * jnp.asarray(mask, jnp.float32)
