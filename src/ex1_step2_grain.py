'''
Example 1b — Phase-field parameter identification (slides 13-15), faithful reproduction of the
original example/case2/calibration.py.

Calibrate the grain-energy / gradient-energy pre-coefficient SCALES (m_g_scale, kappa_g_scale) so the
simulated melt-pool grain structure matches AM-Bench AGI. The 5-vector ode_params is
    [m_g_scale, kappa_g_scale, eff, phi1, phi2]
where (eff, phi1, phi2) = the Task-1 thermal calibration (fixed here at [0.5126, 0.2331, 0.7134]),
and the first two multiply the base m_g=2.4e-4, kappa_g=2.77e-9.

Allen-Cahn (slide 13): f_grain = m_g(Σ(η⁴/4-η²/2) + γΣ_{i≠j}η_i²η_j² + 1/4 + (1-ζ)²Ση²),
f_grad = Σ κ_g/2 (∇η)². AGI = (melt-pool line length)/(#grain-boundary intercepts), along y (b) and
z (a), within the melt pool; loss = (AGI_y - 8.94)² + (AGI_z - 9.17)²  (AM-Bench targets, slide 14).
Adam lr 2e-2, gradients via the checkpoint adjoint. Full scale: 100³, 30 η, 64000 grains, 1.5 ms.
'''
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import time
import numpy as onp
import jax, jax.numpy as np
import optax

from src.arguments import args
from src.neper_mesh import neper_domain
from src.allen_cahn import initialization
from src.checkpoint import remat_scan
from src.utils import write_vtk
from src.allen_cahn import make_rhs as ac_make_rhs, make_get_T as ac_make_get_T

# ---- IN718 / domain / fixed constants ----
L = 0.2
Nx = Ny = Nz = 100
N_GRAINS = 64000
NUM_ORIS = 30
DT = 2e-7
TOTAL_TIME = 1.5e-3
T_OFF = 1.5e-3
T_MELT = 1533.
RHO, CP, ALPHA = 8.19e-6, 435., 3.2
QG, L0, GAS = 1.4e5, 3.5e12, 8.314
M_G_BASE, KAPPA_G_BASE = 2.4e-4, 2.77e-9
POWER0, VEL0 = 285., 960.
INTEGRAL_STEPS = 50
THERMAL = (0.5125790, 0.2331401, 0.7133917)        # (eff, phi1, phi2) — Task-1 thermal calibration
CASE = 'full1'                                       # cached 100^3 / 64000-grain mesh
DATA = 'data/ambench/melt_pool'
CASES = {0: (285., 960.), 1: (285., 1200.), 2: (285., 800.), 3: (325., 960.), 4: (245., 960.)}


def set_params():
    args.case = CASE
    args.num_grains = N_GRAINS
    args.num_oris = NUM_ORIS
    args.domain_length = args.domain_width = args.domain_height = L
    args.dt = DT
    args.T_melt = T_MELT
    args.T_ambient = 300.
    args.dim = 3


def make_get_T(centroids, P, V):
    '''Transient Goldak T via allen_cahn.make_get_T; uses ode_params[2:5]=(eff,phi1,phi2).'''
    gt = ac_make_get_T(centroids, P, V, alpha=ALPHA, rho=RHO, cp=CP, total_time=TOTAL_TIME,
                       t_off=T_OFF, dt=DT, integral_steps=INTEGRAL_STEPS, z_surface=L, T0=300.)
    return lambda t, ode_params: gt(t, ode_params[2], ode_params[3], ode_params[4])


def make_rhs(get_T):
    '''case2 phase-field RHS via allen_cahn.make_rhs (optimized identity energy);
    ode_params[0]=m_g scale, [1]=kappa_g scale multiply the base m_g/kappa_g.'''
    ac_rhs = ac_make_rhs((Nz, Ny, Nx, NUM_ORIS), (L / Nx, L / Ny, L / Nz),
                         L0=L0, Qg=QG, gas_const=GAS, T_melt=T_MELT)

    def state_rhs(eta, t, ode_params):
        T = get_T(t, ode_params)
        return ac_rhs(eta, T, M_G_BASE * ode_params[0], KAPPA_G_BASE * ode_params[1])
    return state_rhs


def make_agi_loss(mask):
    '''AGI loss (= calibration.py get_loss_fn). size1=8.94 (AGI-b/y), size2=9.17 (AGI-a/z).'''
    size1, size2 = 8.94, 9.17

    def loss_fn(eta):
        eta_xyz = eta.reshape((Nz, Ny, Nx, NUM_ORIS))
        norm = np.maximum(np.linalg.norm(eta_xyz, axis=-1, keepdims=True), 1e-3)
        eta_roi = jax.nn.softmax(100 * (eta_xyz / norm)) * mask[:, :, None, None]
        gb_y = ((np.abs(eta_roi[:, 1:] - eta_roi[:, :-1]).sum(axis=-1)) / 2.).sum(axis=1)
        mp_y = mask.sum(axis=1) * 2 # mesh_size is 2um
        size1_pred = (mp_y[58:63, None] / gb_y[58:63]).mean()
        gb_z = ((np.abs(eta_roi[1:] - eta_roi[:-1]).sum(axis=-1)) / 2.).sum(axis=0)
        mp_z = mask.sum(axis=0) * 2 # mesh_size is 2um
        size2_pred = (mp_z[40:45, None] / gb_z[40:45]).mean()
        return (size1_pred - size1)**2 + (size2_pred - size2)**2, (size1_pred, size2_pred)
    return loss_fn


def agi_values(eta, mask):
    l, (s1, s2) = make_agi_loss(mask)(eta)
    return float(s2), float(s1)            # (AGI_a/z, AGI_b/y)


def build(n_steps=None):
    set_params()
    poly = neper_domain(CASE, N_GRAINS, L, L, L, Nx, Ny, Nz, regenerate=False)
    centroids = onp.array(poly.mesh.cell_centers().points)
    y0 = initialization(poly)
    mask = np.array(onp.load(f'{DATA}/exp0.npy'))
    return poly, centroids, y0, mask


def make_simulate(state_rhs, y0, n_steps, chunk):
    '''Integration via checkpoint.remat_scan (two-level sqrt-memory remat, in-GPU).'''
    def simulate(ode_params):
        return remat_scan(lambda eta, k: eta + DT * state_rhs(eta, k * DT, ode_params),
                          y0, n_steps, chunk)
    return simulate


def run(n_iters=200, n_steps=None, lr=2e-2, chunk=75):
    n_steps = n_steps if n_steps is not None else int(round(TOTAL_TIME / DT))
    poly, centroids, y0, mask = build()
    P, V = CASES[0]
    get_T = make_get_T(centroids, P, V)
    state_rhs = make_rhs(get_T)
    simulate = make_simulate(state_rhs, y0, n_steps, chunk)
    agi_loss = make_agi_loss(mask)
    print(f"cells={y0.shape[0]} oris={NUM_ORIS} steps={n_steps} chunk={chunk} grains~{N_GRAINS}")

    def full_params(p2):
        return [p2[0], p2[1], THERMAL[0], THERMAL[1], THERMAL[2]]

    def loss_scalar(p2):
        return agi_loss(simulate(full_params(p2)))[0]
    vg = jax.jit(jax.value_and_grad(loss_scalar))

    def evaluate(p2):
        eta = simulate(full_params(np.array(p2)))
        return (*agi_values(eta, mask), eta)

    p = np.array([1., 1.]); opt = optax.adam(lr); st = opt.init(p)
    a0, b0, _ = evaluate(p)
    print(f"initial [1,1]: AGI_a={a0:.2f} AGI_b={b0:.2f}  (target AM-Bench a=9.17 b=8.94)")
    Ph = onp.zeros((n_iters + 1, 2)); Lh = onp.zeros(n_iters + 1); Ph[0] = onp.array(p)
    t0 = time.time()
    for it in range(n_iters):
        l, g = vg(p)
        upd, st = opt.update(g, st); p = optax.apply_updates(p, upd)
        Ph[it + 1] = onp.array(p); Lh[it + 1] = float(l)
        if it % 10 == 0 or it == n_iters - 1:
            a, b = [float(v) for v in agi_values(simulate(full_params(p)), mask)]
            print(f"iter {it:3d} m_g={float(p[0]):.3f} kappa_g={float(p[1]):.3f} AGI_a={a:.2f} "
                  f"AGI_b={b:.2f} loss={float(l):.3f} [{time.time()-t0:.0f}s]")
            onp.save('data/numpy/grain_params.npy', Ph); onp.save('data/numpy/grain_loss.npy', Lh)
    a, b, _ = evaluate(p)
    print(f"\n==== Example 1b grain calibration (case 0) ====")
    print(f"calibrated m_g_scale={float(p[0]):.3f} kappa_g_scale={float(p[1]):.3f} ")
    print(f"AGI_a={a:.2f} (slide 10.35), AGI_b={b:.2f}; AM-Bench a=9.17 b=8.94")
    print(f"rel err: a {abs(a-9.17)/9.17*100:.1f}%, b {abs(b-8.94)/8.94*100:.1f}%")
    onp.save('data/numpy/grain_params.npy', Ph)
    return p


# ================ slide-15 figure: initial / AM-Bench / calibrated, cases 0-4 ================
EBSD = os.path.join(os.path.dirname(DATA), 'EBSD')     # data/ambench/EBSD/{0-4}.tif (IPF + GB maps)


def _ipf_key_img():
    '''Cubic IPF-z color key ([001]/[101]/[111] triangle) as an RGBA array (matches slide-15 legend).'''
    import io
    import matplotlib.pyplot as plt
    import matplotlib.image as mpimg
    from orix import plot as oplot
    from orix.quaternion import symmetry
    from orix.vector import Vector3d
    key = oplot.IPFColorKeyTSL(symmetry.Oh, Vector3d((0, 0, 1)))
    figk = key.plot(return_figure=True)
    figk.axes[0].set_title('')                         # drop the "m-3m" title (overlaps [111])
    buf = io.BytesIO(); figk.savefig(buf, format='png', dpi=120, bbox_inches='tight'); plt.close(figk)
    buf.seek(0)
    return mpimg.imread(buf)


def load_calibrated(default=(3.783, 0.238)):
    '''Calibrated (m_g_scale, kappa_g_scale) = last optimization step in grain_params.npy.'''
    pf = 'data/numpy/grain_params.npy'
    if os.path.exists(pf):
        Ph = onp.load(pf); nz = onp.where(Ph.any(axis=1))[0]
        if len(nz):
            return float(Ph[nz[-1], 0]), float(Ph[nz[-1], 1])
    print(f"{pf} not found — using calibrated (m_g,kappa_g)={default}; run ex1_step2_grain first.")
    return default


def _trim_white(img, thr=250):
    '''Crop fully-white (unindexed) border rows/cols from an EBSD IPF map, to tighten to the grains.'''
    solid = (img[..., :3] < thr).any(axis=-1)                        # True where a pixel is not white
    rows = onp.where(solid.any(axis=1))[0]; cols = onp.where(solid.any(axis=0))[0]
    return img[rows.min():rows.max() + 1, cols.min():cols.max() + 1] if rows.size and cols.size else img


def _sim_xsections(poly, centroids, y0, rgb, m_cal, k_cal, n_steps, chunk, vtk_dir='data/vtk'):
    '''Mid-track y-z grain-id cross-sections for cases 0-4: initial [1,1] and calibrated (m_g,kappa_g).
    Shared initial polycrystal (y0); case-specific thermal (P,V). Cached to slide15_ids.npz. Also writes
    the full 3D calibrated grain structure per case to vtk_dir/case{i}_calibrated.vtk (for ParaView).'''
    def xsec(eta):
        return onp.argmax(onp.array(eta).reshape(Nz, Ny, Nx, NUM_ORIS)[:, :, Nx // 2, :], axis=-1)
    init_ids, cal_ids = [], []
    for i in range(5):
        P, V = CASES[i]
        simulate = jax.jit(make_simulate(make_rhs(make_get_T(centroids, P, V)), y0, n_steps, chunk))
        eta_c = simulate(np.array([m_cal, k_cal, *THERMAL]))
        init_ids.append(xsec(simulate(np.array([1., 1., *THERMAL]))))
        cal_ids.append(xsec(eta_c))
        if vtk_dir:
            write_vtk(poly, eta_c, f'{vtk_dir}/case{i}_calibrated.vtk', rgb=rgb)
        print(f"case {i}: P={P:.0f} V={V:.0f} simulated"
              f"{f' -> {vtk_dir}/case{i}_calibrated.vtk' if vtk_dir else ''}")
    return onp.stack(init_ids), onp.stack(cal_ids)


def run_figure(out='data/figures/ex1_slide15.png', n_steps=None, chunk=75, reuse=False):
    '''Reproduce slide 15: 3 rows (initial guess / AM-Bench EBSD / calibrated prediction) x cases 0-4,
    each a mid-track y-z cross-section, IPF-z colored. Uses the saved calibrated (m_g,kappa_g); does NOT
    re-run the optimization. The AM-Bench row is the experimental EBSD IPF+GB map data/ambench/EBSD/{i}.tif.
    reuse=True re-plots from the cached cross-sections (slide15_ids.npz) without re-simulating.'''
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    n_steps = n_steps if n_steps is not None else int(round(TOTAL_TIME / DT))
    poly, centroids, y0, _ = build()
    rgb_z = onp.array(poly.unique_oris_rgb[2])                       # (num_oris,3) IPF-z colors
    m_cal, k_cal = load_calibrated()
    print(f"cells={y0.shape[0]} steps={n_steps} chunk={chunk}; calibrated m_g={m_cal:.3f} kappa_g={k_cal:.3f}")

    cache = 'data/numpy/slide15_ids.npz'
    if reuse and os.path.exists(cache):
        z = onp.load(cache); init_ids, cal_ids = z['init'], z['cal']
        print(f"reusing cached cross-sections from {cache}")
    else:
        init_ids, cal_ids = _sim_xsections(poly, centroids, y0, rgb_z, m_cal, k_cal, n_steps, chunk)
        onp.savez(cache, init=init_ids, cal=cal_ids)
    init_imgs = [rgb_z[ids] for ids in init_ids]; cal_imgs = [rgb_z[ids] for ids in cal_ids]

    # AM-Bench EBSD IPF+GB maps (all surface-up: cases 1-4 were flipped to match case 0 on disk)
    ebsd = [_trim_white(onp.array(Image.open(f'{EBSD}/{i}.tif').convert('RGB'))) for i in range(5)]

    # ---- assemble the 3x5 grid ----
    os.makedirs('data/figures', exist_ok=True)
    fig, axes = plt.subplots(3, 5, figsize=(17, 9))
    fig.subplots_adjust(left=0.08, right=0.86, top=0.93, bottom=0.04, wspace=0.05, hspace=0.08)
    col_titles = ['#0 (calibration)', '#1', '#2', '#3', '#4']
    row_labels = ['Initial\nguess', 'AM-BENCH\ndata', 'Calibrated\nprediction']
    rows_img = [init_imgs, ebsd, cal_imgs]
    origins = ['lower', 'upper', 'lower']                           # tif surface is at top (upper); sim z up
    for r in range(3):
        for j in range(5):
            ax = axes[r, j]
            ax.imshow(rows_img[r][j], origin=origins[r], aspect='auto')
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(col_titles[j], fontsize=14)
        axes[r, 0].set_ylabel(row_labels[r], fontsize=14, rotation=0, ha='right', va='center', labelpad=8)

    # IPF-z color key on the right margin
    kimg = _ipf_key_img()
    axk = fig.add_axes([0.87, 0.40, 0.12, 0.22]); axk.imshow(kimg); axk.axis('off')

    # 100 um scale bar on the bottom-right sim panel (sim grid = 2 um/px -> 100 um = 50 px)
    axsb = axes[2, 4]; y0b = Ny * 0.06
    axsb.plot([Nx - 5 - 50, Nx - 5], [y0b, y0b], 'k-', lw=3)
    axsb.text(Nx - 5 - 25, y0b + Ny * 0.02, '100 um', ha='center', va='bottom', fontsize=11)

    fig.suptitle('Example 1: Phase-field parameter identification (mid-track cross-section, IPF-z)', fontsize=16)
    fig.savefig(out, dpi=120, bbox_inches='tight')
    print(f'saved {out}')


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'figure':
        run_figure()
    else:
        run()
