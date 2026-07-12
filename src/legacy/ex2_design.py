'''
Example 2 -- High-dimensional laser-power DESIGN for a target microstructure (slides 16-20).

A neural network maps time -> laser power P(t)=NN(t;w). The transient Goldak temperature
(allen_cahn.make_get_T with FIXED semi-axes + a per-step power schedule, O(Ncells) memory per step so it
reaches the full 0.7 ms horizon) drives the Allen-Cahn grain evolution (allen_cahn.make_rhs). The final
grain structure is matched to a target grown from a known ground-truth schedule P_gt by an L2-on-softmax
loss (LOSS='l2', default) or a softmax cross-entropy (LOSS='softmax_cross_entropy'), vs the one-hot
target orientation; Adam optimizes w, gradients flowing through the phase field and the transient thermal
via the sqrt-memory checkpoint (checkpoint.remat_scan).

Fixed pool shape (AXES) + heat Q=POWER_FRACTION*P(t) keeps the power->microstructure map well-posed
(power-dependent axes let the optimizer trivially saturate the power). Ground-truth schedule:
P_gt(t) = P_MIN + (P_MAX-P_MIN)*y(t/t_off),  y = 0.25*sin(10 x + 1) + 0.2*sin(18 x + 5) + 0.5.

Usage: python -m src.ex2_design [design|forward] [scale]   (scales: design | full | reduced)
'''
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import sys
import time
import numpy as onp
import jax
import jax.numpy as np
import optax

from src.arguments import args
from src.neper_mesh import neper_domain
from src.allen_cahn import initialization, make_rhs as ac_make_rhs, make_get_T as ac_make_get_T
from src.checkpoint import remat_scan

# ---- domain / process settings (the requested configuration) ----
L, W, H = 0.6, 0.2, 0.1
Nx, Ny, Nz = 300, 100, 50              # 2 um cells over 0.6x0.2x0.1 mm -> 1,500,000 cells (full run)
N_GRAINS = 12000
NUM_ORIS = 20
DT = 2e-7
TOTAL_TIME = 7e-4
T_OFF = 5e-4
N_STEPS = int(round(TOTAL_TIME / DT))  # 3500
# toolpath: single track along +x at VEL, starting at X_START, at (y_track, z_surface)=(W/2, H);
# laser on for t in (0, T_OFF], then cools to TOTAL_TIME.
VEL = 1000.
X_START = 0.05
AXES = (0.05, 0.05, 0.07)               # FIXED Goldak semi-axes (a=b=beam radius, c=depth): pool shape
POWER_FRACTION = 0.4                     # absorbed fraction: heat input Q = POWER_FRACTION * P(t)
# thermal (moving Goldak source) + phase-field material model
ALPHA, RHO, CP = 5.2, 8.08e-6, 770.
T_MELT, L0, QG, GAS = 1723., 3.5e12, 1.4e5, 8.3
M_G, KAPPA_G = 2.4e-4, 2.77e-9
INTEGRAL_STEPS = 50
P_MIN, P_MAX = 100., 300.               # P(t) = 200*y + 100 W (schedule range)
T0 = 300.
YA1, YB1, YA2, YB2 = 10., 1., 18., 5.           # ground-truth power-schedule shape y(x)
LOSS = 'softmax_cross_entropy'                             # design loss: 'l2' (L2 on softmax) or 'softmax_cross_entropy'

SCALES = {                              # (Nx, Ny, Nz, N_GRAINS)
    'full':    (300, 100, 50, 12000),   # requested full resolution: 2 um cells, 1.5M cells
    'design':  (300, 100, 50, 12000),   # same resolution; design optimizes P(t) on it
    'reduced': (100, 34, 16, 4000),     # coarse mesh for quick tests / iteration
}


def set_params():
    args.case = 'ex2'
    args.num_oris = NUM_ORIS
    args.num_grains = N_GRAINS
    args.domain_length, args.domain_width, args.domain_height = L, W, H
    args.dt = DT
    args.T_melt = T_MELT
    args.T_ambient = T0
    args.dim = 3


def _chunk(ns):
    return next((c for c in range(int(ns**0.5), 0, -1) if ns % c == 0), 1)


# ---- ground-truth power schedule ----
def y_shape(x):
    '''Target power-schedule shape y(x) in ~[0.05, 0.95].'''
    return 0.25 * np.sin(YA1 * x + YB1) + 0.2 * np.sin(YA2 * x + YB2) + 0.5


def P_ground_truth(t_grid):
    '''Per-step ground-truth power schedule from y(t/t_off), scaled to [P_MIN, P_MAX].'''
    return P_MIN + (P_MAX - P_MIN) * y_shape(t_grid / T_OFF)


# ---- tiny MLP: t -> power ----
def init_mlp(key, layers=(1, 50, 50, 1)):
    ks = jax.random.split(key, len(layers) - 1)
    params = []
    for i, k in enumerate(ks):
        din, dout = layers[i], layers[i + 1]
        params.append((jax.random.normal(k, (din, dout)) * np.sqrt(2.0 / din), np.zeros(dout)))
    return params


def mlp_power(params, t_grid):
    '''Power schedule P over t_grid, mapped into [P_MIN, P_MAX] (t normalized by t_off, like the target).'''
    x = t_grid[:, None] / T_OFF
    for w, b in params[:-1]:
        x = np.tanh(x @ w + b)
    w, b = params[-1]
    return P_MIN + (P_MAX - P_MIN) * jax.nn.sigmoid((x @ w + b)[:, 0])


# ================ Goldak on-the-fly backend (allen_cahn.make_get_T) ================
def make_thermal(centroids):
    '''Time-varying-power transient Goldak T via allen_cahn.make_get_T with FIXED semi-axes AXES and
    absorbed heat Q = POWER_FRACTION * P(t). Returns get_T_p(n, P_sched) -> T (Ncells,1) at step n.'''
    gt = ac_make_get_T(centroids, P_MAX, VEL, alpha=ALPHA, rho=RHO, cp=CP, total_time=TOTAL_TIME,
                       t_off=T_OFF, dt=DT, integral_steps=INTEGRAL_STEPS, z_surface=H,
                       y_track=0.5 * W, x_start=X_START, T0=T0, axes=AXES)
    return lambda n, P_sched: gt(n * DT, POWER_FRACTION, 0., 0., P_sched)   # eff=POWER_FRACTION; phi1/phi2 unused


def make_rhs():
    '''Allen-Cahn phase-field RHS via allen_cahn.make_rhs (fixed calibrated m_g/kappa_g).'''
    ac_rhs = ac_make_rhs((Nz, Ny, Nx, NUM_ORIS), (L / Nx, W / Ny, H / Nz),
                         L0=L0, Qg=QG, gas_const=GAS, T_melt=T_MELT)
    return lambda eta, T: ac_rhs(eta, T, M_G, KAPPA_G)


def make_simulate(get_T_p, rhs, y0, chunk=None):
    '''Integration via checkpoint.remat_scan. simulate(P_sched) -> eta_final, differentiable in P_sched.'''
    cs = chunk or _chunk(N_STEPS)
    def simulate(P_sched):
        step = lambda eta, k: eta + DT * rhs(eta, get_T_p(k, P_sched))
        return remat_scan(step, y0, N_STEPS, cs)
    return simulate


def melt_region(get_T_p, P_sched, n_cells, stride=20):
    '''Max-over-time melt indicator (no grad), sampled every `stride` steps.'''
    melt = onp.zeros(n_cells, onp.float32)
    gT = jax.jit(lambda n: get_T_p(n, P_sched)[:, 0])
    for n in range(0, N_STEPS + 1, stride):
        melt = onp.maximum(melt, onp.array(gT(n) >= T_MELT, onp.float32))
    return np.array(melt)


def build(scale='design', regenerate=True):
    '''Set the scale, build the Neper mesh + Goldak simulate. Returns (poly, centroids, y0, get_T_p, simulate).'''
    global Nx, Ny, Nz, N_GRAINS
    if scale in SCALES:
        Nx, Ny, Nz, N_GRAINS = SCALES[scale]
    set_params()
    poly = neper_domain(f'ex2_{scale}', N_GRAINS, L, W, H, Nx, Ny, Nz, seed=1, regenerate=regenerate)
    centroids = onp.array(poly.mesh.cell_centers().points)
    y0 = initialization(poly)
    get_T_p = make_thermal(centroids)
    simulate = make_simulate(get_T_p, make_rhs(), y0)
    return poly, centroids, y0, get_T_p, simulate


# ================ design run + rendering ================
def run(n_iters=300, scale='design', regenerate=True, loss=None):
    loss = loss or LOSS
    assert loss in ('l2', 'softmax_cross_entropy'), f"loss must be 'l2' or 'softmax_cross_entropy', got {loss!r}"
    poly, centroids, y0, get_T_p, simulate = build(scale, regenerate)
    t_grid = np.arange(N_STEPS + 1) * DT
    print(f"cells={y0.shape[0]} ({Nx}x{Ny}x{Nz}), oris={NUM_ORIS}, steps={N_STEPS} "
          f"({TOTAL_TIME*1e3:.2f} ms), V={VEL:.0f} mm/s, loss={loss}")

    P_gt = P_ground_truth(t_grid)
    t0 = time.time(); eta_tgt = simulate(P_gt); eta_tgt.block_until_ready()
    print(f"target forward ({N_STEPS} steps): {time.time()-t0:.1f}s")
    target_ids = np.argmax(eta_tgt, axis=1)
    target_yf = jax.nn.one_hot(target_ids, NUM_ORIS)                    # one-hot target (like ori2eta)
    melted = melt_region(get_T_p, P_gt, y0.shape[0])
    print(f"melt-region cells = {int(melted.sum())} ({float(melted.mean())*100:.2f}%)")

    def loss_fn(w):
        eta_f = simulate(mlp_power(w, t_grid))                          # (Ncells, oris) as logits
        if loss == 'l2':
            return optax.l2_loss(jax.nn.softmax(eta_f * 1e5), target_yf).sum() / eta_f.shape[0]
        return optax.softmax_cross_entropy(eta_f * 1e5, target_yf).mean()

    def mismatch(w):
        eta_f = simulate(mlp_power(w, t_grid))
        dis = (np.argmax(eta_f, axis=1) != target_ids).astype(np.float32)
        return (float(np.sum(dis * melted) / (np.sum(melted) + 1e-8) * 100.),
                float(np.mean(dis) * 100.), eta_f)

    w = init_mlp(jax.random.PRNGKey(0))
    vg = jax.jit(jax.value_and_grad(loss_fn))
    warm = max(1, min(50, n_iters // 4))
    sched = optax.warmup_cosine_decay_schedule(3e-3, 1e-2, warm, n_iters, 5e-4)
    opt = optax.adam(sched); st = opt.init(w)
    hist = []; t0 = time.time()
    for it in range(n_iters):
        loss, g = vg(w); upd, st = opt.update(g, st); w = optax.apply_updates(w, upd)
        if it % 20 == 0 or it == n_iters - 1:
            mm, fm, _ = mismatch(w); hist.append((it, mm, fm))
            print(f"iter {it:4d} loss={float(loss):.3e} melt-mismatch={mm:.2f}% whole={fm:.3f}% "
                  f"[{time.time()-t0:.0f}s]", flush=True)
            os.makedirs('data/numpy', exist_ok=True)                 # checkpoint P(t) so we can stop/render anytime
            onp.save('data/numpy/ex2_P.npy', onp.array(mlp_power(w, t_grid)))
            onp.save('data/numpy/ex2_P_gt.npy', onp.array(P_gt))
    mm, fm, eta_des = mismatch(w)
    P_des = onp.array(mlp_power(w, t_grid))
    print(f"\nFINAL: melt-region mismatch={mm:.2f}%  whole-domain={fm:.3f}%  "
          f"({time.time()-t0:.0f}s, {n_iters} iters)")
    os.makedirs('data/numpy', exist_ok=True)
    onp.save('data/numpy/ex2_P.npy', P_des); onp.save('data/numpy/ex2_P_gt.npy', onp.array(P_gt))
    return poly, y0, eta_tgt, eta_des, melted, P_des, onp.array(P_gt), t_grid, hist, mm


def render(poly, y0, eta_tgt, eta_des, melted, P_des, P_gt, t_grid, hist, mm, tag='ex2'):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    os.makedirs('data/figures', exist_ok=True)
    rgb_z = onp.array(poly.unique_oris_rgb[2])

    def top(eta):
        return rgb_z[onp.argmax(onp.array(eta), 1).reshape(Nz, Ny, Nx)[Nz - 1]]

    def yz(eta, ix):
        return rgb_z[onp.argmax(onp.array(eta), 1).reshape(Nz, Ny, Nx)[:, :, ix]]

    fig, ax = plt.subplots(4, 1, figsize=(11, 8))
    for a, img, ttl in zip(ax[:3], [top(y0), top(eta_tgt), top(eta_des)],
                           ['initial grains', 'target (P_gt)', 'designed (NN P(t))']):
        a.imshow(img, origin='lower', aspect='auto'); a.set_title(ttl); a.set_ylabel('y')
    dis = (onp.argmax(onp.array(eta_des), 1).reshape(Nz, Ny, Nx)[Nz - 1] !=
           onp.argmax(onp.array(eta_tgt), 1).reshape(Nz, Ny, Nx)[Nz - 1]).astype(float)
    ax[3].imshow(dis, origin='lower', aspect='auto', cmap='Reds'); ax[3].set_title('mismatch (designed≠target)')
    ax[3].set_xlabel(f'x (scan direction, {L} mm)'); ax[3].set_ylabel('y')
    fig.suptitle(f'Top-surface grain orientation — {TOTAL_TIME*1e3:.2f} ms / {N_STEPS} steps — melt-region mismatch {mm:.2f}%')
    fig.tight_layout(); fig.savefig(f'data/figures/{tag}_microstructure_top.png', dpi=110, bbox_inches='tight')

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.2)); ixm = Nx // 2
    for a, img, ttl in zip(ax, [yz(y0, ixm), yz(eta_tgt, ixm), yz(eta_des, ixm)], ['initial', 'target', 'designed']):
        a.imshow(img, origin='lower', aspect='auto'); a.set_title(ttl); a.set_xlabel('y'); a.set_ylabel('z')
    fig.suptitle(f'Transverse y–z section at mid-track (x={ixm})'); fig.tight_layout()
    fig.savefig(f'data/figures/{tag}_microstructure_yz.png', dpi=110, bbox_inches='tight')

    fig, a = plt.subplots(figsize=(6.5, 4))
    a.plot(onp.array(t_grid) * 1e3, onp.array(P_gt), 'k--', lw=2, label='ground-truth P_gt(t)')
    a.plot(onp.array(t_grid) * 1e3, P_des, 'C1-', lw=2, label='NN-designed P(t)')
    a.set_xlabel('time (ms)'); a.set_ylabel('laser power (W)'); a.legend(); a.grid(alpha=0.3)
    a.set_title('Designed time-varying laser power'); fig.tight_layout()
    fig.savefig(f'data/figures/{tag}_power.png', dpi=110, bbox_inches='tight')

    if hist:
        fig, a = plt.subplots(figsize=(6.5, 4)); it_, mm_, fm_ = zip(*hist)
        a.plot(it_, mm_, 'C0-o', ms=3, label='melt-region'); a.plot(it_, fm_, 'C2-s', ms=3, label='whole-domain')
        a.set_xlabel('Adam iteration'); a.set_ylabel('mismatch (%)'); a.set_yscale('log'); a.legend(); a.grid(alpha=0.3)
        a.set_title('Design convergence'); fig.tight_layout()
        fig.savefig(f'data/figures/{tag}_convergence.png', dpi=110, bbox_inches='tight')
    print(f"saved data/figures/{tag}_" + "{microstructure_top,microstructure_yz,power,convergence}.png")


def forward_render(scale='full', regenerate=True):
    '''Full-resolution FORWARD under P_gt (no design) + render initial vs final (subsumes fullmesh).'''
    poly, centroids, y0, get_T_p, simulate = build(scale, regenerate)
    t_grid = np.arange(N_STEPS + 1) * DT
    print(f"cells={y0.shape[0]} ({Nx}x{Ny}x{Nz}), cell~{L/Nx*1e3:.2f}um, steps={N_STEPS} ({TOTAL_TIME*1e3:.2f} ms)")
    P_gt = P_ground_truth(t_grid)
    t0 = time.time(); eta_f = simulate(P_gt); eta_f.block_until_ready()
    print(f"forward {N_STEPS} steps at {y0.shape[0]} cells: {time.time()-t0:.1f}s")
    ch = float(onp.mean(onp.argmax(onp.array(y0), 1) != onp.argmax(onp.array(eta_f), 1)) * 100)
    print(f"orientation change = {ch:.2f}%")

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    os.makedirs('data/figures', exist_ok=True)
    rgb_z = onp.array(poly.unique_oris_rgb[2])
    def top(eta): return rgb_z[onp.argmax(onp.array(eta), 1).reshape(Nz, Ny, Nx)[Nz - 1]]
    def yz(eta, ix): return rgb_z[onp.argmax(onp.array(eta), 1).reshape(Nz, Ny, Nx)[:, :, ix]]

    fig, ax = plt.subplots(2, 1, figsize=(12, 4.2))
    for a, img, ttl in zip(ax, [top(y0), top(eta_f)], ['initial grains (top surface)', 'final after P_gt(t)']):
        a.imshow(img, origin='lower', aspect='auto'); a.set_title(ttl); a.set_ylabel('y')
    ax[1].set_xlabel(f'x (scan direction, {L} mm)')
    fig.suptitle(f'{scale} microstructure: {Nx}x{Ny}x{Nz} = {y0.shape[0]} cells (~{L/Nx*1e3:.2f} um)')
    fig.tight_layout(); fig.savefig('data/figures/ex2_fullmesh_top.png', dpi=120, bbox_inches='tight')

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2)); ixm = Nx // 2
    for a, img, ttl in zip(ax, [yz(y0, ixm), yz(eta_f, ixm)], ['initial', 'final (P_gt)']):
        a.imshow(img, origin='lower', aspect='auto'); a.set_title(ttl); a.set_xlabel('y'); a.set_ylabel('z')
    fig.suptitle(f'Transverse y–z section at mid-track (x={ixm})'); fig.tight_layout()
    fig.savefig('data/figures/ex2_fullmesh_yz.png', dpi=120, bbox_inches='tight')
    print("saved data/figures/ex2_fullmesh_{top,yz}.png")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else 'design'
    scale = sys.argv[2] if len(sys.argv) > 2 else ('full' if mode == 'forward' else 'design')
    if mode == 'forward':
        forward_render(scale)
    else:
        out = run(n_iters=int(os.environ.get('EX2_ITERS', 300)), scale=scale,
                  loss=os.environ.get('EX2_LOSS'))     # EX2_LOSS=l2|softmax_cross_entropy (default l2)
        render(*out)
