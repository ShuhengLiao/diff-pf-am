'''
Reference: thermal (melt-pool) parameter identification against AM-Bench 2022 melt-pool data
(data/ambench/melt_pool/exp{0-4}.npy — experimental y-z cross-sections, 100x100, 2 um/pixel).

Transient Goldak semi-analytic temperature (Nguyen 1999); calibrate THREE parameters (η, φ1, φ2):
    a = b = (P/V)·φ1,   c = (P/V)·φ2,   Q = η·P
    T = T0 + 2/(ρ cp (π/3)^1.5) ∫ Q·exp(-3[(x-xl)²/ψx + (y-yl)²/ψy + (z-zl)²/ψz]) / √(ψxψyψz) dτ
    ψ_· = 12α(t-τ) + {a²,b²,c²}      (2/(π/3)^1.5 = 6√3/π√π)
Melt-pool cross-section: max over scan-x of the soft melt indicator → (Nz,Ny), matched to exp{k}.
Loss = Σ(M-M0)²/Σ(M0)² + 1e5·[ReLU(T_bot-T_melt)+ReLU(T_yedge-T_melt)].
Calibrate on case 0 (P=285,V=960); predict cases 1-4. IN718 properties fixed.
'''
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import time
import numpy as onp
import jax, jax.numpy as np
import optax

# ---- IN718 / domain / fixed constants ----
L = 0.2                      # cube domain (mm)
Nx = Ny = Nz = 100           # 2 um cells
ALPHA = 3.2                  # mm^2/s
RHO = 8.19e-6                # kg/mm^3
CP = 435.                    # J/(kg.K)
T_MELT = 1533.               # K
T_AMB = 300.
TOTAL_TIME = 1.5e-3          # s
T_OFF = 1.5e-3
DT = 2e-7
T_EVAL = 3e-4                # s, quasi-steady evaluation time
INTEGRAL_STEPS = 100
DATA = 'data/ambench/melt_pool'
CASES = {0: (285., 960.), 1: (285., 1200.), 2: (285., 800.), 3: (325., 960.), 4: (245., 960.)}

# Structured grid over cube(L,L,L) at Nx×Ny×Nz; centroids + cell ordering feed cal_melt's
# reshape(Nz,Ny,Nx) convention.
from src.utils import get_structure_mesh
from src.allen_cahn import make_get_T as ac_make_get_T
_centroids = onp.array(get_structure_mesh([L, L, L], [Nx, Ny, Nz]).cell_centers().points)

_GET_T = {}


def get_T(t, ode_params, P, V):
    '''Transient Goldak T over the 100^3 grid at time t (via allen_cahn.make_get_T).
    ode_params=(eff,φ1,φ2).'''
    gt = _GET_T.get((P, V))
    if gt is None:
        gt = ac_make_get_T(_centroids, P, V, alpha=ALPHA, rho=RHO, cp=CP, total_time=TOTAL_TIME,
                           t_off=T_OFF, dt=DT, integral_steps=INTEGRAL_STEPS, z_surface=L, T0=T_AMB)
        _GET_T[(P, V)] = gt
    return gt(t, ode_params[0], ode_params[1], ode_params[2])


def cal_melt(T):
    melt = 0.5 * (1 + np.tanh(1e2 * (T / T_MELT - 1)))
    return melt.reshape(Nz, Ny, Nx).max(axis=-1)          # (Nz,Ny) y-z cross-section


def predict_pool(p, P, V, tmax=1.0e-3, nt=120, *, return_field=False):
    '''Melt-pool cross-section as the MAX-OVER-TIME analytical melt as the laser crosses the domain
    (+ trailing): a uniform single track, so every x-slice is the full quasi-steady pool. Returns the
    (Nz,Ny) cross-section — wider/deeper than a single mid-pass snapshot (cal_melt); used for the bars.'''
    acc = onp.zeros(Nz * Ny * Nx, dtype=onp.float32)
    maximum_temperature = None
    for tt in onp.linspace(1e-6, tmax, nt):
        Tt = onp.array(get_T(float(tt), p, P, V))[:, 0]
        acc = onp.maximum(acc, 0.5 * (1 + onp.tanh(1e2 * (Tt / T_MELT - 1))))
        if return_field:
            section = Tt.reshape(Nz, Ny, Nx).max(axis=-1)
            maximum_temperature = (section if maximum_temperature is None
                                   else onp.maximum(maximum_temperature, section))
    prediction = acc.reshape(Nz, Ny, Nx).max(axis=-1)    # uniform track -> full pool
    if return_field:
        return prediction, maximum_temperature
    return prediction


def cal_bound_T(T):
    Txyz = T.reshape(Nz, Ny, Nx)
    return Txyz[0, Ny // 2, Nx // 2], Txyz[-1, 0, Nx // 2]   # bottom-z, y-edge


def geom_um(M):
    '''melt-pool depth, width (um) and area (um^2) from a (Nz,Ny) soft cross-section, 2 um/pixel:
    depth = max over columns of the column-sum over z; width = max over rows of the row-sum over y;
    area = total melt. Computed on the SOFT melt fraction so values are continuous (decimals).'''
    M = onp.array(M)
    px = L / Nx * 1e3                                    # um/pixel (=2)
    depth = float(M.sum(axis=0).max()) * px              # deepest column (sum over z, max over y)
    width = float(M.sum(axis=1).max()) * px              # widest row   (sum over y, max over z)
    area = float(M.sum()) * px * px                      # soft melt area
    return depth, width, area


def calibration_loss(p, target, P, V):
    '''The retained snapshot melt loss and boundary-temperature penalty.'''
    T = get_T(T_EVAL, p, P, V)
    pred = cal_melt(T)
    Tz, Ty = cal_bound_T(T)
    loss_melt = np.sum((target - pred)**2) / np.sum(target**2)
    loss_reg = 1e5 * (jax.nn.relu(Tz - T_MELT) + jax.nn.relu(Ty - T_MELT))
    return loss_melt + loss_reg


def calibrate(target, P, V, n_iter=100, *, callback=None):
    '''Return final parameters and losses aligned with states p0 through pN.

    Optional callback(step, parameters, loss, gradient) runs before each update
    and at the final state, where gradient is None. It can save progress or stop
    a run without changing the Adam state or update rule.
    '''
    def obj(p):
        return calibration_loss(p, target, P, V)
    vg = jax.jit(jax.value_and_grad(obj))
    p = np.array([0.5, 0.5, 0.5]); opt = optax.adam(5e-3); st = opt.init(p)
    hist = []
    for i in range(n_iter):
        l, g = vg(p)
        hist.append(float(l))
        if callback is not None:
            callback(i, p, l, g)
        upd, st = opt.update(g, st); p = optax.apply_updates(p, upd)
    final_loss = float(jax.jit(obj)(p))
    hist.append(final_loss)
    if callback is not None:
        callback(n_iter, p, final_loss, None)
    return p, hist


def run():
    exp = {k: np.array(onp.load(f'{DATA}/exp{k}.npy')) for k in range(5)}
    P0, V0 = CASES[0]
    t0 = time.time()
    p, hist = calibrate(exp[0], P0, V0)
    print(f"calibrated (η,φ1,φ2) = {onp.array(p)}   loss {hist[0]:.4f} -> {hist[-1]:.4f}  ({time.time()-t0:.1f}s)")

    # collect per-case predictions + geometry (depth, width, area) for exp & pred
    res = {}
    print("\n==== Example 1a: melt-pool calibration vs AM-Bench ====")
    print(f"{'case':8s}{'P,V':>11s}{'loss':>8s}   depth(e/p) width(e/p) area(e/p) um/um/um^2")
    for k in range(5):
        P, V = CASES[k]
        M = predict_pool(p, P, V)                          # max-over-time melt-pool cross-section
        loss = float(np.sum((exp[k] - M)**2) / np.sum(exp[k]**2))
        ge = geom_um(exp[k]); gp = geom_um(M)
        res[k] = dict(P=P, V=V, M=M, exp=onp.array(exp[k]), loss=loss, ge=ge, gp=gp)
        tag = 'calib' if k == 0 else 'test'
        print(f"{k}({tag}){f'{P:.0f},{V:.0f}':>11s}{loss:>8.3f}   "
              f"{ge[0]:.1f}/{gp[0]:.1f}  {ge[1]:.1f}/{gp[1]:.1f}  {ge[2]:.0f}/{gp[2]:.0f}")
    # average relative error over test cases 1-4
    rel = onp.array([[abs(res[k]['gp'][i]-res[k]['ge'][i])/(res[k]['ge'][i]+1e-9)*100 for i in range(3)]
                     for k in [1, 2, 3, 4]])
    avg = rel.mean(axis=0)
    print(f"\nAverage relative error (#1-4):  Depth {avg[0]:.1f}%,  Width {avg[1]:.1f}%,  Area {avg[2]:.1f}%")
    render(res, rel, avg)
    return p


def render(res, rel, avg):
    '''Summary figure: LEFT = 3x4 melt-pool cross-section grid
    (Experiment / Prediction / Prediction-Experiment × test cases #1-4) with a 100 um scale bar;
    RIGHT = three stacked bar charts (depth / width / area), Experiment vs Prediction for cases
    #0-4; BOTTOM = average relative error (#1-4).'''
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    os.makedirs('data/figures', exist_ok=True)
    ext = [0, L * 1e3, L * 1e3, 0]
    test = [1, 2, 3, 4]; allk = [0, 1, 2, 3, 4]
    cmap_mp = 'seismic'                                              # 0->blue, 0.5->white, 1->red
    cmap_diff = LinearSegmentedColormap.from_list('bgr', ['mediumblue', '#74c476', 'red'])  # -1/0/+1

    fig = plt.figure(figsize=(16, 8))
    gs = fig.add_gridspec(3, 6, width_ratios=[1, 1, 1, 1, 0.25, 2.2],
                          hspace=0.12, wspace=0.12, left=0.06, right=0.97, top=0.9, bottom=0.12)
    rows = ['Experiment', 'Prediction', 'Prediction − Experiment']
    for i in range(3):
        for j, k in enumerate(test):
            ax = fig.add_subplot(gs[i, j])
            if i == 0:
                ax.imshow(res[k]['exp'], origin='upper', extent=ext, cmap=cmap_mp, vmin=0, vmax=1)
                ax.set_title(f"#{k}", fontsize=13)
            elif i == 1:
                ax.imshow(res[k]['M'], origin='upper', extent=ext, cmap=cmap_mp, vmin=0, vmax=1)
            else:
                ax.imshow(res[k]['M'] - res[k]['exp'], origin='upper', extent=ext,
                          cmap=cmap_diff, vmin=-1, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(rows[i], fontsize=12)
            if i == 2 and j == 0:                                    # 100 um scale bar
                ax.plot([15, 115], [188, 188], 'k-', lw=3)
                ax.text(65, 205, '100 µm', ha='center', va='top', fontsize=11)

    # right: three bar charts (depth / width / area), Experiment vs Prediction, cases #0-4
    metrics = [('Melt pool depth (µm)', 0), ('Melt pool width (µm)', 1), ('Melt pool area (µm$^2$)', 2)]
    x = onp.arange(5); bw = 0.38
    for i, (ylab, mi) in enumerate(metrics):
        axb = fig.add_subplot(gs[i, 5])
        e = [res[k]['ge'][mi] for k in allk]; pr = [res[k]['gp'][mi] for k in allk]
        axb.bar(x - bw / 2, e, bw, color='#1f77b4', label='Experiment')
        axb.bar(x + bw / 2, pr, bw, color='#ff7f0e', label='Prediction')
        axb.set_ylabel(ylab, fontsize=11); axb.set_xticks(x)
        axb.set_xticklabels([f'#{k}' for k in allk] if i == 2 else [''] * 5)
        axb.tick_params(direction='in')
        if i == 0:
            axb.legend(fontsize=10, frameon=False, loc='upper right')

    fig.suptitle('Example 1: Thermal parameter identification — Case 1–4 (Test)', fontsize=15)
    fig.text(0.33, 0.02,
             f'Average relative error (#1–4)    Depth : {avg[0]:.1f} %,  Width : {avg[1]:.1f} %,  Area: {avg[2]:.1f}%',
             ha='center', fontsize=13)
    fig.savefig('data/figures/ex1_thermal_slide12.png', dpi=120, bbox_inches='tight')
    print("saved data/figures/ex1_thermal_slide12.png")


if __name__ == "__main__":
    run()
