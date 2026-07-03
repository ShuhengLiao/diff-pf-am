'''
Example 1 — Step 3: grain-structure validation and grain-size-DISTRIBUTION calibration against the
real AM-Bench case-0 EBSD (grain.jpg -> gb.npy grain boundaries). Three subcommands:

  compare-baseline (Part 1)  Compare the case-0 grain structure for step-2's INITIAL [1,1] vs step-2's
                             calibrated (m_g,kappa_g). Step 2 matched the AGI at a SPECIFIC LOCATION
                             (make_agi_loss: width AGI over a fixed depth band, depth AGI over a fixed
                             width band) — NOT a whole-pool average — so the AGI reported/shaded here is
                             measured at that same location. Views: (a) grain-structure cross-sections,
                             (b) grain-size distributions, (c) AGI vs distance to the melt-pool surface.
  calibrate-dist   (Part 2)  Calibrate (m_g,kappa_g) to the real grain-size DISTRIBUTION (lineal-path
                             L(r)), compared in PHYSICAL um. Writes data/numpy/grain_real_lineal_params.npy.
  compare-dist     (Part 3)  The Part-1 comparison with the Part-2 distribution-calibrated params.

Grids: sim = 2 um/px; real gb.npy = 1 px = 1 um, with its melt region taken as the SIM exp0 pool resized
onto the gb grid (exp0_real_mask) so real and sim melt pools match physically (~141x137 um).
Usage: python -m src.ex1_step3_todo [compare-baseline|calibrate-dist|compare-dist]  (default compare-baseline)
'''
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import sys
import time
import numpy as onp
import jax, jax.numpy as np
import optax
import src.ex1_step2_grain as G

XSLICE = 50            # mid-track y-z cross-section of the sim melt pool
PX_UM = 2.0            # sim grid: 2 um/px
PX_UM_REAL = 1.0       # real gb.npy grid: 1 px = 1 um (exp0 200 um resized to 201 px; see exp0_real_mask)
REAL_SHAPE = (151, 201)
SIM_ROWS = 75          # crop sim cross-sections to the top SIM_ROWS rows (=150 um) -> same FOV as the real
LOC_W_FRAC = (0.52, 0.59)   # step-2's width-AGI location: depth-from-surface band (from z58:63 slice)
LOC_D_FRAC = (0.36, 0.43)   # step-2's depth-AGI location: width-from-left band  (from y40:45 slice)
RMAX_UM = 22           # lineal-path horizon (um); sim (2 um/px) uses K_SIM px lags
K_SIM = RMAX_UM // 2   # 11 sim px lags = 2,4,..,22 um
TAU = 100.             # lineal-path softmax sharpness
EPS = 1e-6
N_STEPS = 7500
CHUNK = 75


# ---------------- real AM-Bench case-0 grain target (consolidated from the old src/ambench_real.py) -----
_GRAIN = os.path.join(os.path.dirname(__file__), '..', 'data', 'ambench', 'grain')


def load_real():
    gb = onp.load(f'{_GRAIN}/gb.npy').astype(bool)       # (151,201) grain boundaries from grain.jpg
    mask = onp.load(f'{_GRAIN}/mask.npy').astype(bool)   # (151,201) original melt pool (unused; see exp0_real_mask)
    return gb, mask


def _chords(boundary, mask, axis):
    '''Line-intercept chord lengths (in pixels) along `axis`, within the melt mask.'''
    b = boundary if axis == 1 else boundary.T
    m = mask if axis == 1 else mask.T
    lengths = []
    for row_b, row_m in zip(b, m):
        idx = onp.where(row_m)[0]
        if idx.size < 2:
            continue
        seg = slice(idx.min(), idx.max() + 1)
        bnd = onp.where(row_b[seg])[0]
        if bnd.size < 1:
            lengths.append(idx.max() - idx.min() + 1.0)   # one grain spanning the segment
            continue
        cuts = onp.concatenate([[0], bnd, [seg.stop - seg.start - 1]])
        lengths.extend(onp.diff(cuts)[onp.diff(cuts) > 0].tolist())
    return onp.array(lengths, float)


def _lineal_dir(boundary, mask, axis, r_max):
    '''Empirical lineal-path L(r) = P(a length-r window along `axis` is boundary-free | in mask), r in px.'''
    b = boundary if axis == 1 else boundary.T
    m = mask if axis == 1 else mask.T
    free = onp.zeros(r_max); tot = onp.zeros(r_max)
    for rb, rm in zip(b, m):
        idx = onp.where(rm)[0]
        if idx.size < 2:
            continue
        s = slice(idx.min(), idx.max() + 1)
        bb = rb[s].astype(int)
        csum = onp.concatenate([[0], onp.cumsum(bb)])
        n = bb.size
        for r in range(1, r_max + 1):
            if r > n:
                break
            nstart = n - r + 1
            bnd_in = csum[r:] - csum[1:nstart + 1]
            free[r - 1] += onp.sum(bnd_in == 0); tot[r - 1] += nstart
    return free / onp.maximum(tot, 1)


def exp0_real_mask(exp0, shape=REAL_SHAPE):
    '''Melt-pool mask for the real gb.npy grid, derived from the SIM exp0 pool instead of the oversized
    mask.npy: resize exp0 (100x100 @ 2um/px = 200 um) to 201x201 so 1 px = 1 um, orient surface-up
    (widest row at z=0, matching gb), and crop to gb's 151x201. The real melt region then matches the
    sim pool physically (~141x137 um), fixing the ~2x size gap of mask.npy.'''
    import scipy.ndimage as ndi
    exp0 = onp.array(exp0) > 0.5
    if exp0[0].sum() < exp0[-1].sum():
        exp0 = exp0[::-1]                                              # surface (widest end) -> row 0
    big = ndi.zoom(exp0.astype(float), 201 / exp0.shape[0], order=0) > 0.5   # ~201x201 @ ~1 um/px
    return big[:shape[0], :shape[1]]


def real_lineal_um(exp0):
    '''Real grain.jpg lineal-path along width (y) and depth (z), sampled at PHYSICAL lags 2,4,..,RMAX_UM
    um (gb @1um/px within the exp0-derived mask), so it aligns with the 2 um/px sim lags.'''
    gb, _ = load_real()
    rmask = exp0_real_mask(onp.array(exp0))
    Ly = _lineal_dir(gb, rmask, 1, RMAX_UM)[1::2]     # r = 2,4,..,22 px = um
    Lz = _lineal_dir(gb, rmask, 0, RMAX_UM)[1::2]
    return Ly, Lz


# ---------------- grain-analysis helpers ----------------
def sim_boundary_xsec(eta):
    '''(1e6,30) eta -> grain-id map (Nz,Ny) at x=XSLICE.'''
    return onp.argmax(onp.array(eta).reshape(100, 100, 100, G.NUM_ORIS)[:, :, XSLICE, :], axis=-1)


def boundary_from_ids(ids):
    gx = onp.zeros_like(ids, bool); gy = onp.zeros_like(ids, bool)
    gx[:, :-1] = onp.diff(ids, axis=1) != 0
    gy[:-1, :] = onp.diff(ids, axis=0) != 0
    return gx | gy


def sim_chords(ids, mask, axis):
    return _chords(boundary_from_ids(ids), mask, axis) * PX_UM


def band_agi(boundary, mask, px):
    '''AGI at step-2's SPECIFIC location: width (horizontal) AGI averaged over the depth band LOC_W_FRAC
    below the surface, and depth (vertical) AGI averaged over the width band LOC_D_FRAC. Returns
    (agi_w, agi_d) in um -- the location-consistent measure the baseline calibration actually optimized.'''
    zr = onp.where(mask.any(1))[0]; yr = onp.where(mask.any(0))[0]
    z0, z1, y0, y1 = int(zr.min()), int(zr.max()), int(yr.min()), int(yr.max())
    surf = z0 if mask[z0].sum() >= mask[z1].sum() else z1
    dz, dy = z1 - z0, y1 - y0
    zb = sorted(int(round(surf + (1 if surf == z0 else -1) * f * dz)) for f in LOC_W_FRAC)
    yb = [int(round(y0 + f * dy)) for f in LOC_D_FRAC]

    def _agi(lo, hi, axis):
        vals = []
        for i in range(lo, hi + 1):
            line = mask[i] if axis == 1 else mask[:, i]
            idx = onp.where(line)[0]
            if idx.size < 2:
                continue
            seg = boundary[i, idx.min():idx.max() + 1] if axis == 1 else boundary[idx.min():idx.max() + 1, i]
            vals.append(idx.size * px / max(int(seg.sum()), 1))
        return float(onp.mean(vals)) if vals else float('nan')
    return _agi(zb[0], zb[1], 1), _agi(yb[0], yb[1], 0)


def agi_profiles(boundary, mask, px):
    '''AGI (grain size, um) per melt line as a function of distance to the melt-pool center.
    Returns (dh, ah, dv, av):
      dh, ah  horizontal AGI per row z = (melt width)/(#horizontal GB intercepts), vs DEPTH below the
              melt-pool surface (top center, Z=0; surface = the wider end of the melt z-range),
      dv, av  vertical   AGI per col y = (melt depth)/(#vertical   GB intercepts), vs signed horizontal
              distance from the melt-pool center (y centroid). AGI = line length / #GB intercepts.'''
    y_c = onp.argwhere(mask)[:, 1].mean()
    zr = onp.where(mask.any(axis=1))[0]
    z_surf = zr.min() if mask[zr.min()].sum() >= mask[zr.max()].sum() else zr.max()
    Nz, Ny = mask.shape
    dh, ah, dv, av = [], [], [], []
    for z in range(Nz):
        idx = onp.where(mask[z])[0]
        if idx.size < 2:
            continue
        nb = int(boundary[z, idx.min():idx.max() + 1].sum())
        ah.append(idx.size * px / max(nb, 1)); dh.append(abs(z - z_surf) * px)
    for y in range(Ny):
        idx = onp.where(mask[:, y])[0]
        if idx.size < 2:
            continue
        nb = int(boundary[idx.min():idx.max() + 1, y].sum())
        av.append(idx.size * px / max(nb, 1)); dv.append((y - y_c) * px)
    return onp.array(dh), onp.array(ah), onp.array(dv), onp.array(av)


def _binned(d, a, edges):
    '''Mean of `a` within each distance bin (nan where empty) + bin centers.'''
    c = 0.5 * (edges[1:] + edges[:-1])
    k = onp.digitize(d, edges)
    m = onp.array([a[k == j].mean() if onp.any(k == j) else onp.nan for j in range(1, len(edges))])
    return c, m


def load_dist_params(default=None):
    '''Part-2 distribution-calibrated (m_g,kappa_g) = last step in grain_real_lineal_params.npy.'''
    pf = 'data/numpy/grain_real_lineal_params.npy'
    if os.path.exists(pf):
        Ph = onp.load(pf); nz = onp.where(Ph.any(axis=1))[0]
        if len(nz):
            return float(Ph[nz[-1], 0]), float(Ph[nz[-1], 1])
    if default is None:
        raise SystemExit(f"{pf} not found — run `python -m src.ex1_step3_todo calibrate-dist` first.")
    return default


# ================ Parts 1 & 3: structure / distribution / AGI-vs-distance comparison ================
def compare(tag, m_cal, k_cal, out, reuse=True):
    '''Compare real grain.jpg vs sim INITIAL [1,1] vs sim calibrated (m_cal,k_cal) for case 0. AGI is the
    location-specific (band) AGI step-2 optimized. Sim cross-sections are cached (reuse=True).'''
    poly, centroids, y0, mask = G.build()
    mask_np = onp.array(mask) > 0.5
    rgb_z = onp.array(poly.unique_oris_rgb[2])
    cache = out.replace('data/figures/', 'data/numpy/').replace('.png', '_ids.npz')
    hit = None
    if reuse and os.path.exists(cache):
        zc = onp.load(cache)                                    # cache keyed by (m_cal,k_cal)
        if 'mk' in zc and abs(float(zc['mk'][0]) - m_cal) < 1e-6 and abs(float(zc['mk'][1]) - k_cal) < 1e-6:
            hit = (zc['init'], zc['cal'])
    if hit is not None:
        ids_i, ids_c = hit
        print(f"[{tag}] reusing cached cross-sections from {cache}")
    else:
        get_T = G.make_get_T(centroids, *G.CASES[0]); rhs = G.make_rhs(get_T)
        sim = G.make_simulate(rhs, y0, N_STEPS, CHUNK)
        print(f"[{tag}] simulating case 0: initial [1,1] and calibrated ({m_cal:.3f},{k_cal:.3f})")
        ids_i = sim_boundary_xsec(sim([1., 1., *G.THERMAL]))
        ids_c = sim_boundary_xsec(sim([float(m_cal), float(k_cal), *G.THERMAL]))
        os.makedirs('data/numpy', exist_ok=True)
        onp.savez(cache, init=ids_i, cal=ids_c, mk=onp.array([m_cal, k_cal]))

    gb, _ = load_real()
    rmask = exp0_real_mask(mask)                              # sim-pool mask on the gb grid (1 um/px)
    r_cy = _chords(gb, rmask, 1) * PX_UM_REAL; r_cz = _chords(gb, rmask, 0) * PX_UM_REAL
    edges = onp.linspace(0, 40, 21)
    cy_i = sim_chords(ids_i, mask_np, 1); cz_i = sim_chords(ids_i, mask_np, 0)
    cy_c = sim_chords(ids_c, mask_np, 1); cz_c = sim_chords(ids_c, mask_np, 0)
    # location-specific (band) AGI = what step-2 calibrated
    ra_w, ra_d = band_agi(gb, rmask, PX_UM_REAL)
    ia_w, ia_d = band_agi(boundary_from_ids(ids_i), mask_np, PX_UM)
    ca_w, ca_d = band_agi(boundary_from_ids(ids_c), mask_np, PX_UM)
    dh_r, ah_r, dv_r, av_r = agi_profiles(gb, rmask, PX_UM_REAL)
    dh_i, ah_i, dv_i, av_i = agi_profiles(boundary_from_ids(ids_i), mask_np, PX_UM)
    dh_c, ah_c, dv_c, av_c = agi_profiles(boundary_from_ids(ids_c), mask_np, PX_UM)
    print(f"  location AGI width/depth  real={ra_w:.1f}/{ra_d:.1f}  init={ia_w:.1f}/{ia_d:.1f}  "
          f"{tag}={ca_w:.1f}/{ca_d:.1f} um")

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    os.makedirs('data/figures', exist_ok=True)
    fig = plt.figure(figsize=(15, 13))
    gs = GridSpec(3, 6, figure=fig, hspace=0.5, wspace=0.85, top=0.92, bottom=0.06, left=0.07, right=0.97)
    # (a) grain-structure cross-sections (title AGI = location width/depth, um); sim cropped to real FOV
    sim_i = rgb_z[ids_i][100 - SIM_ROWS:, :]; sim_c = rgb_z[ids_c][100 - SIM_ROWS:, :]
    a0 = fig.add_subplot(gs[0, 0:2]); a0.imshow(1 - (gb * rmask), cmap='gray', origin='upper', aspect='auto')
    a0.set_title(f"REAL grain.jpg (1um/px)\nAGI {ra_w:.1f}/{ra_d:.1f}", fontsize=11); a0.set_xticks([]); a0.set_yticks([])
    a1 = fig.add_subplot(gs[0, 2:4]); a1.imshow(sim_i, origin='lower', aspect='auto')
    a1.set_title(f'sim initial [1,1]\nAGI {ia_w:.1f}/{ia_d:.1f}', fontsize=11); a1.set_xticks([]); a1.set_yticks([])
    a2 = fig.add_subplot(gs[0, 4:6]); a2.imshow(sim_c, origin='lower', aspect='auto')
    a2.set_title(f'sim {tag}\nAGI {ca_w:.1f}/{ca_d:.1f}', fontsize=11); a2.set_xticks([]); a2.set_yticks([])
    # (b) grain-size distributions
    axw = fig.add_subplot(gs[1, 0:3]); axd = fig.add_subplot(gs[1, 3:6])
    for ax, cr, ci, cc, ttl in [(axw, r_cy, cy_i, cy_c, 'width (y)'),
                                 (axd, r_cz, cz_i, cz_c, 'depth (z)')]:
        ax.hist(cr, bins=edges, density=True, alpha=0.45, color='k', label='REAL')
        ax.hist(ci, bins=edges, density=True, histtype='step', color='#ff7f0e', lw=2, label='initial')
        ax.hist(cc, bins=edges, density=True, histtype='step', color='#1f77b4', lw=2, label=tag)
        ax.set_title(f'grain-size distribution — {ttl}'); ax.set_xlabel('grain size (um)'); ax.legend(fontsize=8)
    # (c) AGI vs distance to melt-pool surface; shaded band = step-2's calibration location
    axh = fig.add_subplot(gs[2, 0:3]); axv = fig.add_subplot(gs[2, 3:6])
    rzr = onp.where(rmask.any(1))[0]; ryr = onp.where(rmask.any(0))[0]
    depth_um = (rzr.max() - rzr.min()) * PX_UM_REAL; yc = onp.argwhere(rmask)[:, 1].mean()
    hb = (LOC_W_FRAC[0] * depth_um, LOC_W_FRAC[1] * depth_um)
    vb = ((ryr.min() + LOC_D_FRAC[0] * (ryr.max() - ryr.min()) - yc) * PX_UM_REAL,
          (ryr.min() + LOC_D_FRAC[1] * (ryr.max() - ryr.min()) - yc) * PX_UM_REAL)
    eh = onp.linspace(0, dh_r.max(), 11); ev = onp.linspace(dv_r.min(), dv_r.max(), 11)
    panels = [(axh, eh, hb, [(dh_r, ah_r), (dh_i, ah_i), (dh_c, ah_c)],
               'horizontal AGI vs depth below surface', 'depth below melt-pool surface, z=0 at top (um)'),
              (axv, ev, vb, [(dv_r, av_r), (dv_i, av_i), (dv_c, av_c)],
               'vertical AGI vs horizontal distance', 'distance from melt-pool center, y (um)')]
    cols = ['k', '#ff7f0e', '#1f77b4']; labs = ['REAL', 'initial', tag]
    for ax, edges2, band, series, ttl, xlab in panels:
        ax.axvspan(band[0], band[1], color='0.85', zorder=0, label='step-2 AGI location')
        for (d, a), col, lab in zip(series, cols, labs):
            c, m = _binned(d, a, edges2)
            ax.plot(c, m, '-o', color=col, ms=4, lw=2, label=lab)
        ax.set_title(ttl); ax.set_xlabel(xlab); ax.set_ylabel('AGI (um)'); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.suptitle(f'Step 3 — case 0: real grain.jpg vs sim (initial vs {tag})', fontsize=15, y=0.965)
    fig.savefig(out, dpi=120, bbox_inches='tight')
    print(f'saved {out}')


def compare_baseline():
    '''Part 1: step-2 initial [1,1] vs step-2 mean-AGI-calibrated (data/numpy/grain_params.npy).'''
    m, k = G.load_calibrated()
    compare('calibrated (mean-AGI)', m, k, 'data/figures/ex1_step3_compare_baseline.png')


def compare_dist():
    '''Part 3: step-2 initial [1,1] vs Part-2 distribution-calibrated (grain_real_lineal_params.npy).'''
    m, k = load_dist_params()
    compare('calibrated (distribution)', m, k, 'data/figures/ex1_step3_compare_dist.png')


# ================ Part 2: calibrate to the real grain-size DISTRIBUTION (lineal-path, physical um) ======
def _lineal_axis(p2d, mask2d, r_max, axis):
    '''Differentiable lineal-path L(r) along `axis` of the sharp soft field p2d (Nz,Ny,oris), r in px.'''
    b = np.abs(np.diff(p2d, axis=axis)).sum(-1) / 2.
    if axis == 0:
        b = b.T; m = mask2d.T
    else:
        m = mask2d
    surv = np.log(np.clip(1. - b, EPS, 1.))
    cs = np.concatenate([np.zeros_like(surv[:, :1]), np.cumsum(surv, axis=1)], axis=1)
    N = cs.shape[1]
    out = []
    for r in range(1, r_max + 1):
        o = r - 1
        if o >= N:
            out.append(out[-1]); continue
        seg = np.exp(cs[:, o:] - cs[:, :N - o])
        w = m[:, :N - o] * m[:, o:]
        out.append(np.sum(seg * w) / (np.sum(w) + EPS))
    return np.stack(out)


def sim_lineal(eta, mask2d):
    '''Differentiable sim lineal-path (width Ly, depth Lz) at x=XSLICE, at r=1..K_SIM px = 2,4,..,RMAX_UM
    um (sim grid 2 um/px), aligned with the real physical lags.'''
    exc = eta.reshape(100, 100, 100, G.NUM_ORIS)[:, :, XSLICE, :]
    norm = np.maximum(np.linalg.norm(exc, axis=-1, keepdims=True), 1e-3)
    p = jax.nn.softmax(TAU * exc / norm, axis=-1)
    return _lineal_axis(p, mask2d, K_SIM, 1), _lineal_axis(p, mask2d, K_SIM, 0)


def calibrate_dist(n_iters=120, n_steps=N_STEPS, chunk=CHUNK, lr=2e-2, test_only=False):
    '''Part 2: calibrate (m_g,kappa_g) so the sim grain-size DISTRIBUTION (lineal-path L(r), physical um)
    matches the corrected real target (gb @1um/px within exp0_real_mask). Writes grain_real_lineal_params.npy.'''
    poly, centroids, y0, mask = G.build()
    mask2d = np.array(onp.array(mask))                          # exp0 melt mask (Nz,Ny), sim 2 um/px
    Ly_t, Lz_t = [np.array(x) for x in real_lineal_um(onp.array(mask))]   # 11 vals @ 2,4,..,22 um
    P, V = G.CASES[0]
    get_T = G.make_get_T(centroids, P, V); rhs = G.make_rhs(get_T)
    simulate = G.make_simulate(rhs, y0, n_steps, chunk)

    def fp(p2): return [p2[0], p2[1], *G.THERMAL]
    def loss_scalar(p2):
        Ly, Lz = sim_lineal(simulate(fp(p2)), mask2d)          # 11 vals @ matching um lags
        return np.mean((Ly - Ly_t)**2) + np.mean((Lz - Lz_t)**2)

    if test_only:
        for tag, p2 in [('init[1,1]', [1., 1.]), ('mean-AGI-cal[3.78,0.24]', [3.783, 0.238])]:
            Ly, Lz = sim_lineal(simulate(fp(np.array(p2))), mask2d)
            print(f"{tag}: loss={float(loss_scalar(np.array(p2))):.4f}  sim Ly={onp.round(onp.array(Ly[:6]),2)}")
        print(f"   REAL Ly={onp.round(onp.array(Ly_t[:6]),2)}  Lz={onp.round(onp.array(Lz_t[:6]),2)}")
        return

    vg = jax.jit(jax.value_and_grad(loss_scalar))
    p = np.array([1., 1.]); opt = optax.adam(lr); st = opt.init(p)
    Ph = onp.zeros((n_iters + 1, 2)); Ph[0] = onp.array(p); t0 = time.time()
    print(f"Part-2 distribution (lineal-path, physical um) calibration; steps={n_steps}")
    for it in range(n_iters):
        l, g = vg(p); upd, st = opt.update(g, st); p = optax.apply_updates(p, upd); Ph[it + 1] = onp.array(p)
        if it % 10 == 0 or it == n_iters - 1:
            print(f"iter {it:3d} m_g={float(p[0]):.3f} kappa_g={float(p[1]):.3f} loss={float(l):.4f} [{time.time()-t0:.0f}s]")
            onp.save('data/numpy/grain_real_lineal_params.npy', Ph)
    onp.save('data/numpy/grain_real_lineal_params.npy', Ph)
    print(f"calibrated m_g={float(p[0]):.3f} kappa_g={float(p[1]):.3f}")
    return p


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'compare-baseline'
    if cmd == 'compare-baseline':
        compare_baseline()
    elif cmd == 'calibrate-dist':
        calibrate_dist()
    elif cmd == 'compare-dist':
        compare_dist()
    else:
        raise SystemExit(f"unknown subcommand {cmd!r}; use compare-baseline | calibrate-dist | compare-dist")
