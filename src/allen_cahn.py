'''
Phase-field engine imported by every example: the Allen-Cahn RHS, the transient temperature models,
and the initial-condition helper.

- `make_rhs(shape, h, *, L0, Qg, gas_const, T_melt)` -> `rhs(eta, T, m_g, kappa_g)`: the Allen-Cahn
  per-step RHS (optimized `(Σηᵢ²)²` identity energy).
- `make_get_T(centroids, P, V, ...)` -> `get_T(t, eff, phi1, phi2)`: fixed-power transient Goldak T.
- `make_windowed_T(centroids, ...)` -> `(get_T(n, P, C), ...)`: time-varying-power windowed Goldak T.
- `initialization(poly)` -> one-hot initial eta.

Examples integrate with `checkpoint.remat_scan` (in-GPU sqrt-memory remat); `verify_gradient`
validates the bespoke `checkpoint.chunk` adjoint against finite differences using `make_rhs`.
'''
import jax
import jax.numpy as np
from src.arguments import args


def make_rhs(shape, h, *, L0, Qg, gas_const, T_melt):
    '''Optimized Allen-Cahn phase-field RHS builder. Returns rhs(eta, T, m_g, kappa_g) -> deta/dt,
    using the exact identity Sum_ij (eta_i eta_j)^2 = (Sum_i eta_i^2)^2 (no (N,oris,oris) outer
    product). m_g and kappa_g are passed per call so they can be calibratable (traced);
    L0/Qg/gas_const/T_melt are material constants (each example passes its own values).'''
    Nz, Ny, Nx, num_oris = shape
    h_x, h_y, h_z = h

    def rhs(eta, T, m_g, kappa_g):
        zeta = 0.5 * (1 - np.tanh(1e2 * (T / T_melt - 1)))

        def local_energy(e):
            s2 = np.sum(e**2, axis=1)
            e1 = np.sum(e**4 / 4. - e**2 / 2.)
            e2 = np.sum(s2**2) - np.sum(e**4)                       # (sum_i e_i^2)^2 identity
            e3 = np.sum((1 - zeta.reshape(-1))**2 * s2.reshape(-1))
            return m_g * (e1 + e2 + e3)
        lg = jax.grad(local_energy)(eta)

        e = np.reshape(eta, (Nz, Ny, Nx, num_oris))
        enx = np.concatenate((e[:, :, :1, :], e[:, :, :-1, :]), axis=2)
        epx = np.concatenate((e[:, :, 1:, :], e[:, :, -1:, :]), axis=2)
        eny = np.concatenate((e[:, :1, :, :], e[:, :-1, :, :]), axis=1)
        epy = np.concatenate((e[:, 1:, :, :], e[:, -1:, :, :]), axis=1)
        enz = np.concatenate((e[:1, :, :, :], e[:-1, :, :, :]), axis=0)
        epz = np.concatenate((e[1:, :, :, :], e[-1:, :, :, :]), axis=0)
        lap = -np.stack(((epx - 2 * e + enx) / h_x**2,
                         (epy - 2 * e + eny) / h_y**2,
                         (epz - 2 * e + enz) / h_z**2), axis=-1) * kappa_g
        lap = np.sum(lap.reshape(-1, num_oris, args.dim), axis=-1)
        Lg = L0 * np.exp(-Qg / (T * gas_const))
        return -Lg * (lg + lap)
    return rhs


def initialization(poly_sim):
    '''Initial eta (num_cells, num_oris): one-hot at each cell's grain-orientation index.'''
    num_nodes = len(poly_sim.mesh.cell_centers().points)
    eta = np.zeros((num_nodes, args.num_oris))
    eta = eta.at[np.arange(num_nodes), poly_sim.mesh.cell_data['ori_inds']].set(1)
    return eta


def make_get_T(centroids, P, V, *, alpha, rho, cp, total_time, t_off, dt, integral_steps,
               z_surface, y_track=0.1, x_start=-0.1, T0=300., T_cap=2000., axes=None):
    '''Transient Goldak semi-analytic temperature (Nguyen 1999) for a single-track moving source at
    speed V, analytically integrated over emission time with `integral_steps` sub-steps. Returns
    get_T(t, eff, phi1, phi2, P_sched=None) -> T (Ncells,1) at time t, heat input Q=eff*Pe.
    Semi-axes: by default power-dependent a=b=(Pe/V)*phi1, c=(Pe/V)*phi2 with the calibrated
    (eff,phi1,phi2) (Example 1a/1b); or, when `axes=(a,b,c)` is given, FIXED semi-axes independent of
    power (Example 2 design — decouples pool shape from power, phi1/phi2 then unused).
    Pe is the FIXED power P by default, or -- when a per-step power schedule P_sched (len n_steps+1)
    is passed -- the schedule sampled at each emission time (T is then differentiable in P_sched).'''
    x = np.array(centroids[:, [0]]); y = np.array(centroids[:, [1]]); z = np.array(centroids[:, [2]])
    coef = 2. / (rho * cp * (np.pi / 3) ** 1.5)

    def get_T(t, eff, phi1, phi2, P_sched=None):
        ts = np.linspace(t - total_time, t, integral_steps, False)
        dt_int = ts[1] - ts[0]
        tsr = np.repeat(ts[None, :], centroids.shape[0], axis=0)
        xl = x_start + (tsr + dt / 2.) * V
        laser_on = ((tsr + dt / 2.) > 0) * ((tsr + dt / 2.) <= t_off)
        # emission power: fixed P, or a per-step schedule sampled (interp) at the emission times ts
        Pe = P if P_sched is None else np.interp(ts / dt, np.arange(P_sched.shape[0]), P_sched)[None, :]
        if axes is None:
            a = Pe / V * phi1; b = a; c = Pe / V * phi2          # power-dependent pool (Example 1)
        else:
            a, b, c = axes                                       # fixed pool shape (Example 2 design)
        Q = eff * Pe * laser_on
        psix = 12 * alpha * (t - tsr) + a**2
        psiy = 12 * alpha * (t - tsr) + b**2
        psiz = 12 * alpha * (t - tsr) + c**2
        integ = Q * np.exp(-3 * ((xl - x)**2 / psix + (y_track - y)**2 / psiy + (z_surface - z)**2 / psiz)) \
            / (psix * psiy * psiz) ** 0.5
        T = T0 + coef * integ.sum(axis=1) * dt_int
        return np.where(T > T_cap, T_cap, T)[:, None]
    return get_T


def make_windowed_T(centroids, *, axes, alpha, vel, win, n_steps, dt,
                    domain_length, y_center, z_surface, T0=300., T_cap=2000.):
    '''Transient Goldak temperature for a TIME-VARYING power schedule P(t), computed on the fly with a
    finite history `win`-step window (memory O(Ncells*win) regardless of n_steps). Returns
    (get_T(n, P_full, C), kernel_and_gather(n, P_full)); differentiable in P_full. Used by Example 2's
    windowed backend (example2_backends.make_thermal_win) for the appendix studies.'''
    cx = np.array(centroids[:, 0]); cy = np.array(centroids[:, 1]); cz = np.array(centroids[:, 2])
    ax, ay, az = axes
    w = np.arange(win + 1)
    lag = w * dt
    dax = 12. * alpha * lag + ax**2
    day = 12. * alpha * lag + ay**2
    daz = 12. * alpha * lag + az**2
    denom = np.sqrt(dax * day * daz)
    ez = -3. * (cz[:, None] - z_surface)**2 / daz[None, :]

    def kernel_and_gather(n, P_full):
        m = n - w
        valid = (m >= 0).astype(np.float32)
        mc = np.clip(m, 0, n_steps)
        src_x = np.minimum(vel * (mc * dt), domain_length)
        ex = -3. * (cx[:, None] - src_x[None, :])**2 / dax[None, :]
        ey = -3. * (cy[:, None] - y_center)**2 / day[None, :]
        K = np.exp(ex + ey + ez) / denom[None, :]
        Pwin = P_full[mc] * valid
        return K, Pwin

    def get_T(n, P_full, C):
        K, Pwin = kernel_and_gather(n, P_full)
        T = T0 + C * dt * (K @ Pwin)
        return np.where(T > T_cap, T_cap, T)

    return get_T, kernel_and_gather
