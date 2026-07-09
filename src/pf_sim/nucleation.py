"""Forward-only stochastic nucleation mechanism for phase-field experiments."""
import jax
import jax.numpy as np

BOLTZMANN = 1.380649e-23
PLANCK = 6.62607015e-34
GAS_CONST = 8.31446261815324


def nucleation_probability(T, nc_args):
    """Classical heterogeneous nucleation probability per cell and time step.

    Units are SI: sigma_p [J/m^2], Lm [J/m^3], Qd [J/mol], dx [m], dt [s],
    and N_atom [1/m^3].
    """
    T_eff = np.minimum(np.asarray(T), 2000.0)
    T_eff = np.maximum(T_eff, 1.0)
    undercooling = np.maximum(nc_args["Tl"] - T_eff, 1e-12)
    theta = (nc_args["theta"] / 180.0) * np.pi
    f_theta = 0.25 * (2.0 + np.cos(theta)) * (1.0 - np.cos(theta))**2
    d_gv = nc_args["Lm"] * undercooling / nc_args["Tl"]
    d_gv_hom = 16.0 * np.pi * nc_args["sigma_p"]**3 / (3.0 * d_gv**2)

    log_a = (
        np.log(BOLTZMANN)
        + np.log(T_eff)
        + np.log(nc_args["N_atom"])
        - np.log(PLANCK)
        - nc_args["Qd"] / (GAS_CONST * T_eff)
    )
    log_j = log_a - d_gv_hom * f_theta / (BOLTZMANN * T_eff)
    log_events = log_j + np.log(nc_args["dt"]) + 3.0 * np.log(nc_args["dx"])
    events = np.exp(np.minimum(log_events, 80.0))
    return -np.expm1(-events)


def apply_nucleation(
    eta,
    T_prev,
    T_crt,
    rng_key,
    melted_any,
    nucleated_any,
    nc_args,
    num_oris,
):
    """Apply one stochastic single-cell nucleation event after an Allen-Cahn step.

    Returns (eta_next, rng_key_next, nc_mark, melted_any_next, nucleated_any_next,
    Pn, candidate_mark).
    """
    T_prev_flat = np.reshape(T_prev, (-1,))
    T_crt_flat = np.reshape(T_crt, (-1,))
    melted_any_next = melted_any | (T_crt_flat >= nc_args["Tl"])

    undercooling = nc_args["Tl"] - T_crt_flat
    candidate_mark = (
        (T_crt_flat < T_prev_flat)
        & (undercooling > 0.0)
        & (undercooling <= nc_args["max_undercooling"])
        & melted_any_next
        & (~nucleated_any)
    )

    Pn = np.reshape(nucleation_probability(T_crt_flat, nc_args), (-1,))
    key_rand, key_ori, rng_key_next = jax.random.split(rng_key, 3)
    random_matrix = jax.random.uniform(key_rand, T_crt_flat.shape)
    rand_oris = jax.random.randint(key_ori, T_crt_flat.shape, 0, num_oris)
    new_eta = jax.nn.one_hot(rand_oris, num_oris, dtype=eta.dtype)
    nc_mark = candidate_mark & (Pn > random_matrix)

    eta_next = np.where(nc_mark[:, None], new_eta, eta)
    nucleated_any_next = nucleated_any | nc_mark
    return eta_next, rng_key_next, nc_mark, melted_any_next, nucleated_any_next, Pn, candidate_mark

