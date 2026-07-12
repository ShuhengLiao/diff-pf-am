"""Pair hard and soft nucleation without maintaining a second phase-field trajectory."""
from typing import NamedTuple

import jax
import jax.numpy as np

import src.pf.nucleation.hard as hard
import src.pf.nucleation.soft as soft
from src.pf.nucleation.common import episode_draws, liquid_fields, nucleation_intensity


class NucleationDiagnostics(NamedTuple):
    eta_hard: jax.Array
    eta_soft: jax.Array
    new_episode: jax.Array
    candidate_hard: jax.Array
    candidate_soft: jax.Array
    seed_hard: jax.Array
    seed_soft: jax.Array
    nucleus_hard: jax.Array
    nucleus_soft: jax.Array
    truncated_seed_hard: jax.Array


def straight_through(hard_value, soft_value):
    return soft_value + jax.lax.stop_gradient(hard_value - soft_value)


def apply_nucleation_st(state, eta_ac, temperature, parameters, config, step):
    temperature = np.reshape(temperature, (-1,))
    q, liquid_hard, liquid_soft = liquid_fields(eta_ac, config)
    new_episode = liquid_hard & (~state.hard.liquid_prev)
    episode_ready = np.where(new_episode, True, state.hard.episode_ready)
    threshold_draw, orientation_draw, priority_draw = episode_draws(
        state.rng_key,
        step,
        q.shape,
        config.num_orientations,
        eta_ac.dtype,
    )
    hard_intensity, soft_intensity = nucleation_intensity(
        temperature, parameters, config
    )
    eta_hard, hard_state, hard_diagnostics = hard.step(
        eta_ac,
        state.hard,
        new_episode,
        liquid_hard,
        q,
        temperature,
        threshold_draw,
        orientation_draw,
        priority_draw,
        jax.lax.stop_gradient(hard_intensity),
        config,
    )
    orientation_onehot = jax.nn.one_hot(
        hard_diagnostics[-1], config.num_orientations, dtype=eta_ac.dtype
    )
    eta_soft, soft_state, soft_diagnostics = soft.step(
        eta_ac,
        state.soft,
        episode_ready,
        new_episode,
        liquid_soft,
        q,
        temperature,
        hard_state.event_threshold,
        hard_state.priority,
        orientation_onehot,
        soft_intensity,
        config,
    )
    diagnostics = NucleationDiagnostics(
        eta_hard=eta_hard,
        eta_soft=eta_soft,
        new_episode=new_episode,
        candidate_hard=hard_diagnostics[0],
        candidate_soft=soft_diagnostics[0],
        seed_hard=hard_diagnostics[2],
        seed_soft=soft_diagnostics[1],
        nucleus_hard=hard_diagnostics[3],
        nucleus_soft=soft_diagnostics[2],
        truncated_seed_hard=hard_diagnostics[4],
    )
    return straight_through(eta_hard, eta_soft), hard_state, soft_state, diagnostics
