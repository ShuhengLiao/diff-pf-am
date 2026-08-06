"""Causal masks for strict-history CET channel diagnostics."""
import numpy as np


def classify_gate_failed_channels(
    final_descendant,
    qualified_descendant,
    qualified_columnar,
    owner_event_step,
    first_strict_history_step,
    history_min_q,
    history_min_zeta,
    *,
    q_max=0.1,
    zeta_max=0.05,
):
    """Separate timing failures from cells that never become deep liquid."""
    arrays = tuple(
        np.asarray(value)
        for value in (
            final_descendant,
            qualified_descendant,
            qualified_columnar,
            owner_event_step,
            first_strict_history_step,
            history_min_q,
            history_min_zeta,
        )
    )
    shape = arrays[0].shape
    if not shape or any(value.shape != shape for value in arrays):
        raise ValueError("history-channel fields must have one matching shape")
    (
        final_descendant,
        qualified_descendant,
        qualified_columnar,
        owner_event_step,
        first_strict_history_step,
        history_min_q,
        history_min_zeta,
    ) = arrays
    final_descendant = final_descendant.astype(bool)
    qualified_descendant = qualified_descendant.astype(bool)
    qualified_columnar = qualified_columnar.astype(bool)
    gate_failed = final_descendant & ~qualified_descendant
    q_failed = gate_failed & (history_min_q >= float(q_max))
    zeta_failed = gate_failed & (history_min_zeta >= float(zeta_max))
    eventual_strict = first_strict_history_step >= 0
    late_strict = (
        gate_failed
        & eventual_strict
        & (first_strict_history_step > owner_event_step)
    )
    never_strict = gate_failed & ~eventual_strict
    channel = gate_failed & qualified_columnar
    return {
        "gate_failed": gate_failed,
        "q_only_failure": q_failed & ~zeta_failed,
        "zeta_only_failure": zeta_failed & ~q_failed,
        "both_failure": q_failed & zeta_failed,
        "late_strict": late_strict,
        "never_strict": never_strict,
        "channel": channel,
        "late_fillable_channel": channel & late_strict,
        "never_fillable_channel": channel & never_strict,
        "timing_oracle_qualified": qualified_descendant | late_strict,
    }


def direct_owner_support_masks(owner_id, fired, stencil):
    """Return owner-matched written support and fired-support multiplicity."""
    owner_id = np.asarray(owner_id, dtype=np.int32)
    fired = np.asarray(fired, dtype=bool).reshape(-1)
    count = int(stencil.num_sites)
    if fired.size < count:
        raise ValueError("fired table is shorter than the stencil")
    targets = np.asarray(stencil.target_cell_indices[:count], dtype=np.int64)
    valid = np.asarray(stencil.target_valid[:count], dtype=bool)
    direct = np.zeros(owner_id.size, dtype=bool)
    multiplicity = np.zeros(owner_id.size, dtype=np.int16)
    owner_flat = owner_id.reshape(-1)
    for site_index in np.flatnonzero(fired[:count]):
        site_targets = targets[site_index][valid[site_index]]
        multiplicity[site_targets] += 1
        site_id = int(site_index) + 1
        matches = owner_flat[site_targets] == site_id
        direct[site_targets[matches]] = True
    return direct.reshape(owner_id.shape), multiplicity.reshape(owner_id.shape)


def deep_liquid_track(track_solid, first_strict_history_step):
    """Restrict a solidified track to cells satisfying both history gates."""
    track_solid = np.asarray(track_solid, dtype=bool)
    first_strict_history_step = np.asarray(first_strict_history_step)
    if track_solid.shape != first_strict_history_step.shape:
        raise ValueError("track and history-step fields must match")
    return track_solid & (first_strict_history_step >= 0)
