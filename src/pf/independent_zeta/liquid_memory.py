"""Hard-forward liquid-memory and epitaxial-owner diagnostics."""
import jax.numpy as jnp


FULLY_LIQUID_ZETA_MAX = 0.05
SOLID_RELEASE_ZETA_MIN = 0.5
GRAIN_Q_MIN = 0.5


def update_fully_liquid_history(
    zeta,
    temperature,
    ever_above_liquidus,
    ever_fully_liquid,
    liquidus_temperature_K,
):
    """Update irreversible thermal and phase-field liquid-history masks."""
    zeta = jnp.reshape(zeta, (-1,))
    temperature = jnp.reshape(temperature, (-1,))
    above = ever_above_liquidus | (
        temperature >= jnp.asarray(liquidus_temperature_K, temperature.dtype)
    )
    fully_liquid = ever_fully_liquid | (
        above
        & (
            zeta
            <= jnp.asarray(FULLY_LIQUID_ZETA_MAX, dtype=zeta.dtype)
        )
    )
    return above, fully_liquid


def erase_fully_liquid_orientation(
    eta,
    zeta,
    ever_fully_liquid,
    release_zeta_min=SOLID_RELEASE_ZETA_MIN,
):
    """Hold eta at zero until a fully liquid cell re-enters the solid phase."""
    zeta = jnp.reshape(zeta, (-1,))
    hold_zero = ever_fully_liquid & (
        zeta < jnp.asarray(release_zeta_min, dtype=zeta.dtype)
    )
    return jnp.where(hold_zero[:, None], jnp.zeros_like(eta), eta), hold_zero


def _shift_with_zero(field, axis, offset):
    padding = [(0, 0)] * field.ndim
    if offset < 0:
        padding[axis] = (0, 1)
        padded = jnp.pad(field, padding, constant_values=0)
        slices = [slice(None)] * field.ndim
        slices[axis] = slice(1, None)
    else:
        padding[axis] = (1, 0)
        padded = jnp.pad(field, padding, constant_values=0)
        slices = [slice(None)] * field.ndim
        slices[axis] = slice(None, -1)
    return padded[tuple(slices)]


def propagate_epitaxial_owners(
    owner,
    owner_orientation,
    dominant_orientation,
    previous_solid,
    current_solid,
    reset_owner,
    grid_shape,
):
    """Propagate unique owners through matching six-neighbor solid parents.

    A newly ordered cell without a matching solid parent is reported as an
    orphan birth.  Owners are diagnostic labels and do not alter eta.
    """
    shape = tuple(int(value) for value in grid_shape)
    owner_field = jnp.reshape(owner, shape)
    dominant = jnp.reshape(dominant_orientation, shape)
    previous = jnp.reshape(previous_solid, shape)
    current = jnp.reshape(current_solid, shape)
    reset = jnp.reshape(reset_owner, shape)
    orientations = jnp.asarray(owner_orientation)

    owner_field = jnp.where(reset, 0, owner_field)
    owner_matches = jnp.where(
        owner_field > 0,
        orientations[owner_field] == dominant,
        False,
    )
    changed_solid = current & (owner_field > 0) & ~owner_matches
    owner_field = jnp.where(changed_solid, 0, owner_field)

    sentinel = jnp.asarray(jnp.iinfo(owner_field.dtype).max, owner_field.dtype)
    candidates = []
    for axis in range(3):
        for offset in (-1, 1):
            neighbor_owner = _shift_with_zero(owner_field, axis, offset)
            neighbor_solid = _shift_with_zero(previous, axis, offset)
            neighbor_orientation = jnp.where(
                neighbor_owner > 0,
                orientations[neighbor_owner],
                -1,
            )
            valid = (
                (neighbor_owner > 0)
                & neighbor_solid
                & (neighbor_orientation == dominant)
            )
            candidates.append(jnp.where(valid, neighbor_owner, sentinel))
    inherited = jnp.min(jnp.stack(candidates, axis=0), axis=0)
    inherited = jnp.where(inherited == sentinel, 0, inherited)
    needs_owner = current & (owner_field == 0)
    assigned = needs_owner & (inherited > 0)
    owner_next = jnp.where(assigned, inherited, owner_field)
    birth = current & ~previous
    orphan_birth = birth & (owner_next == 0)
    epitaxial_birth = birth & (owner_next > 0)
    return (
        jnp.reshape(owner_next, (-1,)),
        jnp.reshape(epitaxial_birth, (-1,)),
        jnp.reshape(orphan_birth, (-1,)),
    )
