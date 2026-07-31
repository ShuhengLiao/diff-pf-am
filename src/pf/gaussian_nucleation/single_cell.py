"""One-cell Gaussian nucleus implantation with a direct ST gradient."""
import jax
import jax.numpy as np

from src.pf.gaussian_nucleation.common import straight_through
from src.pf.gaussian_nucleation.state import SingleCellImplantationState


def initialize_state(cells, dtype):
    del cells, dtype
    return SingleCellImplantationState()


def apply(
    eta_ac,
    q,
    event_hard,
    event_soft,
    bank,
    state,
    config,
):
    """Implant exactly one cell per event, without any neighbourhood operation."""
    del q, config
    orientation = jax.nn.one_hot(
        bank.orientation_draw, eta_ac.shape[1], dtype=eta_ac.dtype
    )
    eta_hard = np.where(event_hard[:, None], orientation, eta_ac)
    eta_soft = (
        (1.0 - event_soft[:, None]) * eta_ac
        + event_soft[:, None] * orientation
    )
    eta_next = straight_through(
        jax.lax.stop_gradient(eta_hard),
        eta_soft,
    )
    truncated = np.zeros_like(event_hard)
    return (
        eta_next,
        state,
        event_hard,
        event_soft,
        event_hard,
        event_soft,
        truncated,
    )
