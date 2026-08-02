"""Fixed settings for the reduced statistical morphology design workflow."""

from dataclasses import dataclass

from src.pf.shsh_design import config as reduced


@dataclass(frozen=True)
class DescriptorConfig:
    """Static descriptor geometry and smoothing parameters.

    Distances use micrometres.  ``roi`` is ``(z_start, z_stop, x_start,
    x_stop)`` in the reduced ``(z, y, x, K)`` grid.
    """

    roi: tuple[int, int, int, int]
    spacing_um: tuple[float, float, float]
    yz_x_indices: tuple[int, ...]
    x_bins: int = 16
    window: int = 5
    beta: float = 20.0
    abs_epsilon: float = 1.0e-4
    cld_bin_centers_um: tuple[float, ...] = tuple(
        float(value) for value in range(2, 161, 2)
    )
    cld_bandwidth_um: float = 2.0


def reduced_spacing_um():
    return (
        1000.0 * reduced.DOMAIN_HEIGHT / reduced.NZ,
        1000.0 * reduced.DOMAIN_WIDTH / reduced.NY,
        1000.0 * reduced.DOMAIN_LENGTH / reduced.NX,
    )


def evenly_spaced_indices(start, stop, count=16):
    if count < 1 or stop <= start:
        raise ValueError("count must be positive and stop must exceed start")
    if count > stop - start:
        raise ValueError("cannot select more unique indices than available cells")
    if count == 1:
        return (start + (stop - start - 1) // 2,)
    numerator = [index * (stop - start - 1) for index in range(count)]
    return tuple(start + round(value / (count - 1)) for value in numerator)


def make_reduced_descriptor_config(
    roi,
    *,
    beta=20.0,
    abs_epsilon=1.0e-4,
):
    z_start, z_stop, x_start, x_stop = (int(value) for value in roi)
    if not (0 <= z_start < z_stop <= reduced.NZ):
        raise ValueError("invalid z bounds in roi")
    if not (0 <= x_start < x_stop <= reduced.NX):
        raise ValueError("invalid x bounds in roi")
    return DescriptorConfig(
        roi=(z_start, z_stop, x_start, x_stop),
        spacing_um=reduced_spacing_um(),
        yz_x_indices=evenly_spaced_indices(x_start, x_stop, 16),
        beta=float(beta),
        abs_epsilon=float(abs_epsilon),
    )


TRAIN_BETA = 20.0
EVALUATION_BETA = 100.0
TRAIN_ABS_EPSILON = 1.0e-4
PROFILE_BINS = 16
LOCAL_WINDOW = 5
POWER_CONTROL_POINTS = 8
LEARNING_RATE_CANDIDATES = (1.0e-3, 3.0e-3, 1.0e-2, 3.0e-2)
LEARNING_RATE_PREFLIGHT_ITERATIONS = 20
SAME_INIT_ITERATIONS = 5000
MELT_STRIDE = 20
MELT_TAU = 20.0
