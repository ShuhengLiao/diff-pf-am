"""Topology-only CET diagnostics for the independent zeta experiments."""
import numpy as np
from scipy import ndimage


SIX_CONNECTED = ndimage.generate_binary_structure(3, 1)


def substrate_connected_columnar_mask(final_solid, ever_liquid, equiaxed):
    """Keep non-equiaxed remelted solid connected directly to unmelted solid.

    Connectivity is computed after removing the equiaxed band.  This prevents
    a columnar island above an equiaxed barrier from inheriting connectivity
    through cells that are no longer part of the columnar candidate mask.
    """
    final_solid = np.asarray(final_solid, dtype=bool)
    ever_liquid = np.asarray(ever_liquid, dtype=bool)
    equiaxed = np.asarray(equiaxed, dtype=bool)
    if not (
        final_solid.shape == ever_liquid.shape == equiaxed.shape
        and final_solid.ndim == 3
    ):
        raise ValueError("operational CET masks must be matching 3D arrays")

    candidate = final_solid & ever_liquid & ~equiaxed
    source_solid = final_solid & ~ever_liquid
    labels, _ = ndimage.label(candidate, structure=SIX_CONNECTED)
    touching_source = np.zeros(candidate.shape, dtype=bool)
    for axis in range(3):
        lower = [slice(None)] * 3
        upper = [slice(None)] * 3
        lower[axis] = slice(None, -1)
        upper[axis] = slice(1, None)
        lower = tuple(lower)
        upper = tuple(upper)
        touching_source[lower] |= source_solid[upper]
        touching_source[upper] |= source_solid[lower]

    source_labels = np.unique(labels[candidate & touching_source])
    source_labels = source_labels[source_labels > 0]
    return np.isin(labels, source_labels)
