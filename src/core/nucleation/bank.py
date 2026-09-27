"""Load the frozen nucleation bank into its model representation."""


def load_bank(arrays):
    import jax.numpy as jnp
    from core.model import CompactSphereBank
    return CompactSphereBank(**{
        name: jnp.asarray(arrays["bank_" + name])
        if name in ("site_linear_indices", "threshold_uniform", "orientations", "priority")
        else arrays["bank_" + name].item()
        for name in CompactSphereBank._fields
    })
