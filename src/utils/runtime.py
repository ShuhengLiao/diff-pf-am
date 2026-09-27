"""Record the runtime and check the precision and device for paper runs."""
import importlib.metadata
import os
import platform


def runtime_metadata(packages):
    import jax
    return dict(python=platform.python_version(),
                versions={name: importlib.metadata.version(name) for name in packages},
                devices=[str(device) for device in jax.devices()],
                x64=bool(jax.config.x64_enabled))


def require_fp32(*, gpu=False):
    import jax
    if jax.config.x64_enabled:
        raise RuntimeError("Paper runs require JAX_ENABLE_X64=0 before Python starts")
    if gpu and not any(device.platform == "gpu" for device in jax.devices()):
        raise RuntimeError("Full phase-field experiments require the Linux NVIDIA GPU environment. "
                           "Use the CPU environment for bounded migration checks and plotting.")


def configure_environment():
    """Set the paper runtime defaults before importing JAX or PyTorch."""
    os.environ.setdefault("JAX_ENABLE_X64", "0")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.95")
    os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")
