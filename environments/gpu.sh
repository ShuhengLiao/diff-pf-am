#!/usr/bin/env bash
# Usage: bash environments/gpu.sh python -m diffpf.tasks... [arguments]
set -euo pipefail
export JAX_ENABLE_X64=0
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export TF_GPU_ALLOCATOR=cuda_malloc_async
exec "$@"
