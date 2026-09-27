from pathlib import Path
import os

import pytest

os.environ.setdefault("JAX_ENABLE_X64", "0")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


@pytest.fixture(scope="session")
def release():
    return Path(__file__).resolve().parents[1]
