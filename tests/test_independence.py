import ast
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


def test_imports_have_no_workstation_or_old_repository_paths(release):
    for path in (release / "src/diffpf").rglob("*.py"):
        source = path.read_text()
        assert "sys.path" not in source
        assert "/home/" not in source and "/Users/" not in source
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith(("src.", "reference."))
            if isinstance(node, ast.Import):
                assert not any(a.name.startswith(("src.", "reference.")) for a in node.names)
    assert not any(p.is_symlink() for tree in ("src", "data", "tests")
                   for p in (release / tree).rglob("*"))


@pytest.mark.parametrize("module", ["thermal_calibration.run", "phasefield_calibration.run",
    "power_design.run_recover", "power_design.run_sandwich"])
def test_entry_import_and_help_outside_checkout(module, tmp_path):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    code = (f"import sys,importlib;importlib.import_module('diffpf.tasks.{module}');"
            "assert not any(k in sys.modules for k in ('torch','jax','petsc4py'))")
    subprocess.run([sys.executable, "-I", "-c", code], cwd=tmp_path, env=env, check=True)
    result = subprocess.run([sys.executable, "-I", "-m", f"diffpf.tasks.{module}", "--help"],
                            cwd=tmp_path, env=env, check=True, capture_output=True, text=True)
    assert "--max-updates" in result.stdout and "--case" not in result.stdout


def test_frozen_input_checksums(release):
    from diffpf.common.io import verify_inputs
    for task in ("ambench/thermal", "ambench/phasefield", "design"):
        verify_inputs(release / "data" / task)


def test_bspline_preserves_constant_power():
    from diffpf.common.control import _build_basis, power_from_q
    basis = _build_basis(100)[2].astype(np.float32)
    np.testing.assert_allclose(power_from_q(basis, np.full(100, .1875, np.float32)),
                               150., rtol=0., atol=1e-4)  # Original paper controller tolerance, W.


def test_restart_preserves_arrays_and_checks_settings(tmp_path):
    from diffpf.common.io import save_npz
    from diffpf.common.optimization import read_restart
    point = np.array([.33333334,.6], np.float32)
    path = tmp_path / "state.npz"
    save_npz(path, schema_version=np.int32(1), q=point, gradient=-point,
             experiment_json=np.array('{"name":"test"}'), normalization=np.float64(31.656791687))
    restored = read_restart(path, dict(name="test"))
    np.testing.assert_array_equal(restored["q"], point)
    assert restored["normalization"].dtype == np.float64
    with pytest.raises(ValueError, match="settings differ"):
        read_restart(path, dict(name="changed"))


def test_restart_uses_production_gradient_norm(release):
    from diffpf.common.optimization import check_replayed_gradient
    # Cancellation can leave tiny components, so componentwise relative error
    # is not the gradient criterion used in the original material VJP checks.
    expected = np.array([1., 1e-8], np.float32)
    check_replayed_gradient(np.array([1., 1e-6], np.float32), expected)
    with pytest.raises(ValueError, match="L2 tolerance"):
        check_replayed_gradient(np.array([1.01, 1e-8], np.float32), expected)
    with pytest.raises(ValueError, match="L2 tolerance"):
        check_replayed_gradient(np.array([1e-6, 0.], np.float32), np.zeros(2, np.float32))
