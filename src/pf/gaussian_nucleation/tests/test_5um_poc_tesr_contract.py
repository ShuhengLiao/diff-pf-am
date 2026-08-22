"""Fail-fast contracts for Stage V2 5 um TESR inputs."""

from pathlib import Path

import numpy as np
import pytest

from src.pf.tasks import run_ss316l_roi_vgg_poc_5um as poc


def test_launch_contract_requires_code_root_reference(monkeypatch, tmp_path):
    missing_reference = tmp_path / "data/neper/ex2_full/raster.tesr"
    candidate = tmp_path / "ex2_full_5um/raster.tesr"
    candidate.parent.mkdir(parents=True)
    candidate.touch()
    monkeypatch.setattr(poc, "POC_REFERENCE_2UM_TESR", missing_reference)

    with pytest.raises(FileNotFoundError, match="repository root"):
        poc._validate_poc_launch_contract(candidate)


def test_launch_contract_resolves_existing_5um_tesr(monkeypatch, tmp_path):
    reference = tmp_path / "data/neper/ex2_full/raster.tesr"
    candidate = tmp_path / "data/neper/ex2_full_5um/raster.tesr"
    reference.parent.mkdir(parents=True)
    candidate.parent.mkdir(parents=True)
    reference.touch()
    candidate.touch()
    monkeypatch.setattr(poc, "POC_REFERENCE_2UM_TESR", reference)

    assert poc._validate_poc_launch_contract(candidate) == candidate.resolve()


def test_2um_cli_grid_reports_the_canonical_5um_input(monkeypatch):
    wrong_grid = (300, 100, 50)
    monkeypatch.setattr(
        poc,
        "parse_tesr",
        lambda _: (wrong_grid, np.empty(0, dtype=np.int32)),
    )

    with pytest.raises(RuntimeError, match="must not be passed as --tesr"):
        poc._direct_neper_fields(Path("data/neper/ex2_full/raster.tesr"))
