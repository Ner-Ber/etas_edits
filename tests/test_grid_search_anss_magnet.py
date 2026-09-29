"""Unit tests for the ANSS MAGNET hyperparameter grid."""

from __future__ import annotations

import pathlib

import pytest

import grid_search_anss_magnet as grid

pytestmark = pytest.mark.unit

_GIN = """
train_start_time = -2556057600
validation_start_time = 414070173
test_start_time = 1185926400
test_end_time = 1535673600
CatalogDomain.user_magnitude_threshold = 3.95
train_and_evaluate_magnitude_prediction_model.pdf_support_stretch = 4.25
train_and_evaluate_magnitude_prediction_model.learning_rate = 1e-4
train_and_evaluate_magnitude_prediction_model.batch_size = 256
train_and_evaluate_magnitude_prediction_model.epochs = 150
"""


def test_grid_covers_current_fine_hyperparameters() -> None:
    cells = grid.grid_cells()
    assert len(cells) == 16
    assert (1e-4, 256) in cells
    assert cells[0] == (1e-5, 64)
    assert grid.cell_name(1e-4, 256) == "lr_1e-04_bs_256"


def test_locked_support_matches_reference(tmp_path: pathlib.Path) -> None:
    reference = tmp_path / "reference.gin"
    candidate = tmp_path / "candidate.gin"
    reference.write_text(_GIN, encoding="utf-8")
    candidate.write_text(_GIN.replace("1e-4", "3e-4").replace("256", "64"), encoding="utf-8")
    locked = grid.assert_same_support(candidate, reference)
    assert locked["train_start_time"] == pytest.approx(-2556057600)
    assert locked["validation_start_time"] == pytest.approx(414070173)
    assert locked["test_start_time"] == pytest.approx(1185926400)
    assert locked["test_end_time"] == pytest.approx(1535673600)
    assert locked["CatalogDomain.user_magnitude_threshold"] == pytest.approx(3.95)
    assert locked[
        "train_and_evaluate_magnitude_prediction_model.pdf_support_stretch"
    ] == pytest.approx(4.25)


def test_locked_support_rejects_stretch_or_split_drift(tmp_path: pathlib.Path) -> None:
    reference = tmp_path / "reference.gin"
    drifted = tmp_path / "drifted.gin"
    reference.write_text(_GIN, encoding="utf-8")
    drifted.write_text(_GIN.replace("4.25", "9"), encoding="utf-8")
    with pytest.raises(ValueError, match="pdf_support_stretch"):
        grid.assert_same_support(drifted, reference)
