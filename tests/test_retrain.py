"""Окно обучения: правка params.yaml и защита отложенной выборки."""

from __future__ import annotations

import pytest

from src.retrain import check_window, set_age_threshold

PARAMS = "data:\n  target: readmitted\n  age_threshold: 60\n  test_size: 0.2\n"


def test_threshold_is_replaced_and_other_lines_stay() -> None:
    new = set_age_threshold(PARAMS, 80)
    assert "age_threshold: 80\n" in new
    assert new.replace("80", "60") == PARAMS


def test_params_without_threshold_are_rejected() -> None:
    with pytest.raises(ValueError, match="age_threshold"):
        set_age_threshold("data:\n  target: readmitted\n", 80)


def test_window_cannot_shrink() -> None:
    with pytest.raises(ValueError, match="сужать"):
        check_window(new=50, current=60, holdout_min_age=80)


def test_window_cannot_swallow_the_holdout() -> None:
    with pytest.raises(ValueError, match="отложенную"):
        check_window(new=90, current=60, holdout_min_age=80)
    check_window(new=80, current=60, holdout_min_age=80)
