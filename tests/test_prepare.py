"""Проверки подготовки данных: возраст и разбиение на train/test."""

from __future__ import annotations

import pytest

from src.prepare import check, parse_age, split


def test_parse_age_returns_interval_middle() -> None:
    assert parse_age("[50-60)") == 55.0
    assert parse_age("[0-10)") == 5.0


def test_split_by_age_respects_threshold_without_overlap(raw_frame) -> None:
    train, test = split(raw_frame, age_threshold=60, by_age=True, seed=42)
    assert len(train) + len(test) == len(raw_frame)
    assert set(train["encounter_id"]).isdisjoint(test["encounter_id"])
    assert train["age"].map(parse_age).max() <= 60
    assert test["age"].map(parse_age).min() > 60


def test_split_boundary_goes_to_the_right_side(raw_frame) -> None:
    train, test = split(raw_frame, age_threshold=60, by_age=True, seed=42)
    assert "[50-60)" in set(train["age"])
    assert "[60-70)" in set(test["age"])
    assert "[60-70)" not in set(train["age"])


def test_random_split_is_reproducible(raw_frame) -> None:
    first, _ = split(raw_frame, age_threshold=60, by_age=False, seed=7)
    again, _ = split(raw_frame, age_threshold=60, by_age=False, seed=7)
    assert first["encounter_id"].tolist() == again["encounter_id"].tolist()


def test_check_rejects_broken_data_before_processing(raw_frame) -> None:
    raw_frame.loc[0, "gender"] = "Robot"
    with pytest.raises(ValueError, match="gender"):
        check(raw_frame, target="readmitted")
