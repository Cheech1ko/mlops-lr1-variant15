"""Порция «новых» данных: выбор по возрасту."""

from __future__ import annotations

from src.prepare import parse_age, split
from src.stream import select_age_range


def test_stream_takes_only_requested_age_groups(raw_frame) -> None:
    part = select_age_range(raw_frame, 60, 80)
    assert set(part["age"]) == {"[60-70)", "[70-80)"}


def test_open_ended_range_takes_all_older_groups(raw_frame) -> None:
    part = select_age_range(raw_frame, 80)
    assert set(part["age"]) == {"[80-90)", "[90-100)"}


def test_stream_does_not_overlap_with_training_window(raw_frame) -> None:
    train, _ = split(raw_frame, age_threshold=60, by_age=True, seed=42)
    stream = select_age_range(raw_frame, 60, 80)
    assert set(train["encounter_id"]).isdisjoint(stream["encounter_id"])
    assert train["age"].map(parse_age).max() <= 60 < stream["age"].map(parse_age).min()


def test_groups_are_not_lost_between_windows(raw_frame) -> None:
    """Обучение, поток и отложенная выборка вместе дают всю таблицу."""
    train, _ = split(raw_frame, age_threshold=60, by_age=True, seed=42)
    stream = select_age_range(raw_frame, 60, 80)
    holdout = select_age_range(raw_frame, 80)
    assert len(train) + len(stream) + len(holdout) == len(raw_frame)
