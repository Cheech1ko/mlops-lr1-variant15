"""Проверки схемы исходных данных."""

from __future__ import annotations

import pytest

from src.schema import collect_violations, validate_raw


def test_valid_frame_passes(raw_frame) -> None:
    assert len(validate_raw(raw_frame)) == len(raw_frame)
    assert collect_violations(raw_frame).empty


def test_time_in_hospital_out_of_range_is_rejected(raw_frame) -> None:
    raw_frame.loc[0, "time_in_hospital"] = 99
    with pytest.raises(ValueError, match="time_in_hospital"):
        validate_raw(raw_frame)


def test_unknown_target_label_is_rejected(raw_frame) -> None:
    raw_frame.loc[1, "readmitted"] = "MAYBE"
    with pytest.raises(ValueError, match="readmitted"):
        validate_raw(raw_frame)


def test_duplicate_encounter_is_rejected(raw_frame) -> None:
    raw_frame.loc[1, "encounter_id"] = raw_frame.loc[0, "encounter_id"]
    with pytest.raises(ValueError, match="encounter_id"):
        validate_raw(raw_frame)


def test_missing_required_column_is_rejected(raw_frame) -> None:
    with pytest.raises(ValueError, match="age"):
        validate_raw(raw_frame.drop(columns=["age"]))


def test_violation_table_points_to_each_bad_cell(raw_frame) -> None:
    raw_frame.loc[0, "time_in_hospital"] = 99
    raw_frame.loc[2, "number_inpatient"] = -7
    cases = collect_violations(raw_frame)
    found = set(zip(cases["column"], cases["index"], strict=True))
    assert found == {("time_in_hospital", 0), ("number_inpatient", 2)}
