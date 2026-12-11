"""Проверки подготовки признаков."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.featurize import build_preprocessor

TARGET = "readmitted"
DROP = ["encounter_id", "patient_nbr", "weight", "payer_code"]


def make(frame, min_frequency: int = 1):
    return build_preprocessor(
        frame,
        target=TARGET,
        drop=DROP,
        numeric_imputer_strategy="median",
        categorical_imputer_strategy="most_frequent",
        onehot_handle_unknown="ignore",
        onehot_min_frequency=min_frequency,
    )


def test_identifiers_and_target_are_not_features(raw_frame) -> None:
    _, numeric, categorical = make(raw_frame)
    used = set(numeric) | set(categorical)
    assert used.isdisjoint(DROP)
    assert TARGET not in used


def test_output_has_no_missing_values(raw_frame) -> None:
    raw_frame.loc[0, "time_in_hospital"] = np.nan
    raw_frame.loc[1, "race"] = np.nan
    preprocessor, _, _ = make(raw_frame)
    matrix = preprocessor.fit_transform(raw_frame)
    assert not np.isnan(matrix).any()


def test_unknown_category_is_ignored(raw_frame) -> None:
    preprocessor, _, _ = make(raw_frame)
    preprocessor.fit(raw_frame)
    new = raw_frame.head(2).copy()
    new["insulin"] = "Brand-new"
    result = pd.DataFrame(preprocessor.transform(new))
    assert result.shape[0] == 2
    assert not result.isna().any().any()
