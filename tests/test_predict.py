"""Проверки модуля предсказания."""

from __future__ import annotations

import pandas as pd

from src.predict import build_features, predict_frame


def test_columns_match_model_order(fitted, raw_frame) -> None:
    _, features, preprocessor = fitted
    built = build_features(raw_frame, preprocessor, list(reversed(features)))
    assert list(built.columns) == list(reversed(features))
    built = build_features(raw_frame, preprocessor, features)
    assert list(built.columns) == features


def test_missing_feature_becomes_zero_column(fitted, raw_frame) -> None:
    _, features, preprocessor = fitted
    extra = [*features, "feature_from_the_future"]
    built = build_features(raw_frame, preprocessor, extra)
    assert (built["feature_from_the_future"] == 0.0).all()


def test_missing_input_column_does_not_break_prediction(fitted, raw_frame) -> None:
    model, features, preprocessor = fitted
    partial = raw_frame.drop(columns=["insulin", "race"]).head(3)
    labels = predict_frame(partial, model, preprocessor, features)
    assert len(labels) == 3


def test_predictions_are_known_classes(fitted, raw_frame) -> None:
    model, features, preprocessor = fitted
    labels = predict_frame(raw_frame, model, preprocessor, features)
    assert len(labels) == len(raw_frame)
    assert set(labels) <= {"<30", ">30", "NO"}
    assert isinstance(raw_frame, pd.DataFrame)
