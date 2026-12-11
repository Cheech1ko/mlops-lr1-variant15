"""Общие фикстуры: небольшая корректная выборка и обученные на ней артефакты."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from src.featurize import build_preprocessor
from src.schema import AGE_BINS, READMITTED

DROP = ["encounter_id", "patient_nbr", "weight", "payer_code"]
TARGET = "readmitted"


def make_raw_frame(n: int = 40) -> pd.DataFrame:
    """Таблица в формате исходных данных, проходящая схему."""
    rng = np.random.default_rng(0)
    races = ["Caucasian", "AfricanAmerican", "Hispanic", "?"]
    return pd.DataFrame(
        {
            "encounter_id": np.arange(1000, 1000 + n),
            "patient_nbr": np.arange(1, n + 1),
            "race": rng.choice(races, n).tolist(),
            "gender": rng.choice(["Female", "Male"], n).tolist(),
            "age": [AGE_BINS[i % len(AGE_BINS)] for i in range(n)],
            "weight": ["?"] * n,
            "payer_code": ["?"] * n,
            "admission_type_id": rng.integers(1, 5, n),
            "discharge_disposition_id": rng.integers(1, 10, n),
            "admission_source_id": rng.integers(1, 8, n),
            "time_in_hospital": rng.integers(1, 15, n),
            "num_lab_procedures": rng.integers(1, 100, n),
            "num_procedures": rng.integers(0, 6, n),
            "num_medications": rng.integers(1, 40, n),
            "number_outpatient": rng.integers(0, 5, n),
            "number_emergency": rng.integers(0, 5, n),
            "number_inpatient": rng.integers(0, 5, n),
            "number_diagnoses": rng.integers(1, 10, n),
            "insulin": rng.choice(["No", "Steady", "Up", "Down"], n).tolist(),
            "change": rng.choice(["No", "Ch"], n).tolist(),
            "diabetesMed": rng.choice(["Yes", "No"], n).tolist(),
            TARGET: [READMITTED[i % 3] for i in range(n)],
        }
    )


@pytest.fixture
def raw_frame() -> pd.DataFrame:
    return make_raw_frame()


@pytest.fixture
def record() -> dict:
    """Один запрос к API: обязательные поля плюс пара необязательных."""
    return {
        "race": "Caucasian",
        "gender": "Female",
        "age": "[70-80)",
        "admission_type_id": 1,
        "discharge_disposition_id": 1,
        "admission_source_id": 7,
        "time_in_hospital": 5,
        "num_lab_procedures": 40,
        "num_procedures": 1,
        "num_medications": 15,
        "number_outpatient": 0,
        "number_emergency": 0,
        "number_inpatient": 1,
        "number_diagnoses": 8,
        "insulin": "Steady",
        "change": "Ch",
        "diabetesMed": "Yes",
    }


@pytest.fixture
def fitted(raw_frame):
    """(модель, признаки, препроцессор), обученные на маленькой выборке."""
    preprocessor, _, _ = build_preprocessor(
        raw_frame,
        target=TARGET,
        drop=DROP,
        numeric_imputer_strategy="median",
        categorical_imputer_strategy="most_frequent",
        onehot_handle_unknown="ignore",
        onehot_min_frequency=1,
    )
    matrix = preprocessor.fit_transform(raw_frame)
    features = list(preprocessor.get_feature_names_out())
    built = pd.DataFrame(matrix, columns=features)
    model = DecisionTreeClassifier(max_depth=3, random_state=0)
    model.fit(built, raw_frame[TARGET])
    return model, features, preprocessor
