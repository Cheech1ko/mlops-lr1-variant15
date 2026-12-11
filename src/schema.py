"""Схема проверки исходных данных Diabetes 130-US Hospitals (pandera).

Проверка стоит в самом начале этапа prepare: ошибки в данных дешевле ловить на
входе, чем в метрике на выходе. Режим ``lazy=True`` собирает все нарушения сразу,
а не останавливается на первом.
"""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema

AGE_BINS = [f"[{start}-{start + 10})" for start in range(0, 100, 10)]
READMITTED = ["<30", ">30", "NO"]
RACES = ["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other", "?"]
GENDERS = ["Female", "Male", "Unknown/Invalid"]

VIOLATION_COLUMNS = [
    "schema_context",
    "column",
    "check",
    "check_number",
    "failure_case",
    "index",
]


def _count(low: int, high: int) -> Column:
    """Целочисленный счётчик без пропусков в диапазоне [low, high]."""
    return Column(int, Check.in_range(low, high), nullable=False)


RAW_SCHEMA = DataFrameSchema(
    {
        "encounter_id": Column(int, unique=True, nullable=False),
        "patient_nbr": Column(int, nullable=False),
        "race": Column(str, Check.isin(RACES), nullable=True),
        "gender": Column(str, Check.isin(GENDERS), nullable=False),
        "age": Column(str, Check.isin(AGE_BINS), nullable=False),
        "admission_type_id": _count(1, 8),
        "discharge_disposition_id": _count(1, 30),
        "admission_source_id": _count(1, 30),
        "time_in_hospital": _count(1, 14),
        "num_lab_procedures": _count(0, 200),
        "num_procedures": _count(0, 10),
        "num_medications": _count(0, 100),
        "number_outpatient": _count(0, 100),
        "number_emergency": _count(0, 100),
        "number_inpatient": _count(0, 50),
        "number_diagnoses": _count(1, 20),
        "change": Column(str, Check.isin(["No", "Ch"]), nullable=False),
        "diabetesMed": Column(str, Check.isin(["Yes", "No"]), nullable=False),
        "readmitted": Column(str, Check.isin(READMITTED), nullable=False),
    },
    strict=False,  # остальные колонки (лекарства, диагнозы) допустимы
    coerce=False,
    name="raw_diabetes",
)


def collect_violations(frame: pd.DataFrame) -> pd.DataFrame:
    """Возвращает таблицу всех нарушений схемы (пустую, если данные корректны)."""
    try:
        RAW_SCHEMA.validate(frame, lazy=True)
    except pa.errors.SchemaErrors as exc:
        return exc.failure_cases
    return pd.DataFrame(columns=VIOLATION_COLUMNS)


def validate_raw(frame: pd.DataFrame) -> pd.DataFrame:
    """Проверяет таблицу целиком; при нарушениях пайплайн останавливается."""
    try:
        return RAW_SCHEMA.validate(frame, lazy=True)
    except pa.errors.SchemaErrors as exc:
        cases = exc.failure_cases
        preview = cases.head(20).to_string(index=False)
        raise ValueError(
            f"схема исходных данных не пройдена, нарушений: {len(cases)}\n{preview}"
        ) from exc
