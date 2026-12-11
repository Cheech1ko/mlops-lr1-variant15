"""HTTP-интерфейс к модели: минимальный сервис на FastAPI.

Запуск локально или в Colab:  uvicorn src.api:app --port 8000
В лабораторной работе сервис не разворачивается в интернете: его поведение
проверяется тестами через TestClient, которому отдельный сервер не нужен.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.predict import MODEL_FILE, build_features, load_local

app = FastAPI(title="Diabetes 130-US — прогноз повторной госпитализации", version="1.0")

AgeBin = Literal[
    "[0-10)",
    "[10-20)",
    "[20-30)",
    "[30-40)",
    "[40-50)",
    "[50-60)",
    "[60-70)",
    "[70-80)",
    "[80-90)",
    "[90-100)",
]
Race = Literal["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other", "?"]
Gender = Literal["Female", "Male", "Unknown/Invalid"]


class Observation(BaseModel):
    """Один пациент в том виде, в каком приходят исходные данные.

    Основные поля обязательны и проверяются по диапазонам. Остальные колонки
    набора (лекарства, change, diabetesMed и т. д.) можно передавать как есть.
    """

    model_config = ConfigDict(extra="allow")

    race: Race | None = None
    gender: Gender
    age: AgeBin
    admission_type_id: int = Field(ge=1, le=8)
    discharge_disposition_id: int = Field(ge=1, le=30)
    admission_source_id: int = Field(ge=1, le=30)
    time_in_hospital: int = Field(ge=1, le=14)
    num_lab_procedures: int = Field(ge=0, le=200)
    num_procedures: int = Field(ge=0, le=10)
    num_medications: int = Field(ge=0, le=100)
    number_outpatient: int = Field(ge=0, le=100)
    number_emergency: int = Field(ge=0, le=100)
    number_inpatient: int = Field(ge=0, le=50)
    number_diagnoses: int = Field(ge=1, le=20)


class PredictRequest(BaseModel):
    records: list[Observation] = Field(min_length=1)


class PredictResponse(BaseModel):
    predictions: list[str]
    model_version: str


@lru_cache(maxsize=1)
def get_artifacts() -> tuple:
    """Модель, порядок признаков и препроцессор; загружаются один раз."""
    return load_local()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    try:
        model, features, preprocessor = get_artifacts()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="модель не найдена") from exc

    frame = pd.DataFrame([record.model_dump() for record in request.records])
    built = build_features(frame, preprocessor, features)
    labels = model.predict(built)
    return PredictResponse(
        predictions=[str(label) for label in labels],
        model_version=str(MODEL_FILE),
    )
