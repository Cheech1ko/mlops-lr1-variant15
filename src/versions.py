"""Версии модели в реестре MLflow.

Реестр хранит только саму модель. Но признаки новой порции строит препроцессор
(импутеры и one-hot), обученный вместе с ней, а у версий, обученных на разных
данных, наборы признаков различаются. Поэтому при регистрации препроцессор
прикладывается к запуску артефактом и достаётся вместе с версией.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import joblib

from src.utils import get_logger

log = get_logger("versions")

MODEL_FILE = Path("models/model.joblib")
PREPROCESSOR_FILE = Path("models/preprocessor.joblib")
ARTIFACT_DIR = "preprocessor"


@dataclass
class Loaded:
    """Модель, порядок её признаков и препроцессор одной версии."""

    model: object
    features: list[str]
    preprocessor: object
    version: str | None
    source: str


def get_alias(model_name: str, alias: str):
    """Версия модели с данным алиасом или None, если алиаса нет."""
    from mlflow.exceptions import MlflowException
    from mlflow.tracking import MlflowClient

    try:
        return MlflowClient().get_model_version_by_alias(model_name, alias)
    except MlflowException:
        return None


def load_preprocessor(run_id: str, strict: bool = False):
    """Препроцессор из артефактов запуска; без strict допустим локальный файл."""
    import mlflow

    try:
        with tempfile.TemporaryDirectory() as tmp:
            path = mlflow.artifacts.download_artifacts(
                run_id=run_id,
                artifact_path=f"{ARTIFACT_DIR}/{PREPROCESSOR_FILE.name}",
                dst_path=tmp,
            )
            return joblib.load(path)
    except Exception as exc:
        if strict:
            raise
        log.warning(
            "у запуска %s нет препроцессора (%s), беру локальный файл",
            run_id,
            type(exc).__name__,
        )
        return joblib.load(PREPROCESSOR_FILE)


def load_version(model_name: str, mv, strict: bool = False) -> Loaded:
    import mlflow

    model = mlflow.sklearn.load_model(f"models:/{model_name}/{mv.version}")
    return Loaded(
        model=model,
        features=list(model.feature_names_in_),
        preprocessor=load_preprocessor(mv.run_id, strict),
        version=str(mv.version),
        source=f"реестр, версия {mv.version}",
    )


def load_alias(model_name: str, alias: str, strict: bool = False) -> Loaded:
    mv = get_alias(model_name, alias)
    if mv is None:
        raise LookupError(f"у модели {model_name} нет алиаса {alias}")
    loaded = load_version(model_name, mv, strict)
    loaded.source = f"реестр, алиас {alias} (версия {mv.version})"
    return loaded


def load_local() -> Loaded:
    bundle = joblib.load(MODEL_FILE)
    return Loaded(
        model=bundle["model"],
        features=list(bundle["features"]),
        preprocessor=joblib.load(PREPROCESSOR_FILE),
        version=None,
        source=str(MODEL_FILE),
    )
