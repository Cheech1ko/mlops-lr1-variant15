"""Пакетное предсказание для новой порции данных.

    python -m src.predict --input data/stream/age_60_80.csv --from-registry champion
    python -m src.predict --input data/raw/diabetic_data.csv --output out.csv

Источник модели: локальный файл models/model.joblib (по умолчанию) или версия
из реестра MLflow по алиасу. Признаки строятся препроцессором, который обучался
вместе с моделью, то есть тем же кодом, что и в пайплайне, а результат
приводится к списку колонок, на которых модель обучалась.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src import versions
from src.utils import ensure_parent, get_logger, load_params
from src.versions import MODEL_FILE, PREPROCESSOR_FILE  # noqa: F401

log = get_logger("predict")

ID_COLUMNS = ["encounter_id", "patient_nbr"]


def load_local() -> tuple:
    """Модель, порядок её признаков и препроцессор из локальных файлов."""
    loaded = versions.load_local()
    return loaded.model, loaded.features, loaded.preprocessor


def load_from_registry(model_name: str, alias: str) -> tuple:
    """Версия модели по алиасу вместе с её препроцессором."""
    loaded = versions.load_alias(model_name, alias)
    return loaded.model, loaded.features, loaded.preprocessor


def build_features(
    frame: pd.DataFrame, preprocessor, features: list[str]
) -> pd.DataFrame:
    """Исходные колонки -> признаки модели в том порядке, на котором она училась.

    Недостающие исходные колонки становятся пустыми и заполняются импутером,
    лишние игнорируются. Недостающий выходной признак получает значение 0.
    """
    expected = list(preprocessor.feature_names_in_)
    aligned = frame.reindex(columns=expected)
    missing = [name for name in expected if name not in frame.columns]
    aligned[missing] = aligned[missing].astype(object)

    transformed = preprocessor.transform(aligned)
    built = pd.DataFrame(
        transformed,
        columns=list(preprocessor.get_feature_names_out()),
        index=frame.index,
    )
    return built.reindex(columns=features, fill_value=0.0)


def predict_frame(
    frame: pd.DataFrame, model, preprocessor, features: list[str]
) -> list[str]:
    """Предсказанные классы для каждой строки таблицы."""
    built = build_features(frame, preprocessor, features)
    return [str(label) for label in model.predict(built)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/predictions.csv"))
    parser.add_argument("--from-registry", default=None, metavar="ALIAS")
    args = parser.parse_args()

    params = load_params()
    target = params["data"]["target"]

    if args.from_registry:
        loaded = versions.load_alias(params["mlflow"]["model_name"], args.from_registry)
    else:
        loaded = versions.load_local()

    frame = pd.read_csv(args.input)
    features_frame = frame.drop(columns=[target], errors="ignore")
    labels = predict_frame(
        features_frame, loaded.model, loaded.preprocessor, loaded.features
    )

    result = frame[[c for c in ID_COLUMNS if c in frame.columns]].copy()
    result["prediction"] = labels
    result.to_csv(ensure_parent(args.output), index=False)
    log.info(
        "модель: %s; предсказано %d строк -> %s",
        loaded.source,
        len(result),
        args.output,
    )


if __name__ == "__main__":
    main()
