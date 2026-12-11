"""Пакетное предсказание для новой порции данных.

    python -m src.predict --input data/raw/diabetic_data.csv \\
        --output reports/predictions.csv
    python -m src.predict --input ... --output ... --from-registry champion

Источник модели: локальный файл models/model.joblib (по умолчанию) или версия
из реестра MLflow по алиасу. Признаки строятся сохранённым препроцессором, то
есть тем же кодом, что и в пайплайне.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.utils import ensure_parent, get_logger, load_params

log = get_logger("predict")

MODEL_FILE = Path("models/model.joblib")
PREPROCESSOR_FILE = Path("models/preprocessor.joblib")


def load_local() -> tuple:
    """Модель, порядок её признаков и препроцессор из локальных файлов."""
    bundle = joblib.load(MODEL_FILE)
    preprocessor = joblib.load(PREPROCESSOR_FILE)
    return bundle["model"], list(bundle["features"]), preprocessor


def load_from_registry(model_name: str, alias: str) -> tuple:
    """Модель из реестра MLflow по алиасу; препроцессор берётся локальный."""
    import mlflow

    model = mlflow.sklearn.load_model(f"models:/{model_name}@{alias}")
    preprocessor = joblib.load(PREPROCESSOR_FILE)
    return model, list(model.feature_names_in_), preprocessor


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
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--from-registry", default=None, metavar="ALIAS")
    args = parser.parse_args()

    params = load_params()
    target = params["data"]["target"]

    if args.from_registry:
        model, features, preprocessor = load_from_registry(
            params["mlflow"]["model_name"], args.from_registry
        )
    else:
        model, features, preprocessor = load_local()

    frame = pd.read_csv(args.input).drop(columns=[target], errors="ignore")
    result = frame.copy()
    result["prediction"] = predict_frame(frame, model, preprocessor, features)
    result.to_csv(ensure_parent(args.output), index=False)
    log.info("предсказано %d строк -> %s", len(result), args.output)


if __name__ == "__main__":
    main()
