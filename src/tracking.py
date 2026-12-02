"""Обёртка над MLflow: запуск, логирование параметров, модели и метрик.

Если переменная MLFLOW_TRACKING_URI не задана, все функции — no-op.
Это позволяет запускать пайплайн локально без MLflow.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

RUN_ID_FILE = Path("reports/run_id.txt")
MODEL_URI_FILE = Path("reports/model_uri.txt")


def enabled() -> bool:
    return bool(os.environ.get("MLFLOW_TRACKING_URI"))


def start_run(experiment: str, params: dict[str, Any]):
    """Открывает запуск, записывает параметры и сохраняет его идентификатор."""
    if not enabled():
        return None
    import mlflow

    mlflow.set_experiment(experiment)
    run = mlflow.start_run()
    mlflow.log_params(
        {k: v for k, v in params.items() if isinstance(v, (str, int, float, bool))}
    )
    RUN_ID_FILE.parent.mkdir(parents=True, exist_ok=True)
    RUN_ID_FILE.write_text(run.info.run_id, encoding="utf-8")
    return run


def log_metrics(metrics: dict[str, float]) -> None:
    """Дописывает метрики в запуск, открытый на этапе train."""
    if not enabled() or not RUN_ID_FILE.exists():
        return
    import mlflow

    run_id = RUN_ID_FILE.read_text(encoding="utf-8").strip()
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(metrics)


def log_model(model, features: list[str], example) -> None:
    """Сохраняет модель с сигнатурой, примером входа и явным окружением."""
    if not enabled():
        return
    import cloudpickle
    import mlflow
    import pandas
    import sklearn
    from mlflow.models import infer_signature

    signature = infer_signature(example, model.predict(example))
    requirements = [
        f"scikit-learn=={sklearn.__version__}",
        f"pandas=={pandas.__version__}",
        f"cloudpickle=={cloudpickle.__version__}",
    ]
    info = mlflow.sklearn.log_model(
        model,
        name="model",
        signature=signature,
        input_example=example.head(3),
        serialization_format="cloudpickle",
        pip_requirements=requirements,
    )
    MODEL_URI_FILE.parent.mkdir(parents=True, exist_ok=True)
    MODEL_URI_FILE.write_text(info.model_uri, encoding="utf-8")
