"""Прикладывает препроцессор к запуску MLflow (чтобы версия модели была полной).

    python -m src.attach                      # запуск из reports/run_id.txt
    python -m src.attach --alias champion     # запуск, давший действующую модель

Второй вариант нужен один раз: для версий, зарегистрированных до ЛР4. Он верен
только тогда, когда локальный препроцессор получен тем же пайплайном, что и версия.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.utils import get_logger, load_params
from src.versions import ARTIFACT_DIR, PREPROCESSOR_FILE, get_alias

log = get_logger("attach")

RUN_ID_FILE = Path("reports/run_id.txt")


def attach(run_id: str, path: Path, tags: dict[str, str]) -> None:
    import mlflow

    with mlflow.start_run(run_id=run_id):
        mlflow.log_artifact(str(path), artifact_path=ARTIFACT_DIR)
        mlflow.set_tags(tags)


def main() -> None:
    params = load_params()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--alias", default=None, help="алиас модели в реестре")
    parser.add_argument("--file", type=Path, default=PREPROCESSOR_FILE)
    args = parser.parse_args()

    if args.alias:
        mv = get_alias(params["mlflow"]["model_name"], args.alias)
        if mv is None:
            raise SystemExit(f"в реестре нет алиаса {args.alias}")
        run_id = mv.run_id
    elif args.run_id:
        run_id = args.run_id
    else:
        run_id = RUN_ID_FILE.read_text(encoding="utf-8").strip()

    tags = {"train_age_threshold": str(params["data"]["age_threshold"])}
    attach(run_id, args.file, tags)
    log.info("запуск %s: приложен %s, теги %s", run_id, args.file.name, tags)


if __name__ == "__main__":
    main()
