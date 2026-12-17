"""Сравнение кандидата и действующей модели на фиксированной отложенной выборке.

    python -m src.compare

Метрика из ``evaluate`` у разных версий считается на разных тестовых выборках
(окно обучения менялось), поэтому её сравнивать нельзя. Здесь обе версии
оценены на одной выборке: пациенты старше ``holdout.min_age``, которых не видела
ни одна версия. Алиас champion переставляется только если кандидат лучше.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score

from src import versions
from src.predict import build_features
from src.stream import select_age_range
from src.utils import ensure_parent, get_logger, load_params

log = get_logger("compare")

REPORT = Path("reports/compare.json")


def should_promote(
    champion: float | None, challenger: float, min_gain: float = 0.0
) -> bool:
    """Кандидат продвигается, если действующей модели нет или он лучше на min_gain."""
    return champion is None or challenger > champion + min_gain


def gate_value(absolute: float, champion_recall: float | None) -> float:
    """Порог ``evaluate`` на время переобучения.

    Абсолютный порог (0.40) задан для тестовой выборки старше 60 лет. Окно
    обучения расширяется, тестовая выборка становится старше и объективно сложнее,
    и тот же порог перестаёт быть достижимым даже для действующей модели. Поэтому
    порог не выше результата действующей модели на этой же выборке (с округлением
    вниз): кандидат хуже champion дальше не проходит. Если champion на новой
    выборке выше абсолютного порога, остаётся абсолютный.
    """
    if champion_recall is None:
        return absolute
    return min(absolute, math.floor(champion_recall * 1000) / 1000)


def score(loaded: versions.Loaded, holdout: pd.DataFrame, target: str) -> dict:
    """Метрики версии на отложенной выборке (признаки строит её же препроцессор)."""
    built = build_features(
        holdout.drop(columns=[target]), loaded.preprocessor, loaded.features
    )
    pred = loaded.model.predict(built)
    true = holdout[target]
    return {
        "recall_macro": round(float(recall_score(true, pred, average="macro")), 4),
        "f1_macro": round(float(f1_score(true, pred, average="macro")), 4),
        "accuracy": round(float(accuracy_score(true, pred)), 4),
    }


def check_no_leak(mv, holdout_min_age: float) -> None:
    """Версия не должна была обучаться на возрастах, входящих в отложенную выборку."""
    from mlflow.tracking import MlflowClient

    tags = MlflowClient().get_run(mv.run_id).data.tags
    trained = tags.get("train_age_threshold")
    if trained is None:
        log.warning("у версии %s нет тега train_age_threshold", mv.version)
    elif float(trained) > holdout_min_age:
        raise ValueError(
            f"версия {mv.version} обучалась до {trained} лет: видела отложенную выборку"
        )


def write_github_output(promoted: bool, version: str) -> None:
    """Результат для следующих шагов рабочего процесса GitHub Actions."""
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(f"promoted={str(promoted).lower()}\n")
            handle.write(f"version={version}\n")


def print_gate(params: dict) -> None:
    """Печатает порог evaluate для нового окна (только число, остальное - в stderr)."""
    name = params["mlflow"]["model_name"]
    target = params["data"]["target"]
    metric = params["mlflow"]["primary_metric"]
    absolute = float(
        params["retrain"].get("absolute_min_recall", params["evaluate"]["min_recall"])
    )
    champion = versions.get_alias(name, "champion")
    recall = None
    if champion is not None:
        holdout = select_age_range(
            pd.read_csv(params["data"]["raw"]), float(params["holdout"]["min_age"])
        )
        loaded = versions.load_version(name, champion, strict=True)
        recall = score(loaded, holdout, target)[metric]
        log.info(
            "champion v%s на отложенной выборке: %s = %s",
            champion.version,
            metric,
            recall,
        )
    print(f"{gate_value(absolute, recall):g}")


def main() -> None:
    from mlflow.tracking import MlflowClient

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--floor", action="store_true", help="только напечатать порог для evaluate"
    )
    args = parser.parse_args()

    params = load_params()
    if args.floor:
        print_gate(params)
        return
    name = params["mlflow"]["model_name"]
    metric = params["mlflow"]["primary_metric"]
    target = params["data"]["target"]
    min_age = float(params["holdout"]["min_age"])
    min_gain = float(params["retrain"]["min_gain"])

    challenger = versions.get_alias(name, "challenger")
    champion = versions.get_alias(name, "champion")
    if challenger is None:
        raise SystemExit("в реестре нет кандидата (алиас challenger)")

    holdout = select_age_range(pd.read_csv(params["data"]["raw"]), min_age)
    log.info("отложенная выборка: возраст > %g, %d строк", min_age, len(holdout))
    check_no_leak(challenger, min_age)

    client = MlflowClient()
    report: dict = {"holdout_rows": len(holdout), "metric": metric}
    same = champion is not None and champion.version == challenger.version
    scores = {}
    for role, mv in (("champion", champion), ("challenger", challenger)):
        if mv is None or (role == "champion" and same):
            continue
        loaded = versions.load_version(name, mv, strict=True)
        scores[role] = score(loaded, holdout, target)
        client.set_model_version_tag(
            name, mv.version, f"holdout_{metric}", str(scores[role][metric])
        )
        report[role] = {"version": mv.version, **scores[role]}
        log.info("%s v%s: %s", role, mv.version, scores[role])

    if same:
        promoted = False
        log.info("кандидат и champion - одна и та же версия %s", challenger.version)
    else:
        champ_value = scores["champion"][metric] if "champion" in scores else None
        promoted = should_promote(champ_value, scores["challenger"][metric], min_gain)
        if promoted:
            client.set_registered_model_alias(name, "champion", challenger.version)
        log.info(
            "%s: challenger v%s = %s, champion %s -> %s",
            metric,
            challenger.version,
            scores["challenger"][metric],
            f"v{champion.version} = {champ_value}" if champion else "нет",
            "продвигаем" if promoted else "оставляем прежнего",
        )
    report["promoted"] = promoted
    ensure_parent(REPORT).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_github_output(promoted, str(challenger.version))


if __name__ == "__main__":
    main()
