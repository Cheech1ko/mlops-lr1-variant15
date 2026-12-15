"""Мониторинг: дрейф признаков и качество модели на новой порции данных.

    python -m src.monitor --current data/stream/age_60_80.csv --from-registry champion

Отчёты Evidently сохраняются в reports/drift.html (признаки) и
reports/target_drift.html (целевая переменная), их публикует GitHub Pages.
Сводка - в reports/drift.json: по ней рабочий процесс решает, заводить ли Issue.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score

from src import versions
from src.predict import build_features
from src.utils import ensure_parent, get_logger, load_params

log = get_logger("monitor")

REFERENCE = Path("data/features/train.csv")
HTML_OUT = Path("reports/drift.html")
TARGET_HTML_OUT = Path("reports/target_drift.html")
JSON_OUT = Path("reports/drift.json")

_VALUE_DRIFT = re.compile(
    r"^ValueDrift\(column=(?P<col>.*?),method=(?P<method>.*?),"
    r"threshold=(?P<thr>[0-9.eE+-]+)\)$"
)


def parse_value_drift(name: str, value: float) -> tuple[str, float, bool] | None:
    """Имя метрики Evidently -> (колонка, значение, дрейф ли)."""
    match = _VALUE_DRIFT.match(name)
    if match is None:
        return None
    threshold = float(match["thr"])
    # у p-value дрейф при малом значении, у расстояний - при большом
    drifted = value < threshold if "p_value" in match["method"] else value >= threshold
    return match["col"], float(value), bool(drifted)


def sample(frame: pd.DataFrame, max_rows: int, seed: int) -> pd.DataFrame:
    """Случайная подвыборка: отчёт по десяткам тысяч строк слишком тяжёл."""
    if max_rows and len(frame) > max_rows:
        return frame.sample(n=max_rows, random_state=seed)
    return frame


def drift_report(
    reference: pd.DataFrame, current: pd.DataFrame, html_out: Path
) -> dict:
    """Дрейф каждого признака и доля дрейфующих; HTML-отчёт Evidently."""
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    columns = list(reference.columns)
    definition = DataDefinition(numerical_columns=columns)
    ref_ds = Dataset.from_pandas(reference, data_definition=definition)
    cur_ds = Dataset.from_pandas(current[columns], data_definition=definition)

    snapshot = Report([DataDriftPreset()]).run(cur_ds, ref_ds)
    snapshot.save_html(str(ensure_parent(html_out)))

    summary: dict = {"drifted": 0, "share": 0.0, "drifted_columns": []}
    for metric in snapshot.dict()["metrics"]:
        name, value = metric["metric_name"], metric["value"]
        if name.startswith("DriftedColumnsCount"):
            summary["drifted"] = int(value["count"])
            summary["share"] = round(float(value["share"]), 3)
        else:
            parsed = parse_value_drift(name, value)
            if parsed and parsed[2]:
                summary["drifted_columns"].append(parsed[0])
    summary["n_features"] = len(columns)
    return summary


def target_drift_report(
    reference: pd.Series, current: pd.Series, html_out: Path
) -> dict:
    """Дрейф целевой переменной: изменилось ли распределение классов."""
    from evidently import DataDefinition, Dataset, Report
    from evidently.metrics import ValueDrift

    name = reference.name
    definition = DataDefinition(categorical_columns=[name])
    ref_ds = Dataset.from_pandas(reference.to_frame(), data_definition=definition)
    cur_ds = Dataset.from_pandas(current.to_frame(), data_definition=definition)
    snapshot = Report([ValueDrift(column=name)]).run(cur_ds, ref_ds)
    snapshot.save_html(str(ensure_parent(html_out)))

    result = {"value": None, "drifted": None}
    for metric in snapshot.dict()["metrics"]:
        parsed = parse_value_drift(metric["metric_name"], metric["value"])
        if parsed:
            result = {"value": round(parsed[1], 4), "drifted": parsed[2]}
    result["share_reference"] = (
        reference.value_counts(normalize=True).round(3).to_dict()
    )
    result["share_current"] = current.value_counts(normalize=True).round(3).to_dict()
    return result


def decide(report: dict, thresholds: dict) -> tuple[str, list[str]]:
    """Статус ok/alert и причины по порогам из params.yaml."""
    reasons = []
    share_limit = float(thresholds["drift_share_threshold"])
    if report["share"] > share_limit:
        reasons.append(
            f"дрейф: {report['share']:.0%} признаков при пороге {share_limit:.0%}"
        )
    recall_limit = float(thresholds["min_recall_on_stream"])
    recall = report.get("recall_stream")
    if recall is not None and recall < recall_limit:
        reasons.append(f"качество: recall_macro = {recall} ниже порога {recall_limit}")
    return ("alert" if reasons else "ok"), reasons


def main() -> None:
    params = load_params()
    monitor_params = params["monitor"]
    target = params["data"]["target"]
    seed = int(params["train"]["seed"])

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--html", type=Path, default=HTML_OUT)
    parser.add_argument("--target-html", type=Path, default=TARGET_HTML_OUT)
    parser.add_argument("--json", dest="json_out", type=Path, default=JSON_OUT)
    parser.add_argument("--from-registry", default=None, metavar="ALIAS")
    parser.add_argument("--fail-on-alert", action="store_true")
    args = parser.parse_args()

    if args.from_registry:
        loaded = versions.load_alias(params["mlflow"]["model_name"], args.from_registry)
    else:
        loaded = versions.load_local()

    reference_full = pd.read_csv(args.reference)
    raw_current = pd.read_csv(args.current)
    max_rows = int(monitor_params["max_rows"])

    reference = reference_full.drop(columns=[target], errors="ignore")
    reference = reference.reindex(columns=loaded.features, fill_value=0.0)
    current = build_features(
        raw_current.drop(columns=[target], errors="ignore"),
        loaded.preprocessor,
        loaded.features,
    )

    report = drift_report(
        sample(reference, max_rows, seed), sample(current, max_rows, seed), args.html
    )
    report["model_source"] = loaded.source

    report["recall_stream"] = None
    report["accuracy_stream"] = None
    report["f1_stream"] = None
    if target in raw_current.columns:
        y_true = raw_current[target]
        y_pred = loaded.model.predict(current)
        report["recall_stream"] = round(
            float(recall_score(y_true, y_pred, average="macro")), 4
        )
        report["accuracy_stream"] = round(float(accuracy_score(y_true, y_pred)), 4)
        report["f1_stream"] = round(float(f1_score(y_true, y_pred, average="macro")), 4)
        if target in reference_full.columns:
            report["target_drift"] = target_drift_report(
                reference_full[target], y_true, args.target_html
            )

    report["status"], report["reasons"] = decide(report, monitor_params)
    report["n_rows"] = int(len(raw_current))
    ensure_parent(args.json_out).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    log.info("дрейф: %s из %s признаков", report["drifted"], report["n_features"])
    log.info(
        "качество на потоке: recall_macro = %s, accuracy = %s",
        report["recall_stream"],
        report["accuracy_stream"],
    )
    log.info("статус: %s %s", report["status"], "; ".join(report["reasons"]))

    if args.fail_on_alert and report["status"] == "alert":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
