"""Мониторинг: решение по порогам, разбор метрик Evidently, отчёты, страница."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.monitor import (
    decide,
    drift_report,
    parse_value_drift,
    sample,
    target_drift_report,
)
from src.site import render_index

THRESHOLDS = {"drift_share_threshold": 0.3, "min_recall_on_stream": 0.5}


def test_status_ok_when_both_metrics_are_fine() -> None:
    status, reasons = decide({"share": 0.1, "recall_stream": 0.6}, THRESHOLDS)
    assert (status, reasons) == ("ok", [])


def test_drift_alone_raises_alert() -> None:
    status, reasons = decide({"share": 0.5, "recall_stream": 0.6}, THRESHOLDS)
    assert status == "alert"
    assert len(reasons) == 1
    assert "дрейф" in reasons[0]


def test_low_quality_alone_raises_alert() -> None:
    status, reasons = decide({"share": 0.1, "recall_stream": 0.4}, THRESHOLDS)
    assert status == "alert"
    assert "качество" in reasons[0]


def test_unknown_quality_gives_no_quality_reason() -> None:
    """Разметка ещё не пришла: решает только дрейф."""
    status, _ = decide({"share": 0.1, "recall_stream": None}, THRESHOLDS)
    assert status == "ok"


def test_threshold_is_strict_for_the_share() -> None:
    status, _ = decide({"share": 0.3, "recall_stream": 0.5}, THRESHOLDS)
    assert status == "ok"


def test_value_drift_name_is_parsed_for_distances_and_p_values() -> None:
    name = (
        "ValueDrift(column=num__age,method=Wasserstein distance (normed),threshold=0.1)"
    )
    assert parse_value_drift(name, 0.4) == ("num__age", 0.4, True)
    assert parse_value_drift(name, 0.05) == ("num__age", 0.05, False)
    pname = "ValueDrift(column=x,method=K-S p_value,threshold=0.05)"
    assert parse_value_drift(pname, 0.01)[2] is True
    assert parse_value_drift("DriftedColumnsCount(drift_share=0.5)", 1.0) is None


def test_sample_is_limited_and_reproducible() -> None:
    frame = pd.DataFrame({"a": range(1000)})
    first, again = sample(frame, 100, seed=1), sample(frame, 100, seed=1)
    assert len(first) == 100
    assert first.equals(again)
    assert len(sample(frame, 5000, seed=1)) == 1000


def test_drift_report_finds_the_shifted_column(tmp_path) -> None:
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"same": rng.normal(0, 1, 400), "moved": rng.normal(0, 1, 400)})
    cur = pd.DataFrame({"same": rng.normal(0, 1, 300), "moved": rng.normal(3, 1, 300)})
    report = drift_report(ref, cur, tmp_path / "drift.html")
    assert report["drifted_columns"] == ["moved"]
    assert report["share"] == 0.5
    assert (tmp_path / "drift.html").stat().st_size > 0


def test_target_drift_report_sees_changed_class_shares(tmp_path) -> None:
    ref = pd.Series(["NO"] * 80 + [">30"] * 20, name="readmitted")
    cur = pd.Series(["NO"] * 30 + [">30"] * 70, name="readmitted")
    result = target_drift_report(ref, cur, tmp_path / "target.html")
    assert result["drifted"] is True
    assert result["share_current"][">30"] == 0.7


def test_index_page_shows_status_reasons_and_links() -> None:
    report = {
        "status": "alert",
        "reasons": ["качество: recall_macro = 0.4 ниже порога 0.5"],
        "share": 0.46,
        "drifted": 6,
        "n_features": 13,
        "recall_stream": 0.4,
        "accuracy_stream": 0.56,
        "f1_stream": 0.38,
        "n_rows": 100,
        "model_source": "реестр, алиас champion (версия 1)",
    }
    page = render_index(report, THRESHOLDS, "2026-12-14 10:00 UTC")
    assert "alert" in page
    assert "ниже порога" in page
    assert 'href="drift.html"' in page
    assert "46%" in page
