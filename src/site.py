"""Сборка страницы для GitHub Pages из отчётов мониторинга.

    python -m src.site

Копирует отчёты Evidently в каталог site/ и пишет index.html: статус, показатели,
пороги и ссылки на подробные отчёты.
"""

from __future__ import annotations

import argparse
import html
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

from src.utils import get_logger, load_params

log = get_logger("site")

STATUS_TEXT = {"ok": "отклонений нет", "alert": "обнаружено отклонение"}


def _fmt(value, spec: str = "") -> str:
    return "н/д" if value is None else format(value, spec)


def render_index(report: dict, thresholds: dict, generated: str) -> str:
    """HTML главной страницы по сводке drift.json."""
    status = report["status"]
    target = report.get("target_drift") or {}
    rows = [
        (
            "Доля дрейфующих признаков",
            f"{report['share']:.0%} ({report['drifted']} из {report['n_features']})",
            f"{float(thresholds['drift_share_threshold']):.0%}",
        ),
        (
            "recall_macro на потоке",
            _fmt(report.get("recall_stream")),
            _fmt(float(thresholds["min_recall_on_stream"])),
        ),
        ("accuracy на потоке", _fmt(report.get("accuracy_stream")), "-"),
        ("f1_macro на потоке", _fmt(report.get("f1_stream")), "-"),
        ("Дрейф целевой переменной (расстояние)", _fmt(target.get("value")), "-"),
        ("Строк в порции", str(report["n_rows"]), "-"),
    ]
    body = "\n".join(
        f"<tr><td>{html.escape(a)}</td><td>{html.escape(b)}</td>"
        f"<td>{html.escape(c)}</td></tr>"
        for a, b, c in rows
    )
    reasons = "".join(f"<li>{html.escape(r)}</li>" for r in report["reasons"])
    reasons_block = f"<ul>{reasons}</ul>" if reasons else ""
    return f"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Мониторинг модели</title>
<style>
:root {{ --bg:#fff; --fg:#1b1f24; --muted:#5b6470; --line:#d0d7de;
  --ok:#1a7f37; --alert:#b42318; color-scheme: light dark; }}
@media (prefers-color-scheme: dark) {{
  :root {{ --bg:#0d1117; --fg:#e6edf3; --muted:#9aa4b2; --line:#30363d;
    --ok:#3fb950; --alert:#f85149; }} }}
body {{ margin:0; padding:2rem 1rem; background:var(--bg); color:var(--fg);
  font:16px/1.5 system-ui, sans-serif; }}
main {{ max-width:46rem; margin:0 auto; }}
h1 {{ font-size:1.5rem; margin:0 0 .25rem; }}
.status {{ font-weight:600; color:var(--{"ok" if status == "ok" else "alert"}); }}
table {{ width:100%; border-collapse:collapse; margin:1rem 0; }}
th, td {{ text-align:left; padding:.45rem .6rem; border-bottom:1px solid var(--line); }}
th {{ color:var(--muted); font-weight:500; }}
.muted {{ color:var(--muted); font-size:.9rem; }}
a {{ color:inherit; }}
</style>
</head>
<body>
<main>
<h1>Мониторинг модели повторной госпитализации</h1>
<p>Статус: <span class="status">{html.escape(status)}</span>
 — {html.escape(STATUS_TEXT[status])}</p>
{reasons_block}
<table>
<tr><th>Показатель</th><th>Значение</th><th>Порог</th></tr>
{body}
</table>
<p>Подробные отчёты Evidently:
 <a href="drift.html">дрейф признаков</a>,
 <a href="target_drift.html">дрейф целевой переменной</a>,
 <a href="drift.json">сводка JSON</a>.</p>
<p class="muted">Модель: {html.escape(str(report.get("model_source", "н/д")))}.
 Построено {html.escape(generated)}.</p>
</main>
</body>
</html>
"""


def build_site(reports: Path, out: Path, thresholds: dict, generated: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    report = json.loads((reports / "drift.json").read_text(encoding="utf-8"))
    for name in ("drift.html", "target_drift.html", "drift.json"):
        if (reports / name).exists():
            shutil.copy(reports / name, out / name)
    index = render_index(report, thresholds, generated)
    (out / "index.html").write_text(index, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--out", type=Path, default=Path("site"))
    args = parser.parse_args()
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    build_site(args.reports, args.out, load_params()["monitor"], stamp)
    log.info("страница собрана: %s", args.out / "index.html")


if __name__ == "__main__":
    main()
