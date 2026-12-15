"""Окно обучения: какие возрастные группы попадают в обучающую выборку.

Модель v1 обучена на пациентах до 60 лет. Когда «поток» (пациенты 60-80 лет)
накоплен, окно расширяется: ``data.age_threshold`` поднимается до 80.
Отложенная выборка (старше ``holdout.min_age``) в обучение не попадает никогда.

    python -m src.retrain --age-threshold 80
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from src.utils import get_logger, load_params

log = get_logger("retrain")

PARAMS_FILE = Path("params.yaml")
_THRESHOLD = re.compile(r"^(\s*age_threshold:\s*)([0-9.]+)", re.MULTILINE)


def set_age_threshold(text: str, value: float) -> str:
    """Заменяет data.age_threshold в тексте params.yaml, не трогая остальное."""
    if len(_THRESHOLD.findall(text)) != 1:
        raise ValueError("в params.yaml ожидается ровно один age_threshold")
    shown = f"{value:g}"
    return _THRESHOLD.sub(lambda m: m.group(1) + shown, text)


def check_window(new: float, current: float, holdout_min_age: float) -> None:
    """Окно обучения не должно сужаться и не должно захватывать отложенную выборку."""
    if new < current:
        raise ValueError(f"окно нельзя сужать: {new:g} < {current:g}")
    if new > holdout_min_age:
        raise ValueError(
            f"порог {new:g} захватил бы отложенную выборку (старше {holdout_min_age:g})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--age-threshold", type=float, required=True)
    args = parser.parse_args()

    params = load_params()
    current = float(params["data"]["age_threshold"])
    check_window(args.age_threshold, current, float(params["holdout"]["min_age"]))

    text = PARAMS_FILE.read_text(encoding="utf-8")
    PARAMS_FILE.write_text(
        set_age_threshold(text, args.age_threshold), encoding="utf-8"
    )
    log.info("окно обучения: до %g лет (было %g)", args.age_threshold, current)


if __name__ == "__main__":
    main()
