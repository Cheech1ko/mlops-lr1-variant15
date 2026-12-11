"""Этап prepare: проверка схемы исходных данных и разбиение на train/test."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from src.schema import validate_raw
from src.utils import ensure_parent, get_logger, load_params

log = get_logger("prepare")

TRAIN_OUT = Path("data/processed/train.csv")
TEST_OUT = Path("data/processed/test.csv")


def parse_age(age_str: str) -> float:
    """Середина возрастного интервала: '[50-60)' -> 55.0."""
    numbers = re.findall(r"\d+", str(age_str))
    if len(numbers) >= 2:
        return (float(numbers[0]) + float(numbers[1])) / 2.0
    if len(numbers) == 1:
        return float(numbers[0])
    return 0.0


def check(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    """Валидация схемы: первое действие этапа, до любой обработки."""
    validated = validate_raw(frame)
    log.info("схема пройдена: %d строк, %d колонок", len(validated), validated.shape[1])
    if validated[target].isna().any():
        raise ValueError(f"в целевой переменной {target} есть пропуски")
    return validated


def split(
    frame: pd.DataFrame,
    age_threshold: float,
    by_age: bool,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Разбиение по возрасту (train <= порога, test > порога) либо случайное."""
    if by_age:
        age_mid = frame["age"].apply(parse_age)
        train = frame[age_mid <= float(age_threshold)].copy()
        test = frame[age_mid > float(age_threshold)].copy()
        log.info("всего строк: %d, порог возраста: %s", len(frame), age_threshold)
        log.info("train: %d строк, test: %d строк", len(train), len(test))
        return train, test

    shuffled = frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    edge = int(len(shuffled) * 0.8)
    return shuffled.iloc[:edge].copy(), shuffled.iloc[edge:].copy()


def main() -> None:
    params = load_params()
    data_params = params["data"]
    target = data_params["target"]

    raw = pd.read_csv(data_params["raw"])
    raw = check(raw, target)

    train, test = split(
        raw,
        age_threshold=float(data_params["age_threshold"]),
        by_age=bool(data_params["split_by_age"]),
        seed=int(params["train"]["seed"]),
    )

    if train.empty or test.empty:
        raise ValueError(
            f"после разбиения train или test пуст: {len(train)} / {len(test)}"
        )

    train.to_csv(ensure_parent(TRAIN_OUT), index=False)
    test.to_csv(ensure_parent(TEST_OUT), index=False)
    log.info("файлы train.csv и test.csv сохранены")


if __name__ == "__main__":
    main()
