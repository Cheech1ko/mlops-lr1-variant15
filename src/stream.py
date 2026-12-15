"""Порция «новых» данных: пациенты заданной возрастной группы.

В наборе нет времени, поэтому поток моделируется возрастом: модель обучена на
пациентах до 60 лет, а «новыми» считаются следующие возрастные группы.

    python -m src.stream --age-from 60 --age-to 80 --out data/stream/age_60_80.csv

Возраст сравнивается по середине интервала: группа входит в (age_from, age_to].
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.prepare import parse_age
from src.schema import validate_raw
from src.utils import ensure_parent, get_logger, load_params

log = get_logger("stream")


def select_age_range(
    frame: pd.DataFrame, age_from: float, age_to: float | None = None
) -> pd.DataFrame:
    """Строки, у которых середина возрастного интервала лежит в (age_from, age_to]."""
    middle = frame["age"].map(parse_age)
    mask = middle > float(age_from)
    if age_to is not None:
        mask &= middle <= float(age_to)
    return frame[mask].copy()


def main() -> None:
    params = load_params()
    monitor = params["monitor"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path(params["data"]["raw"]))
    parser.add_argument("--age-from", type=float, default=monitor["stream_age_from"])
    parser.add_argument("--age-to", type=float, default=monitor["stream_age_to"])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    out = args.out or Path(f"data/stream/age_{args.age_from:g}_{args.age_to:g}.csv")
    frame = validate_raw(pd.read_csv(args.raw))
    part = select_age_range(frame, args.age_from, args.age_to)
    if part.empty:
        raise ValueError(f"в возрасте ({args.age_from:g}, {args.age_to:g}] нет строк")
    part.to_csv(ensure_parent(out), index=False)
    log.info(
        "поток: возраст (%g, %g], %d строк -> %s",
        args.age_from,
        args.age_to,
        len(part),
        out,
    )


if __name__ == "__main__":
    main()
