"""Сравнение версий на отложенной выборке."""

from __future__ import annotations

import pytest

from src.compare import score, should_promote
from src.versions import Loaded


@pytest.mark.parametrize(
    ("champion", "challenger", "gain", "expected"),
    [
        (None, 0.30, 0.0, True),  # действующей модели нет
        (0.40, 0.45, 0.0, True),  # кандидат лучше
        (0.40, 0.40, 0.0, False),  # равенство не повод менять модель
        (0.40, 0.35, 0.0, False),  # кандидат хуже
        (0.40, 0.41, 0.02, False),  # улучшение меньше требуемого
        (0.40, 0.43, 0.02, True),
    ],
)
def test_promotion_rule(champion, challenger, gain, expected) -> None:
    assert should_promote(champion, challenger, gain) is expected


def test_score_uses_the_versions_own_preprocessor(fitted, raw_frame) -> None:
    model, features, preprocessor = fitted
    loaded = Loaded(model, features, preprocessor, "1", "тест")
    result = score(loaded, raw_frame, "readmitted")
    assert set(result) == {"recall_macro", "f1_macro", "accuracy"}
    assert all(0.0 <= value <= 1.0 for value in result.values())
