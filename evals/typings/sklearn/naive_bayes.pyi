from collections.abc import Sequence
from typing import Protocol

from sklearn.feature_extraction.text import Matrix

class Probabilities(Protocol):
    def tolist(self) -> list[tuple[float, float]]: ...

class MultinomialNB:
    def __init__(self, *, alpha: float) -> None: ...
    def fit(
        self, x: Matrix, /, y: Sequence[bool], sample_weight: Sequence[float]
    ) -> MultinomialNB: ...
    def predict_proba(self, x: Matrix, /) -> Probabilities: ...
