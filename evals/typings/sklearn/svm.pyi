from collections.abc import Sequence
from typing import Protocol

from sklearn.feature_extraction.text import Matrix

class Scores(Protocol):
    def tolist(self) -> list[float]: ...

class LinearSVC:
    def __init__(self, **params: float) -> None: ...
    def fit(
        self, x: Matrix, /, y: Sequence[bool], sample_weight: Sequence[float]
    ) -> LinearSVC: ...
    def decision_function(self, x: Matrix, /) -> Scores: ...
