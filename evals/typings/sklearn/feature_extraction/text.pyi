from collections.abc import Sequence
from typing import Protocol

class Matrix(Protocol):
    def __getitem__(self, rows: Sequence[int]) -> Matrix: ...

class TfidfVectorizer:
    def __init__(
        self,
        *,
        ngram_range: tuple[int, int] = ...,
        stop_words: str | None = ...,
        sublinear_tf: bool = ...,
    ) -> None: ...
    def fit_transform(self, raw_documents: Sequence[str]) -> Matrix: ...
