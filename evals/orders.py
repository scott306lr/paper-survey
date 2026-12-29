"""The orders that the program is compared with."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from evals.simulation import Corpus, Lots

    # A score for every paper, from the places in the corpus of those read, and whether
    # each of them is included.
    Score = Callable[[Sequence[int], Sequence[bool]], Sequence[float]]


class ByScore:
    """The papers with the highest score first, and equal ones by lot."""

    def __init__(self, corpus: Corpus, lots: Lots, score: Score) -> None:
        self._place: dict[str, int] = {p.id: n for n, p in enumerate(corpus.papers)}
        self._lot: dict[str, bytes] = {pid: lots(pid) for pid in self._place}
        self._score: Score = score
        self._read: dict[str, bool] = {}

    def judge(self, answers: Mapping[str, bool]) -> None:
        self._read |= answers

    def next(self, count: int) -> list[str]:
        places = [self._place[pid] for pid in self._read]
        scores = self._score(places, list(self._read.values()))
        unread = self._place.keys() - self._read.keys()
        ranked = sorted(unread, key=lambda p: (-scores[self._place[p]], self._lot[p]))
        return ranked[:count]


def by_chance(corpus: Corpus, lots: Lots, _: str) -> ByScore:
    same = [0.0] * len(corpus.papers)
    return ByScore(corpus, lots, lambda _places, _included: same)


def by_citations(corpus: Corpus, lots: Lots, _: str) -> ByScore:
    cites = [p.cites for p in corpus.papers]
    return ByScore(corpus, lots, lambda _places, _included: cites)


# -- ASReview ------------------------------------------------------------------------
#
# The models of ASReview LAB 3.3 with the parameters it ships them with, from
# asreview/models/models.py of github.com/asreview/asreview at commit 18ccb07f8e4e.
# ELAS u5, its default, was tuned on the train split of SYNERGY+, so there it looks
# better than it is. ELAS u3 is there to do as well as its version 1 did.


def _weights(included: Sequence[bool], ratio: float) -> list[float]:
    """The included papers together weigh `ratio` times as much as the others, and all
    weigh 1 on average (asreview/models/balancers.py)."""
    n_in = sum(included)
    n_out = len(included) - n_in
    of_one = len(included) / (n_in + n_in / ratio)
    of_other = of_one * n_in / (ratio * n_out)
    return [of_one if yes else of_other for yes in included]


def elas_u5(texts: Sequence[str]) -> Score:
    """A linear SVM on TF-IDF of words and word pairs."""
    x = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(texts)

    def score(places: Sequence[int], included: Sequence[bool]) -> list[float]:
        svm = LinearSVC(C=0.024, max_iter=5000, random_state=0)
        svm = svm.fit(x[places], included, _weights(included, 9.242))
        return svm.decision_function(x).tolist()

    return score


def elas_u3(texts: Sequence[str]) -> Score:
    """Naive Bayes on TF-IDF of words."""
    x = TfidfVectorizer(stop_words="english").fit_transform(texts)

    def score(places: Sequence[int], included: Sequence[bool]) -> list[float]:
        bayes = MultinomialNB(alpha=3.822)
        bayes = bayes.fit(x[places], included, _weights(included, 1.2))
        return [yes for _, yes in bayes.predict_proba(x).tolist()]

    return score


def asreview_svm(corpus: Corpus, lots: Lots, _: str) -> ByScore:
    return ByScore(corpus, lots, elas_u5(_texts(corpus)))


def asreview_nb(corpus: Corpus, lots: Lots, _: str) -> ByScore:
    return ByScore(corpus, lots, elas_u3(_texts(corpus)))


def _texts(corpus: Corpus) -> list[str]:
    return [f"{p.title} {p.abstract}" for p in corpus.papers]
