"""The screening of a review, in every order there is."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from evals.measures import time_to_discovery
from evals.run import ORDERS, PROGRAM
from evals.simulation import Corpus, Review, screen

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from evals.simulation import Lots, MakeOrder, Order


class Scripted:
    """Lists the papers in a fixed order, and remembers what it was told."""

    def __init__(self, papers: list[str]) -> None:
        self.left: list[str] = papers
        self.told: list[dict[str, bool]] = []

    def judge(self, answers: Mapping[str, bool]) -> None:
        self.told.append(dict(answers))
        self.left = [pid for pid in self.left if pid not in answers]

    def next(self, count: int) -> list[str]:
        return self.left[:count]


def always(order: Order) -> MakeOrder:
    def make(_corpus: Corpus, _lots: Lots, _folder: str) -> Order:
        return order

    return make


def test_papers_known_at_the_start_are_not_counted(review: Review) -> None:
    ids = [p.id for p in review.corpus.papers]  # the 40 others come first
    order = Scripted(ids)
    run = screen(review, always(order), 0)
    start = order.told[0]
    assert sorted(start.values()) == [False] * 3 + [True] * 3
    assert run == {"unread": 44, "found_at": list(range(38, 45))}
    told = {pid: yes for batch in order.told for pid, yes in batch.items()}
    assert {pid for pid, yes in told.items() if yes} <= review.included
    assert not {pid for pid, yes in told.items() if not yes} & review.included


def test_it_stops_when_all_are_found(review: Review) -> None:
    order = Scripted(sorted(p.id for p in review.corpus.papers))  # in0, in1, ... out39
    run = screen(review, always(order), 0)
    assert run["found_at"] == list(range(1, 8))
    assert len(order.told) == 7  # a paper at a time, as there are fewer than 100


def test_a_hundredth_of_the_papers_is_read_before_the_order_is_asked_again(
    review: Review,
) -> None:
    many = [replace(review.corpus.papers[0], id=f"more{n}") for n in range(206)]
    corpus = replace(review.corpus, papers=(*many, *review.corpus.papers))
    order = Scripted([p.id for p in corpus.papers])
    _ = screen(replace(review, corpus=corpus), always(order), 0)
    assert {len(told) for told in order.told[1:-1]} == {3}  # of 250


def test_starts_differ_and_each_is_the_same_for_all_orders(review: Review) -> None:
    starts: list[dict[str, bool]] = []
    for number in (0, 0, 1):
        order = Scripted([p.id for p in review.corpus.papers])
        _ = screen(review, always(order), number)
        starts.append(order.told[0])
    assert starts[0] == starts[1] != starts[2]


def test_a_small_review_starts_from_half_of_its_included_papers(review: Review) -> None:
    few = replace(review, included=frozenset({"in0", "in1", "in2"}))
    order = Scripted([p.id for p in review.corpus.papers])
    run = screen(few, always(order), 0)
    assert sorted(order.told[0].values()) == [False, True]
    assert len(run["found_at"]) == 2
    with pytest.raises(ValueError, match="needs two included papers"):
        _ = screen(replace(review, included=frozenset({"in0"})), always(order), 0)


def test_an_order_must_list_unread_papers(review: Review) -> None:
    papers = [p.id for p in review.corpus.papers]
    for wrong in ([], ["in0"] * 50, ["no such paper", *papers]):
        with pytest.raises(ValueError, match="want unread papers, each once"):
            _ = screen(review, always(Scripted(wrong)), 0)


def _by_chance(items: Iterable[str], seed: int) -> list[str]:
    return sorted(items, key=lambda i: hashlib.sha256(f"{seed} {i}".encode()).digest())


def shuffled(corpus: Corpus, seed: int) -> Corpus:
    papers = {p.id: p for p in corpus.papers}
    citations = {" ".join(c): c for c in corpus.citations}
    return Corpus(
        tuple(papers[pid] for pid in _by_chance(papers, seed)),
        tuple(citations[ids] for ids in _by_chance(citations, seed)),
    )


@pytest.mark.parametrize("name", ORDERS)
def test_an_order_does_not_depend_on_where_papers_stand(
    name: str, review: Review
) -> None:
    # Two records of every work, and the second is cited more often than the first.
    works = [
        replace(p, title=f"A title that tells one work from another, {p.title}")
        for p in review.corpus.papers
    ]
    papers = (*works, *(replace(p, id=f"{p.id}+", cites=9**5) for p in works))
    corpus = Corpus(papers, review.corpus.citations)
    # Labels that nothing explains, so that the place of every paper counts.
    included = frozenset(_by_chance((p.id for p in papers), 0)[:30])
    for start in range(3):
        runs = [
            screen(replace(review, corpus=c, included=included), ORDERS[name], start)
            for c in (corpus, *(shuffled(corpus, seed) for seed in range(1, 4)))
        ]
        assert runs == runs[:1] * 4


def test_linked_is_the_share_of_included_papers_with_a_link_to_one(
    review: Review,
) -> None:
    assert review.linked == 1
    # in0 and in1 by the first; the others link no two included papers.
    citations = (("in1", "in0"), ("in2", "out0"), ("out1", "in3"), ("out2", "out3"))
    papers = review.corpus.papers
    assert replace(review, corpus=Corpus(papers, citations)).linked == 0.2
    assert replace(review, corpus=Corpus(papers, citations[1:])).linked == 0


@pytest.mark.parametrize("name", ["random", "citation count", PROGRAM])
def test_equal_papers_are_read_by_chance(name: str, review: Review) -> None:
    same = tuple(replace(p, cites=5) for p in review.corpus.papers)
    equal = replace(review, corpus=Corpus(same, ()))
    mean = sum(time_to_discovery(screen(equal, ORDERS[name], n)) for n in range(8)) / 8
    assert mean == pytest.approx(51, abs=8)  # of 8 x 7 ranks, two standard errors


@pytest.mark.parametrize(
    ("name", "first"),
    [
        (PROGRAM, 1),  # by their links to those known
        ("ASReview SVM", 1),  # by their words
        ("ASReview NB", 1),
        ("citation count", 38),  # the others are cited more
    ],
)
def test_an_order_finds_what_it_goes_by(name: str, first: int, review: Review) -> None:
    found_at = screen(review, ORDERS[name], 0)["found_at"]
    assert found_at == list(range(first, first + 7))
