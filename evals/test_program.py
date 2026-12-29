"""What passes between the evaluation and the program."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import pytest
from paper_survey import cli
from paper_survey.world import World

from evals import __main__ as command
from evals.program import ProgramOrder, read_survey
from evals.simulation import Corpus
from evals.support import paper

if TYPE_CHECKING:
    from pathlib import Path

    from evals.report import Results
    from evals.simulation import Review


def lots(pid: str) -> bytes:
    return pid.encode()


def edges(folder: Path) -> int:
    return len((folder / "survey" / "edges.jsonl").read_text("utf-8").splitlines())


def test_a_citation_is_known_once_one_of_its_papers_is_included(tmp_path: Path) -> None:
    papers = tuple(paper(pid, "frogs") for pid in "abcd")
    order = ProgramOrder(Corpus(papers, (("a", "b"), ("b", "c"))), lots, str(tmp_path))
    order.judge({"b": False})
    assert edges(tmp_path) == 0
    order.judge({"c": True})
    assert edges(tmp_path) == 1
    order.judge({"a": True})
    assert edges(tmp_path) == 2


def test_a_command_that_fails_says_why(tmp_path: Path) -> None:
    order = ProgramOrder(Corpus((paper("a", "frogs"),), ()), lots, str(tmp_path))
    with pytest.raises(RuntimeError, match=r"show .* failed: (.|\n)*--top"):
        _ = order.next(-1)
    (tmp_path / "survey" / "papers.jsonl").unlink()
    with pytest.raises(RuntimeError, match=r"show .* failed: (.|\n)*init"):
        _ = order.next(1)


def test_records_of_one_work_are_all_listed(tmp_path: Path) -> None:
    title = "A long enough title to tell works apart"
    twins = tuple(replace(paper(pid, "frogs"), title=title) for pid in "ab")
    order = ProgramOrder(Corpus((*twins, paper("c", "rails")), ()), lots, str(tmp_path))
    assert sorted(order.next(3)) == ["a", "b", "c"]
    order.judge({"a": False})
    assert order.next(1)[0] == "b"  # known at sight


@pytest.mark.parametrize("batches", [["ab"], ["a", "b"], ["b", "a"]])
def test_a_work_is_included_when_one_of_its_records_is(
    batches: list[str], tmp_path: Path
) -> None:
    title = "A long enough title to tell works apart"
    twins = tuple(replace(paper(pid, "frogs"), title=title) for pid in "ab")
    others = tuple(paper(pid, "rails") for pid in "cde")
    corpus = Corpus((*twins, *others), (("b", "e"),))
    order = ProgramOrder(corpus, lots, str(tmp_path))
    for batch in batches:
        order.judge({pid: pid == "b" for pid in batch})
    assert order.next(3) == ["e", "c", "d"]


@pytest.fixture
def survey(tmp_path: Path, review: Review) -> Path:
    """A survey of the review in which five papers of each label are judged."""
    order = ProgramOrder(review.corpus, lots, str(tmp_path))
    order.judge({f"in{n}": True for n in range(5)})
    order.judge({f"out{n}": False for n in range(5)})
    return tmp_path / "survey"


def test_a_survey_is_a_review_of_its_judged_papers(survey: Path) -> None:
    before = {p: p.stat().st_mtime_ns for p in survey.rglob("*")}
    review = read_survey(survey)
    assert {p: p.stat().st_mtime_ns for p in survey.rglob("*")} == before
    titles = {p.id: p.title for p in review.corpus.papers}
    assert sorted(titles[pid] for pid in review.included) == [
        f"frogs and ponds in{n}" for n in range(5)
    ]
    assert len(titles) == 10
    assert len(review.corpus.citations) == 4


def test_the_commands_measure_a_survey_and_compare(
    survey: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "results.json"
    options = ["--starts", "2", "--workers", "1", "--out", str(out)]
    orders = ["--order", "program", "--order", "random"]
    assert command.main(["folder", str(survey), *options, *orders]) == 0
    said = capsys.readouterr().out
    assert "1 review(s) of 10 papers, 5 of them included. starts 2" in said
    # Two of the included papers are known, and as many others: 6 are left to read.
    kept = cast("Results", json.loads(out.read_text("utf-8")))
    assert [run["unread"] for run in kept["reviews"][0]["runs"]["program"]] == [6, 6]
    assert command.main(["compare", str(out), str(out)]) == 0
    assert "| 0.0 0:0 |" in capsys.readouterr().out


def test_only_like_is_compared_with_like(survey: Path, tmp_path: Path) -> None:
    def measured(name: str, starts: int) -> str:
        out = str(tmp_path / name)
        options = ["--order", "random", "--starts", str(starts), "--out", out]
        assert command.main(["folder", str(survey), *options]) == 0
        return out

    one, two = measured("one", 1), measured("two", 2)
    with pytest.raises(ValueError, match="not the same protocol"):
        _ = command.main(["compare", "--order", "random", one, two])
    with pytest.raises(ValueError, match="measured without program"):
        _ = command.main(["compare", one, one])
    review = read_survey(survey)
    excluded = min({p.id for p in review.corpus.papers} - review.included)
    world = World(read_input=lambda: f"{excluded} 5 keep")
    assert cli.main(["triage", str(survey)], world) == 0
    with pytest.raises(ValueError, match="not the same papers and labels"):
        _ = command.main(["compare", one, measured("one, after", 1)])
