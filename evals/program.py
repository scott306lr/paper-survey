"""The program under test: the only module here that knows its commands, its lines and
its folder. When those change, change this.

It is used as a person uses it. A survey folder holds the papers of the review as what
one search brought in; `triage` takes the answers; the citations of a paper become known
when it is kept; and `show DIR frontier` gives the order.
"""

from __future__ import annotations

import io
import shutil
import subprocess
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, NoReturn, cast

from paper_survey import cli
from paper_survey.folder import Survey
from paper_survey.world import World

from evals import ROOT
from evals.simulation import Corpus, Paper, Review

if TYPE_CHECKING:
    from collections.abc import Mapping

    from paper_survey.s2 import S2Paper

    from evals.simulation import Lots

# What a line of `triage` says of a paper by its label, after the id.
_SAID = {True: "5 keep", False: "1 discard"}
_IN_SURVEY = {"keep", "maybe"}


def version() -> str:
    """The last commit that changed the program, and whether it was changed since."""
    last = subprocess.run(
        ["/usr/bin/env", "git", "log", "-1", "--format=%h", "--", "skills"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if last.returncode:  # a copy without its history
        return "unknown version"
    changes = subprocess.run(
        ["/usr/bin/env", "git", "status", "--porcelain", "--", "skills"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return last.stdout.strip() + ("+changes" if changes.stdout else "")


def _offline(*_: object) -> NoReturn:
    msg = "the evaluation asks nothing of the network"
    raise AssertionError(msg)


def _world(typed: str = "") -> World:
    return World(
        env={},
        home=Path("/nonexistent"),
        fetch=_offline,
        gh_token=_offline,
        read_input=lambda: typed,
        now=lambda: 0.0,
        wait=_offline,
    )


def _run(*argv: str, typed: str = "") -> list[str]:
    """The lines a command prints."""
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            code = cli.main(list(argv), _world(typed))
        except SystemExit as e:  # it does not know the command or a flag
            code = e.code
    if code:
        said = out.getvalue() + err.getvalue()
        msg = f"survey.py {' '.join(argv)} failed: {said}"
        raise RuntimeError(msg)
    _ = sys.stderr.write(err.getvalue())
    return out.getvalue().splitlines()


class ProgramOrder:
    """The frontier of a survey, as the program lists it."""

    def __init__(self, corpus: Corpus, lots: Lots, folder: str) -> None:
        self._dir: str = f"{folder}/survey"
        # The program lists papers it holds for equal by id, so ids go by lot.
        by_lot = sorted((p.id for p in corpus.papers), key=lots)
        ids = {pid: f"{n:08x}" for n, pid in enumerate(by_lot)}
        self._sent: dict[str, S2Paper] = {
            p.id: _sent(ids[p.id], p) for p in corpus.papers
        }
        self._cited: dict[str, list[S2Paper]] = {pid: [] for pid in ids}
        self._citing: dict[str, list[S2Paper]] = {pid: [] for pid in ids}
        for citing, cited in corpus.citations:
            self._cited[citing].append(self._sent[cited])
            self._citing[cited].append(self._sent[citing])
        _ = _run("init", self._dir, "--question", "What belongs in this review?")
        survey = Survey.open(Path(self._dir), _world())
        _ = survey.add_search("the search of the review", list(self._sent.values()))
        # Records that the program takes for one work are one paper to it.
        self._node: dict[str, str] = {pid: survey.find(ids[pid]).id for pid in ids}
        self._unread: dict[str, list[str]] = {}
        for pid, node in self._node.items():
            self._unread.setdefault(node, []).append(pid)
        self._judged: dict[str, bool] = {}

    def judge(self, answers: Mapping[str, bool]) -> None:
        for pid in answers:
            self._unread[self._node[pid]].remove(pid)
        # A work is included when one of its records is, whichever was read first.
        works: dict[str, bool] = {}
        for pid, yes in answers.items():
            node = self._node[pid]
            works[node] = yes or works.get(node, self._judged.get(node, False))
        lines = [f"{node} {_SAID[yes]}" for node, yes in works.items()]
        _ = _run("triage", self._dir, typed="\n".join(lines))
        self._judged |= works
        survey = Survey.open(Path(self._dir), _world())
        for pid in sorted(pid for pid, yes in answers.items() if yes):
            # What `trace` enters, but for papers that the review does not have.
            if cited := self._cited[pid]:
                survey.add_trace(self._node[pid], "backward", cited)
            if citing := self._citing[pid]:
                survey.add_trace(self._node[pid], "forward", citing)

    def next(self, count: int) -> list[str]:
        # Another record of a paper that was judged is known at sight.
        known = [pid for node in self._judged for pid in self._unread[node]]
        rows = _run("show", self._dir, "frontier", "--top", str(count))
        listed = (row.partition("|")[0] for row in rows)
        return known + [pid for node in listed for pid in self._unread.get(node, ())]


def _sent(pid: str, p: Paper) -> S2Paper:
    """A paper as Semantic Scholar sends it, with what the data says of it."""
    said = {
        "paperId": pid,
        "title": " ".join(p.title.split()),
        "abstract": p.abstract,
        "year": p.year,
        "citationCount": p.cites,
    }
    return cast("S2Paper", cast("object", said))


def read_survey(folder: Path) -> Review:
    """The papers of a survey folder that someone judged, as a review to screen again.
    The folder is only read: opening one leaves a lock in it, so a copy is opened."""
    with TemporaryDirectory(prefix="paper-survey-evals-") as copy:
        skip = shutil.ignore_patterns(".cache", "notes", "*.html")
        _ = shutil.copytree(folder, copy, ignore=skip, dirs_exist_ok=True)
        survey = Survey.open(Path(copy), _world())
        judged = {p.id for p in survey.papers.values() if p.decision}
        return Review(
            name=folder.resolve().name,
            domain="",
            field="",
            corpus=Corpus(
                papers=tuple(
                    Paper(p.id, p.title, p.abstract, p.year, p.cites)
                    for p in survey.papers.values()
                    if p.id in judged
                ),
                citations=tuple(c for c in survey.citations if judged.issuperset(c)),
            ),
            included=frozenset(
                p.id for p in survey.papers.values() if p.decision in _IN_SURVEY
            ),
        )
