"""Reading SYNERGY+, from a site that has two small reviews."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from typing import TYPE_CHECKING

import pytest

from evals.synergy import Synergy

if TYPE_CHECKING:
    from pathlib import Path


def work(n: int, words: int, cites: list[int], *, is_oa: bool = True) -> object:
    return {
        "id": f"https://openalex.org/W{n}",
        "title": f"Work {n}",
        "publication_year": 2020,
        "cited_by_count": n,
        "referenced_works": [f"https://openalex.org/W{c}" for c in cites],
        "open_access": {"is_oa": is_oa},
        # "w1 w0 w1 w0 ...", by the places of each word
        "abstract_inverted_index_cleaned": {
            "w0": list(range(1, words, 2)),
            "w1": list(range(0, words, 2)),
        },
    }


WORKS = [
    work(1, 20, [2, 5, 99]),  # 99 is not in the review
    work(2, 20, [2]),  # as if it cited itself
    work(3, 20, []),
    work(4, 20, []),
    work(5, 20, [], is_oa=False),
    work(6, 19, []),  # too short an abstract
]


class Site:
    """Answers like dataverse.nl, and remembers what it was asked for."""

    def __init__(self) -> None:
        self.asked: list[str] = []
        self.files: dict[str, bytes] = {}
        self.entries: list[object] = [{"dataFile": {"filename": "codebook.pdf"}}]
        for review in ("Clark_2021", "Moran_2020"):  # of the train and the test split
            archive = io.BytesIO()
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("works_0.json", json.dumps(WORKS))
            topic = {"domain": "Social Sciences", "field": "Psychology"}
            named = {what: {"display_name": name} for what, name in topic.items()}
            rows = "".join(
                f"https://openalex.org/w{n},{int(n != 4)}\r\n" for n in range(1, 7)
            )
            for name, content in {
                "labels.csv": f"openalex_id,label_included\r\n{rows}".encode(),
                "metadata_publication.json": json.dumps(
                    {"primary_topic": named}
                ).encode(),
                "works_1.zip": archive.getvalue(),
            }.items():
                self.add(f"plus/{review}", name, content)

    def add(self, folder: str, name: str, content: bytes) -> None:
        number = str(len(self.entries))
        self.files[f"access/datafile/{number}"] = content
        sha1 = hashlib.sha1(content, usedforsecurity=False).hexdigest()
        file = {"id": number, "filename": name, "checksum": {"value": sha1}}
        self.entries.append({"directoryLabel": folder, "dataFile": file})

    def get(self, path: str) -> bytes:
        self.asked.append(path)
        listing = json.dumps({"data": {"files": self.entries}}).encode()
        return self.files.get(path, listing)


def test_the_benchmark_is_the_open_records_with_an_abstract(tmp_path: Path) -> None:
    [review] = Synergy(tmp_path, Site().get).reviews("train", "open")
    assert (review.name, review.domain) == ("Clark_2021", "Social Sciences")
    assert [p.title for p in review.corpus.papers] == [f"Work {n}" for n in range(1, 5)]
    assert review.corpus.papers[0].abstract == " ".join(["w1", "w0"] * 10)
    assert {pid[-1] for pid in review.included} == {"1", "2", "3"}
    assert [(a[-1], b[-1]) for a, b in review.corpus.citations] == [("1", "2")]


def test_all_records_can_be_had_too(tmp_path: Path) -> None:
    [review] = Synergy(tmp_path, Site().get).reviews("train", "all")
    assert len(review.corpus.papers) == 6
    assert [(a[-1], b[-1]) for a, b in review.corpus.citations] == [
        ("1", "2"),
        ("1", "5"),
    ]


def test_the_test_split_is_not_even_fetched_unless_asked_for(tmp_path: Path) -> None:
    site = Site()
    data = Synergy(tmp_path, site.get)
    _ = data.reviews("train", "open")
    assert len(site.asked) == 4  # the listing, and three files of one review
    _ = data.reviews("train", "all")
    assert len(site.asked) == 4
    assert [r.name for r in data.reviews("test", "open")] == ["Moran_2020"]
    assert len(site.asked) == 7


def test_a_damaged_file_is_refused(tmp_path: Path) -> None:
    site = Site()
    site.files["access/datafile/1"] += b"x"
    with pytest.raises(ValueError, match=r"labels.csv \(1\) came damaged"):
        _ = Synergy(tmp_path, site.get).reviews("train", "open")
    assert not list(tmp_path.rglob("Clark_2021*"))


def test_a_folder_name_that_is_a_path_is_passed_over(tmp_path: Path) -> None:
    site = Site()
    site.add("plus/..", "labels.csv", b"")
    assert len(Synergy(tmp_path, site.get).reviews("train", "open")) == 1
