"""SYNERGY+: systematic reviews with the experts' decision on every record.

van der Kuil et al. 2026, doi 10.5281/zenodo.23687208. The data is version 4.0 of
doi 10.34894/DDCVCV (CC0). It is fetched from there and not through the package
`synergy-dataset`, as that one keeps its downloads as pickles, which run code when they
are read. What makes the official benchmark is taken from version 2.3 of the package
(github.com/asreview/synergy-dataset-py at commit 34375b68771f): which records count,
how many included ones a review needs, and the split.

What is downloaded is only ever parsed as JSON and CSV, and what an order may use of it
is kept in ~/.cache/paper-survey-evals.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import re
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypedDict, cast

from evals.simulation import Corpus, Paper, Review

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterator, Mapping
    from http.client import HTTPResponse

_log = logging.getLogger(__name__)

VERSION = "4.0"
# Of what is kept of it. Raise this when `_Kept` changes, or how `_fetch` fills it, and
# the data is fetched anew.
_FORMAT = 1
CACHE = Path.home() / ".cache" / "paper-survey-evals"
_DOWNLOADS = 4  # at a time, to be polite

Split = Literal["train", "test"]
# Which records of a review: the open-access ones that have an abstract, which are the
# official benchmark, or all that the experts saw. The rest have only a title here.
Records = Literal["open", "all"]

# synergy_dataset/splits.py
_TEST = frozenset(
    {
        "Abgaz_2023",
        "Attai_2022",
        "Boersma-van_Dam_2024",
        "Bos_2018",
        "Bosch_2021",
        "Chakraborty_2023",
        "Chueca_2023",
        "Donners_2021",
        "Eggmann_2023",
        "Hall_2011",
        "Harms_2024",
        "Kerschbaumer_2024b",
        "Lewowski_2021",
        "Menon_2022",
        "Moran_2020",
        "Parodis_2023b",
        "Roberts_2021",
        "Seghers_2022",
        "Theobald_2021",
        "Toffalini_2021",
        "Tumkaya_2018",
        "Walker_2018",
        "van_der_Waal_2022",
    }
)
# synergy_dataset/base.py
_MIN_INCLUDED = 3
_MIN_WORDS, _MIN_CHARACTERS = 20, 100  # of an abstract; one of them is enough

# Small train reviews from every domain, with many and with few links, for a quick look.
# Chosen by those and their size, before any order was run.
QUICK = (
    "Bech_2019",
    "Cozim-Melges_2024",
    "Endedijk_2021",
    "Fong_2021",
    "Greca_2023",
    "Maciel_2024",
    "Marques_2021",
    "Mejean_2024",
    "Muthu_2020",
    "Oud_2018",
    "Ramiro_2015",
    "Sanchez-Acedo_2023",
    "Sep_2021",
    "Zakeri-Nasrabadi_2023a",
    "van_der_Valk_2021",
)


# -- what the site sends, and what is kept of it -------------------------------------
class _File(TypedDict):
    id: int
    filename: str
    checksum: dict[str, str]


class _Entry(TypedDict, total=False):
    directoryLabel: str
    dataFile: _File


class _Listing(TypedDict):
    data: dict[str, list[_Entry]]


class _Topic(TypedDict):
    domain: dict[str, str]
    field: dict[str, str]


class _Publication(TypedDict):
    primary_topic: _Topic | None


class _Work(TypedDict):
    """A work as OpenAlex describes it, with the abstract as SYNERGY+ cleaned it."""

    id: str
    title: str | None
    publication_year: int | None
    cited_by_count: int
    referenced_works: list[str] | None
    open_access: dict[str, object] | None
    abstract_inverted_index_cleaned: dict[str, list[int]] | None


class _Record(TypedDict):
    id: str
    title: str
    abstract: str
    year: int | None
    cites: int
    references: list[str]  # only those in the review
    included: bool
    open: bool  # whether it is part of the official benchmark


class _Kept(TypedDict):
    domain: str
    field: str
    records: list[_Record]


def _get(path: str) -> bytes:
    with cast(
        "HTTPResponse",
        urllib.request.urlopen(f"https://dataverse.nl/api/{path}", timeout=120),
    ) as answer:
        return answer.read()


def _write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_suffix(".tmp")
    _ = unfinished.write_bytes(content)
    _ = unfinished.replace(path)


def _works(archive: bytes) -> Iterator[_Work]:
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        for name in z.namelist():
            yield from cast("list[_Work]", json.loads(z.read(name)))


def _abstract(index: dict[str, list[int]] | None) -> str:
    placed = sorted((n, word) for word, places in (index or {}).items() for n in places)
    return " ".join(word for _, word in placed)


def _is_open(work: _Work, abstract: str) -> bool:
    """`Dataset.iter` in synergy_dataset/base.py."""
    enough = len(abstract.split()) >= _MIN_WORDS or len(abstract) >= _MIN_CHARACTERS
    return bool((work["open_access"] or {}).get("is_oa")) and enough


def _records(works: Collection[_Work], labels: Mapping[str, bool]) -> list[_Record]:
    """The records of a review. The labels say which are included, by the id of the work
    in lower case, as SYNERGY+ writes it there. Every work must have one."""
    ids = {work["id"] for work in works}
    out: list[_Record] = []
    for work in works:
        abstract = _abstract(work["abstract_inverted_index_cleaned"])
        out.append(
            {
                "id": work["id"],
                "title": work["title"] or "",
                "abstract": abstract,
                "year": work["publication_year"],
                "cites": work["cited_by_count"],
                "references": sorted(ids.intersection(work["referenced_works"] or ())),
                "included": labels[work["id"].lower()],
                "open": _is_open(work, abstract),
            }
        )
    return out


class Synergy:
    """The dataset, as far as it was used before in this folder, and the site."""

    def __init__(
        self, folder: Path = CACHE, get: Callable[[str], bytes] = _get
    ) -> None:
        self._folder: Path = folder / f"synergy-plus-{VERSION}-format-{_FORMAT}"
        self._get: Callable[[str], bytes] = get

    def reviews(
        self, split: Split, which: Records, only: Collection[str] = ()
    ) -> list[Review]:
        """The reviews of a split, or `only` these of it, without those that have too
        few included records. Downloads those that are not there yet, and no others."""
        files = self._files()
        names = sorted(
            name
            for name in files
            if (name in _TEST) == (split == "test") and (not only or name in only)
        )
        missing = [name for name in names if not self._path(name).is_file()]
        if missing:
            _log.info("downloading %d reviews to %s", len(missing), self._folder)
        with ThreadPoolExecutor(_DOWNLOADS) as pool:
            for job in [pool.submit(self._fetch, n, files[n]) for n in missing]:
                job.result()
        loaded = (self._load(name, which) for name in names)
        return [r for r in loaded if len(r.included) >= _MIN_INCLUDED]

    def _path(self, name: str) -> Path:
        return self._folder / f"{name}.json"

    def _files(self) -> dict[str, dict[str, _File]]:
        """The files of every review, by their names."""
        listing = self._path("files of the site")
        if not listing.is_file():
            doi = "persistentId=doi:10.34894/DDCVCV"
            sent = self._get(f"datasets/:persistentId/versions/{VERSION}?{doi}")
            _write(listing, sent)
        entries = cast("_Listing", json.loads(listing.read_bytes()))["data"]["files"]
        reviews: dict[str, dict[str, _File]] = {}
        for entry in entries:
            name = entry.get("directoryLabel", "").rpartition("/")[2]
            # The name is to name a file here, so it must not be a path.
            if re.fullmatch(r"[\w-]+", name) and "dataFile" in entry:
                file = entry["dataFile"]
                reviews.setdefault(name, {})[file["filename"]] = file
        return reviews

    def _download(self, file: _File) -> bytes:
        content = self._get(f"access/datafile/{file['id']}")
        came = hashlib.sha1(content, usedforsecurity=False).hexdigest()
        if came != file["checksum"]["value"]:
            msg = f"{file['filename']} ({file['id']}) came damaged: run this again"
            raise ValueError(msg)
        return content

    def _fetch(self, name: str, files: Mapping[str, _File]) -> None:
        about = self._download(files["metadata_publication.json"])
        topic = cast("_Publication", json.loads(about))["primary_topic"]
        sheet = self._download(files["labels.csv"]).decode("utf-8")
        labels = {
            row["openalex_id"].lower(): row["label_included"] == "1"
            for row in csv.DictReader(io.StringIO(sheet, newline=""))
        }
        works = {
            work["id"]: work
            for filename, file in sorted(files.items())
            if filename.startswith("works_")
            for work in _works(self._download(file))
        }
        kept: _Kept = {
            "domain": topic["domain"]["display_name"] if topic else "",
            "field": topic["field"]["display_name"] if topic else "",
            "records": _records(works.values(), labels),
        }
        _write(self._path(name), json.dumps(kept).encode())
        _log.info("  %s", name)

    def _load(self, name: str, which: Records) -> Review:
        kept = cast("_Kept", json.loads(self._path(name).read_bytes()))
        of_review = [r for r in kept["records"] if r["open"] or which == "all"]
        ids = {r["id"] for r in of_review}
        return Review(
            name=name,
            domain=kept["domain"],
            field=kept["field"],
            corpus=Corpus(
                papers=tuple(
                    Paper(r["id"], r["title"], r["abstract"], r["year"], r["cites"])
                    for r in of_review
                ),
                citations=tuple(
                    (r["id"], cited)
                    for r in of_review
                    for cited in r["references"]
                    if cited in ids and cited != r["id"]
                ),
            ),
            included=frozenset(r["id"] for r in of_review if r["included"]),
        )
