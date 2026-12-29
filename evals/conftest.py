from __future__ import annotations

import pytest

from evals.simulation import Corpus, Review
from evals.support import paper


@pytest.fixture
def review() -> Review:
    """Ten included papers on frogs, each citing the one before it, and forty others on
    trains, more cited but without links. The included ones stand last."""
    frogs = [paper(f"in{n}", "frogs and ponds", cites=3) for n in range(10)]
    trains = [paper(f"out{n}", "trains and rails", cites=99) for n in range(40)]
    return Review(
        name="Tiny_2020",
        domain="Life Sciences",
        field="Zoology",
        corpus=Corpus(
            papers=(*trains, *frogs),
            citations=tuple((f"in{n}", f"in{n - 1}") for n in range(1, 10)),
        ),
        included=frozenset(p.id for p in frogs),
    )
