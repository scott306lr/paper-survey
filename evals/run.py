"""Measure orders on reviews, side by side in processes."""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import TYPE_CHECKING

from evals import orders, program
from evals.report import Results, screened
from evals.simulation import BATCHES, KNOWN, SIMULATION, Review, Run, screen

if TYPE_CHECKING:
    from collections.abc import Sequence

    from evals.simulation import MakeOrder

_log = logging.getLogger(__name__)

PROGRAM = "program"
ORDERS: dict[str, MakeOrder] = {
    PROGRAM: program.ProgramOrder,
    "random": orders.by_chance,
    "citation count": orders.by_citations,
    "ASReview SVM": orders.asreview_svm,
    "ASReview NB": orders.asreview_nb,
}
MOST_WORKERS = 16  # the machine is shared
_NEWS = 100  # runs between two lines of progress


def _screen(review: Review, order: str, start: int) -> Run:
    return screen(review, ORDERS[order], start)


def measure(
    data: str,
    reviews: Sequence[Review],
    names: Sequence[str],
    starts: int,
    workers: int,
) -> Results:
    """Screen every review in every order, from every start."""
    version = program.version()
    with ProcessPoolExecutor(min(workers, MOST_WORKERS)) as pool:
        jobs = {
            (review.name, name, start): pool.submit(_screen, review, name, start)
            # The largest first, so that none is left to run alone at the end.
            for review in sorted(reviews, key=lambda r: -len(r.corpus.papers))
            for name in names
            for start in range(starts)
        }
        try:
            for n, job in enumerate(as_completed(jobs.values()), 1):
                _ = job.result()
                if n % _NEWS == 0:
                    _log.info("%d of %d runs", n, len(jobs))
        finally:
            pool.shutdown(cancel_futures=True)  # when one failed, the rest is no use
    return {
        "program": version,
        "data": data,
        "protocol": {
            "starts": starts,
            "papers known": KNOWN,
            "batches": BATCHES,
            "simulation": SIMULATION,
        },
        "reviews": [
            screened(
                review,
                {
                    name: [jobs[review.name, name, n].result() for n in range(starts)]
                    for name in names
                },
            )
            for review in reviews
        ],
    }
