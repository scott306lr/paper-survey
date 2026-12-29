"""How good one screening was, and how sure we are of a median over reviews.

All measures are shares of the papers there were to read, in percent, and leave out the
known ones, as ASReview does.
"""

from __future__ import annotations

from functools import partial
from statistics import fmean, median, quantiles
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from evals.simulation import Run

_RESAMPLES = 2_000


def read_to_find(run: Run, recall: int) -> float:
    """How much was read when `recall` percent of the included papers were found."""
    needed = -(-len(run["found_at"]) * recall // 100)
    return 100 * sorted(run["found_at"])[needed - 1] / run["unread"]


def work_saved(run: Run, recall: int) -> float:
    """Work saved over sampling, WSS@recall: how much less was read than a random order
    needs on average for that recall (Cohen et al. 2006, doi 10.1197/jamia.M1929)."""
    return recall - read_to_find(run, recall)


def found_after(run: Run, read: int) -> float:
    """How much was found after reading `read` percent. ASReview calls it RRF@read."""
    depth = run["unread"] * read // 100
    return 100 * sum(n <= depth for n in run["found_at"]) / len(run["found_at"])


def time_to_discovery(run: Run) -> float:
    """How much is read, on average over the included papers, until one is found: the
    ATD of Ferdinands et al. 2023 (doi 10.1186/s13643-023-02257-7), for one run."""
    return 100 * fmean(run["found_at"]) / run["unread"]


class Measure(NamedTuple):
    name: str
    of: Callable[[Run], float]
    less_is_better: bool


READ = Measure("read to 95%", partial(read_to_find, recall=95), less_is_better=True)
ATD = Measure("ATD", time_to_discovery, less_is_better=True)
MEASURES = (
    READ,
    Measure("WSS@95", partial(work_saved, recall=95), less_is_better=False),
    Measure("recall@10", partial(found_after, read=10), less_is_better=False),
    Measure("recall@20", partial(found_after, read=20), less_is_better=False),
    ATD,
)


def median_interval(values: Sequence[float]) -> tuple[float, float]:
    """The 95% interval of the median, from drawing the values again (percentile
    bootstrap). Always the same for the same values."""
    n = len(values)
    drawn = np.random.default_rng(0).integers(0, n, (_RESAMPLES, n))
    rows = drawn.tolist()
    medians = [median([values[i] for i in row]) for row in rows]
    of_forty = quantiles(medians, n=40, method="inclusive")
    return of_forty[0], of_forty[-1]
