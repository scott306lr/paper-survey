from __future__ import annotations

import pytest

from evals.measures import (
    found_after,
    median_interval,
    read_to_find,
    time_to_discovery,
    work_saved,
)
from evals.simulation import Run


def run(labels: list[int]) -> Run:
    """A screening, by the label of each paper in the order they were read."""
    return Run(
        unread=len(labels), found_at=[n for n, yes in enumerate(labels, 1) if yes]
    )


# The first two are test cases of ASReview Insights, tests/test_metrics.py in
# github.com/asreview/asreview-insights at commit c48b781c9f64.
def test_recall_is_what_asreview_computes() -> None:
    assert found_after(run([1, 1, 1, 0]), 50) == pytest.approx(66.666667)
    assert found_after(run([1, 1, 1, 0]), 100) == 100
    assert found_after(run([1, 1, 1, 0]), 20) == 0


def test_time_to_discovery_is_the_mean_rank_that_asreview_computes() -> None:
    labels = [1, 1, 0, 1]  # found at 1, 2 and 4
    assert time_to_discovery(run(labels)) == pytest.approx(100 * (1 + 2 + 4) / 3 / 4)


def test_work_saved_is_the_share_left_unread_less_the_recall_given_up() -> None:
    # The 19th of 20 is found at 40 of 100. Cohen et al. 2006 define WSS@95 as
    # (TN + FN) / N - 0.05: here 60 / 100 - 0.05.
    labels = [1] * 18 + [0] * 21 + [1] + [0] * 59 + [1]
    assert read_to_find(run(labels), 95) == 40
    assert work_saved(run(labels), 95) == 55


def test_ninety_five_percent_of_a_few_papers_is_all_of_them() -> None:
    assert read_to_find(run([1] * 9 + [0] * 10 + [1]), 95) == 100
    assert read_to_find(run([1] * 19 + [0] * 20 + [1]), 95) == 100 * 19 / 40


def test_the_interval_of_a_median_is_that_of_the_order_statistics() -> None:
    # Of 1 to 100, the binomial interval of the median is from the 40th to the 61st.
    low, high = median_interval([float(n) for n in range(1, 101)])
    assert low == pytest.approx(40.5, abs=1.5)
    assert high == pytest.approx(60.5, abs=1.5)
    assert median_interval([7.0, 7.0, 7.0]) == (7, 7)
