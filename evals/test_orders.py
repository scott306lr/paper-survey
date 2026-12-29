"""The text models, against what ASReview 3.3 itself gives for the same few papers.

Its scores are those of `ActiveLearningCycle.from_meta(get_ai_config(NAME)["value"])`,
fitted on the papers READ, with scikit-learn 1.10.0."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from evals.orders import elas_u3, elas_u5

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from evals.orders import Score

TEXTS = [
    "Frogs in cold ponds Frogs live in ponds and in rivers.",
    "Trains on cold rails Trains run on rails in winter.",
    "Fish of the rivers Fish live in rivers and lakes.",
    "Rails along rivers Trains follow rivers and lakes.",
    "Winter ponds Ponds freeze in winter and frogs sleep.",
    "Lakes and trains A train by the lakes in winter.",
    "Toads and frogs Toads live near ponds.",
    "Cold winter Winter is cold and long.",
    "Rivers Rivers run to lakes.",
    "Sleep Animals sleep in winter.",
    "Bridges Bridges carry rails and trains over rivers.",
    "Newts Newts live in cold ponds and lakes.",
]
READ = {0: True, 1: False, 2: True, 3: False, 7: False}


@pytest.mark.parametrize(
    ("model", "scores"),
    [
        (
            elas_u5,
            [
                0.237361,
                0.134480,
                0.236906,
                0.153071,
                0.158336,
                0.151673,
                0.158139,
                0.136328,
                0.153503,
                0.143632,
                0.144304,
                0.188212,
            ],
        ),
        (
            elas_u3,
            [
                0.616462,
                0.467341,
                0.617550,
                0.518097,
                0.564016,
                0.517068,
                0.580901,
                0.496651,
                0.558138,
                0.530637,
                0.523892,
                0.563935,
            ],
        ),
    ],
)
def test_a_model_scores_as_asreview_does(
    model: Callable[[Sequence[str]], Score], scores: list[float]
) -> None:
    given = model(TEXTS)(list(READ), list(READ.values()))
    assert given == pytest.approx(scores, abs=1e-5)
