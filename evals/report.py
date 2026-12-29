"""What was measured, as a file that can be compared with another one, and as tables."""

from __future__ import annotations

from collections import Counter
from statistics import fmean, median, quantiles
from typing import TYPE_CHECKING, TypedDict

from evals.measures import ATD, MEASURES, READ, Measure, median_interval

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from evals.simulation import Review, Run


class Screened(TypedDict):
    """One review, and its runs by order: a run per start, the same starts for all."""

    name: str
    domain: str
    field: str
    papers: int
    included: int
    linked: float
    digest: str  # of its papers, citations and labels
    runs: dict[str, list[Run]]


class Results(TypedDict):
    program: str  # the version that was measured
    data: str
    protocol: dict[str, int]  # how it was simulated
    reviews: list[Screened]


def screened(review: Review, runs: Mapping[str, list[Run]]) -> Screened:
    return {
        "name": review.name,
        "domain": review.domain,
        "field": review.field,
        "papers": len(review.corpus.papers),
        "included": len(review.included),
        "linked": review.linked,
        "digest": review.digest,
        "runs": dict(runs),
    }


def _value(review: Screened, order: str, measure: Measure) -> float:
    """The mean of a measure over the starts."""
    return fmean(measure.of(run) for run in review["runs"][order])


# Links can only find an included paper that has one, so results are split by that.
_LINKS: tuple[tuple[str, Callable[[float], bool]], ...] = (
    ("no included paper linked to another", lambda linked: linked == 0),
    ("less than half of them linked", lambda linked: 0 < linked < _HALF),
    ("half or more linked", lambda linked: linked >= _HALF),
)
_HALF = 0.5


def _groups(reviews: Sequence[Screened]) -> list[tuple[str, list[Screened]]]:
    """All reviews, then by the links between included papers, then by subject."""
    groups = [("all reviews", list(reviews))]
    groups += [(name, [r for r in reviews if of(r["linked"])]) for name, of in _LINKS]
    domains = Counter(r["domain"] for r in reviews if r["domain"])
    for domain, _ in domains.most_common():
        groups.append((domain, [r for r in reviews if r["domain"] == domain]))
    computing = [r for r in reviews if r["field"] == "Computer Science"]
    return [*groups, ("field Computer Science", computing)]


def _table(title: str, head: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [head, ["---", *("---:" for _ in head[1:])], *rows]
    return "\n".join([f"{title}\n", *(f"| {' | '.join(line)} |" for line in lines)])


def _middle(values: Sequence[float]) -> str:
    """The median, and how sure it is when there are several values."""
    if not values:
        return "-"
    if len(values) == 1:
        return f"{values[0]:.1f}"
    low, high = median_interval(values)
    return f"{median(values):.1f} [{low:.1f}, {high:.1f}]"


def _spread(values: Sequence[float]) -> str:
    low, _, high = quantiles(values, n=4, method="inclusive")
    return f"{low:.1f} to {high:.1f}"


def _paired(ours: Sequence[float], theirs: Sequence[float], measure: Measure) -> str:
    """The median of the differences, and which was better how often."""
    gains = [a - b for a, b in zip(ours, theirs, strict=True)]
    up, down = sum(g > 0 for g in gains), sum(g < 0 for g in gains)
    better, worse = (down, up) if measure.less_is_better else (up, down)
    return f"{_middle(gains)} {better}:{worse}"


_INTERVAL = "median over reviews [95% interval of it]"
_CHANGE = f"{_INTERVAL} better:worse"


def report(results: Results, ours: str) -> str:
    """What was measured, in Markdown. `ours` is the order to hold against the others,
    when there are any."""
    reviews = results["reviews"]
    orders = list(reviews[0]["runs"])

    def of(some: Sequence[Screened], order: str, measure: Measure) -> list[float]:
        return [_value(r, order, measure) for r in some]

    names = [m.name for m in MEASURES]
    protocol = ", ".join(f"{what} {n}" for what, n in results["protocol"].items())
    papers, included = (
        sum(r[what] for r in reviews) for what in ("papers", "included")
    )
    about = (
        f"Program {results['program']} on {results['data']}. {len(reviews)} review(s)"
    )
    parts = [
        f"{about} of {papers} papers, {included} of them included. {protocol}.",
        _table(
            f"In % of the papers to read, {_INTERVAL}:",
            ["order", *names],
            [[o, *(_middle(of(reviews, o, m)) for m in MEASURES)] for o in orders],
        ),
    ]
    if len(reviews) > 1:
        spread = [[o, *(_spread(of(reviews, o, m)) for m in MEASURES)] for o in orders]
        parts.append(
            _table(
                "What the middle half of the reviews has:", ["order", *names], spread
            )
        )
        parts += [
            _table(
                f"{measure.name}, {_INTERVAL}:",
                ["reviews", "n", *orders],
                [
                    [
                        name,
                        str(len(some)),
                        *(_middle(of(some, o, measure)) for o in orders),
                    ]
                    for name, some in _groups(reviews)
                ],
            )
            for measure in (READ, ATD)
        ]
    if others := [o for o in orders if o != ours and ours in orders]:
        parts.append(
            _table(
                f"{ours} less another order, {_CHANGE}, in reviews:",
                [f"{ours} less", *names],
                [
                    [
                        o,
                        *(
                            _paired(of(reviews, ours, m), of(reviews, o, m), m)
                            for m in MEASURES
                        ),
                    ]
                    for o in others
                ],
            )
        )
    return "\n\n".join(parts)


def compare(old: Results, new: Results, order: str) -> str:
    """What `new` changed in an order, review by review, in Markdown."""
    for what in ("data", "protocol"):
        if old[what] != new[what]:
            msg = f"not the same {what}, so no pairs: {old[what]} and {new[what]}"
            raise ValueError(msg)
    was = {r["name"]: r for r in old["reviews"]}
    now = {r["name"]: r["digest"] for r in new["reviews"]}
    if now != {name: r["digest"] for name, r in was.items()}:
        msg = "not the same papers and labels in both"
        raise ValueError(msg)

    for results in (old, new):
        if order not in (has := list(results["reviews"][0]["runs"])):
            msg = f"{results['program']} was measured without {order}: only {has}"
            raise ValueError(msg)

    def row(name: str, some: Sequence[Screened], measure: Measure) -> list[str]:
        ours = [_value(r, order, measure) for r in some]
        theirs = [_value(was[r["name"]], order, measure) for r in some]
        change = _paired(ours, theirs, measure)
        return [name, str(len(some)), _middle(theirs), _middle(ours), change]

    head = ["n", old["program"], new["program"], "change"]
    return "\n\n".join(
        [
            _table(
                f"{order} on {new['data']}, {_CHANGE}, in reviews:",
                ["measure", *head],
                [row(m.name, new["reviews"], m) for m in MEASURES],
            ),
            *(
                _table(
                    f"{measure.name}:",
                    ["reviews", *head],
                    [
                        row(name, some, measure)
                        for name, some in _groups(new["reviews"])
                    ],
                )
                for measure in (READ, ATD)
            ),
        ]
    )
