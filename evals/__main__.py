"""The command line: `uv run python -m evals quick`. See README.md."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

from evals import program, synergy
from evals.report import Results, compare, report
from evals.run import MOST_WORKERS, ORDERS, PROGRAM, measure

if TYPE_CHECKING:
    from collections.abc import Sequence

_QUICK_STARTS, _FULL_STARTS = 3, 5


class _Args(Protocol):
    command: str
    split: synergy.Split
    records: synergy.Records
    dir: Path
    old: Path
    new: Path
    order: list[str]
    compared: str
    starts: int
    workers: int
    out: Path | None


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m evals", description=__doc__)
    commands = ap.add_subparsers(dest="command", required=True)
    runs = {
        "quick": ("a few small reviews of the train split", _QUICK_STARTS),
        "full": ("a whole split", _FULL_STARTS),
        "folder": ("a survey of yours, which is only read", _FULL_STARTS),
    }
    for name, (what, starts) in runs.items():
        p = commands.add_parser(name, help=f"screen {what}")
        _ = p.add_argument("--starts", type=int, default=starts, help="per review")
        _ = p.add_argument("--workers", type=int, default=MOST_WORKERS)
        _ = p.add_argument(
            "--order",
            action="append",
            choices=list(ORDERS),
            default=[],
            help="only this one; can be repeated",
        )
        _ = p.add_argument("--out", type=Path, help="the file for the results")
        if name == "folder":
            _ = p.add_argument("dir", type=Path)
        else:
            _ = p.add_argument(
                "--records",
                choices=["open", "all"],
                default="open",
                help="all: also those without an abstract",
            )
    full = commands.choices["full"]
    _ = full.add_argument(
        "--split",
        choices=["train", "test"],
        default="train",
        help="test: for final numbers only, never to choose a design",
    )
    p = commands.add_parser("compare", help="compare two files of results")
    _ = p.add_argument("old", type=Path)
    _ = p.add_argument("new", type=Path)
    _ = p.add_argument(
        "--order", dest="compared", choices=list(ORDERS), default=PROGRAM
    )
    return ap


def _read(path: Path) -> Results:
    return cast("Results", json.loads(path.read_text(encoding="utf-8")))


def main(argv: Sequence[str]) -> int:
    args = cast("_Args", cast("object", parser().parse_args(argv)))
    if args.command == "compare":
        text = compare(_read(args.old), _read(args.new), args.compared)
        _ = sys.stdout.write(text + "\n")
        return 0
    names = args.order or list(ORDERS)
    if args.command == "folder":
        reviews = [program.read_survey(args.dir)]
        data = f"survey {reviews[0].name}"
    elif args.command == "quick":
        reviews = synergy.Synergy().reviews("train", args.records, synergy.QUICK)
        data = f"SYNERGY+ {synergy.VERSION} quick, {args.records} records"
    else:
        reviews = synergy.Synergy().reviews(args.split, args.records)
        data = f"SYNERGY+ {synergy.VERSION} {args.split}, {args.records} records"
    results = measure(data, reviews, names, args.starts, args.workers)
    # The time keeps apart what the rest does not, such as two changes not committed.
    when = time.strftime("%Y%m%d-%H%M%S")
    label = "-".join([data, *args.order, results["program"], when])
    slug = "-".join(label.replace("+", " plus ").replace(",", "").split()).lower()
    out = args.out or synergy.CACHE / "results" / f"{slug}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    _ = out.write_text(json.dumps(results), encoding="utf-8")
    _ = sys.stdout.write(f"{report(results, PROGRAM)}\n\nResults: {out}\n")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    raise SystemExit(main(sys.argv[1:]))
