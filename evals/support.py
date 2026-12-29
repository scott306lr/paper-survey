"""What the tests share."""

from __future__ import annotations

from evals.simulation import Paper


def paper(pid: str, about: str, cites: int = 5) -> Paper:
    return Paper(pid, f"{about} {pid}", f"A study of {about}, {pid}.", 2020, cites)
