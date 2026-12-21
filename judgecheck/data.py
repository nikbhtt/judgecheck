"""Load pairwise judge verdicts.

One JSON object per line:

    {"item": "q17", "first": "model-a", "second": "model-b",
     "first_len": 182, "second_len": 95,            # or first_text / second_text
     "winner": "first" | "second" | "tie",
     "human": "model-a" | "model-b" | "tie",        # optional reference label
     "judge": "model-a"}                            # optional: which model was the judge

To measure position bias, judge each pair twice with the order swapped.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


class DataError(ValueError):
    pass


@dataclass(frozen=True)
class Verdict:
    item: str
    first: str
    second: str
    first_len: int
    second_len: int
    winner: str  # first | second | tie
    human: str | None = None  # system name or "tie"
    judge: str | None = None
    line: int = 0

    @property
    def winner_system(self) -> str:
        return {"first": self.first, "second": self.second}.get(self.winner, "tie")

    @property
    def pair(self) -> tuple[str, str, str]:
        a, b = sorted((self.first, self.second))
        return (self.item, a, b)


def _length(row: dict, side: str) -> int:
    if row.get(f"{side}_len") is not None:
        n = row[f"{side}_len"]
        if not isinstance(n, int) or isinstance(n, bool) or n < 0:
            raise DataError(f"{side}_len must be a non-negative integer")
        return n
    text = row.get(f"{side}_text")
    if isinstance(text, str):
        return len(text.split())
    raise DataError(f"need {side}_len or {side}_text")


def load(path: str | Path) -> list[Verdict]:
    out: list[Verdict] = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as e:
            raise DataError(f"line {n}: not valid JSON ({e.msg})") from None
        try:
            item, first, second = str(row["item"]), str(row["first"]), str(row["second"])
        except KeyError as e:
            raise DataError(f"line {n}: missing {e.args[0]}") from None
        if first == second:
            raise DataError(f"line {n}: first and second are the same system")
        winner = str(row.get("winner", "")).lower()
        if winner not in ("first", "second", "tie"):
            raise DataError(f"line {n}: winner must be first, second or tie")
        human = row.get("human")
        if human is not None and human not in (first, second, "tie"):
            raise DataError(f"line {n}: human must be {first!r}, {second!r} or 'tie'")
        try:
            fl, sl = _length(row, "first"), _length(row, "second")
        except DataError as e:
            raise DataError(f"line {n}: {e}") from None
        out.append(Verdict(item, first, second, fl, sl, winner, human, row.get("judge"), n))
    if not out:
        raise DataError("no verdicts in the file")
    return out
