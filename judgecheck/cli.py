"""judgecheck VERDICTS.jsonl [--md R.md] [--json R.json]"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .audit import Settings, audit
from .data import DataError, load
from .report import to_json, to_markdown


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="judgecheck", description="Audit an LLM-as-judge from its pairwise verdicts.")
    p.add_argument("verdicts", help="JSON Lines file of pairwise verdicts")
    p.add_argument("--md")
    p.add_argument("--json")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--min-effect", type=float, default=0.10)
    p.add_argument("--length-ratio", type=float, default=1.2)
    p.add_argument("--min-consistency", type=float, default=0.80)
    p.add_argument("--min-kappa", type=float, default=0.60)
    a = p.parse_args(argv)
    try:
        vs = load(a.verdicts)
    except (DataError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    r = audit(vs, Settings(a.alpha, a.min_effect, a.length_ratio, a.min_consistency, a.min_kappa))
    md = to_markdown(r)
    if a.md:
        Path(a.md).write_text(md, encoding="utf-8")
    if a.json:
        Path(a.json).write_text(to_json(r), encoding="utf-8")
    print(md)
    return 1 if r.failed else 0


if __name__ == "__main__":
    sys.exit(main())
