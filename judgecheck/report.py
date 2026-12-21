"""Markdown and JSON output."""
from __future__ import annotations

import json
from dataclasses import asdict

from .audit import Report

ICON = {"FAIL": "FAIL", "WARN": "WARN", "OK": "ok", "INFO": "info"}


def to_json(r: Report) -> str:
    d = {k: v for k, v in asdict(r).items()}
    d["failed"] = r.failed
    return json.dumps(d, indent=2)


def _lb(rows: list[dict]) -> str:
    return ", ".join(f"{x['system']} {x['win_rate']:.0%}" for x in rows)


def to_markdown(r: Report) -> str:
    out = ["# LLM judge audit", "", f"{r.n} pairwise verdicts. Result: **{'FAIL' if r.failed else 'PASS'}**.", ""]
    out += [f"- **{ICON[f.level]}** {f.check}: {f.message}" for f in r.findings]
    out += ["", "## Leaderboards (win rate, ties count half)", "",
            f"- As judged: {_lb(r.leaderboard['naive'])}"]
    if r.leaderboard["order_consistent"]:
        out.append(f"- Order-consistent only (a pair counts as a tie unless the winner survives the swap): {_lb(r.leaderboard['order_consistent'])}")
    if "human" in r.leaderboard:
        out.append(f"- Human labels: {_lb(r.leaderboard['human'])}")
    if r.self_pref:
        out += ["", "## Self-preference", ""]
        for e in r.self_pref:
            hum = f", humans {e['human_win_rate']:.0%}" if "human_win_rate" in e else ""
            out.append(f"- {e['judge']}: picks itself {e['judge_own_win_rate']:.0%} of {e['decisive']} decisive verdicts{hum}")
    return "\n".join(out) + "\n"
