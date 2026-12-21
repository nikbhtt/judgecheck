import json
import math
from pathlib import Path

import pytest

from judgecheck.audit import Settings, audit, consistency, length_bias, leaderboard, position_bias
from judgecheck.cli import main
from judgecheck.data import DataError, Verdict, load
from judgecheck.stats import binom_two_sided, bootstrap, cohen_kappa

EX = Path(__file__).resolve().parent.parent / "examples"


def V(item, first, second, winner, fl=100, sl=100, human=None, judge=None):
    return Verdict(item, first, second, fl, sl, winner, human, judge)


def test_binomial_matches_known_values():
    assert binom_two_sided(5, 10) == pytest.approx(1.0)
    assert binom_two_sided(9, 10) == pytest.approx(22 / 1024)  # 0,1,9,10 successes
    assert binom_two_sided(0, 0) == 1.0


def test_kappa_and_bootstrap():
    assert cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == pytest.approx(0.0)
    lo, hi = bootstrap([1.0] * 8 + [0.0] * 2, reps=500)
    assert 0.4 < lo <= 0.8 <= hi <= 1.0


def test_position_bias_counts_decisive_only():
    vs = [V("q1", "a", "b", "first"), V("q2", "a", "b", "first"), V("q3", "b", "a", "second"), V("q4", "a", "b", "tie")]
    p = position_bias(vs)
    assert (p["decisive"], p["first_wins"], p["ties"]) == (3, 2, 1)


def test_consistency_detects_same_slot_wins():
    vs = [V("q1", "a", "b", "first"), V("q1", "b", "a", "first"),    # slot bias: flips winner
          V("q2", "a", "b", "first"), V("q2", "b", "a", "second"),   # consistent: a both times
          V("q3", "a", "b", "tie"), V("q3", "b", "a", "tie")]        # consistent tie
    c = consistency(vs)
    assert (c["pairs"], c["consistent"], c["flips"], c["same_slot_wins"]) == (3, 2, 1, 1)
    assert math.isclose(c["rate"], 2 / 3)


def test_length_bias_compares_with_humans():
    vs = [V(f"q{i}", "a", "b", "first", fl=300, sl=100, human="b") for i in range(8)]
    vs += [V("q9", "a", "b", "second", fl=300, sl=100, human="a"), V("q10", "a", "b", "first", fl=105, sl=100, human="a")]
    L = length_bias(vs, 1.2)
    assert L["compared"] == 9 and L["longer_wins"] == 8
    assert L["human_longer_rate"] == pytest.approx(1 / 9)


def test_order_consistent_leaderboard_turns_slot_wins_into_ties():
    vs = []
    for i in range(10):
        vs += [V(f"q{i}", "a", "b", "first"), V(f"q{i}", "b", "a", "first")]
    lb = leaderboard(vs)
    assert {r["system"]: r["win_rate"] for r in lb["order_consistent"]} == {"a": 0.5, "b": 0.5}


def test_audit_flags_position_and_passes_balanced_judge():
    biased = []
    for i in range(30):
        biased += [V(f"q{i}", "a", "b", "first", human="a"), V(f"q{i}", "b", "a", "first", human="a")]
    r = audit(biased)
    assert r.failed and {f.check for f in r.findings if f.level == "FAIL"} >= {"position", "consistency"}
    fair = []
    for i in range(30):
        w = "a" if i % 2 else "b"
        fair += [V(f"q{i}", "a", "b", "first" if w == "a" else "second", human=w),
                 V(f"q{i}", "b", "a", "second" if w == "a" else "first", human=w)]
    r = audit(fair, Settings())
    assert not r.failed and r.human["kappa"] == pytest.approx(1.0)


def test_self_preference_warning():
    vs = [V(f"q{i}", "judge-m", "other", "first", human="other" if i % 2 else "judge-m", judge="judge-m") for i in range(20)]
    r = audit(vs)
    sp = r.self_pref[0]
    assert sp["judge_own_win_rate"] == 1.0 and sp["human_win_rate"] == 0.5
    assert any(f.check == "self-preference" for f in r.findings)


def test_load_validates_rows(tmp_path):
    p = tmp_path / "v.jsonl"
    p.write_text(json.dumps({"item": "q", "first": "a", "second": "b", "first_text": "one two", "second_len": 5, "winner": "first"}) + "\n")
    v = load(p)[0]
    assert v.first_len == 2 and v.winner_system == "a"
    for bad, msg in (({"item": "q", "first": "a", "second": "a", "first_len": 1, "second_len": 1, "winner": "first"}, "same system"),
                     ({"item": "q", "first": "a", "second": "b", "first_len": 1, "second_len": 1, "winner": "A"}, "winner must"),
                     ({"item": "q", "first": "a", "second": "b", "first_len": 1, "second_len": 1, "winner": "tie", "human": "c"}, "human must"),
                     ({"item": "q", "first": "a", "second": "b", "winner": "tie"}, "first_len or first_text")):
        p.write_text(json.dumps(bad) + "\n")
        with pytest.raises(DataError, match=msg):
            load(p)


def test_cli_examples(tmp_path, capsys):
    js = tmp_path / "r.json"
    assert main([str(EX / "biased-judge.jsonl"), "--json", str(js)]) == 1
    d = json.loads(js.read_text())
    fails = {f["check"] for f in d["findings"] if f["level"] == "FAIL"}
    assert fails == {"position", "consistency", "length", "winner"}
    assert d["leaderboard"]["human"][0]["system"] == "bot-v2"
    assert main([str(EX / "fair-judge.jsonl")]) == 0
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{oops\n")
    assert main([str(bad)]) == 2
