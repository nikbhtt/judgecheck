"""Bias and agreement checks for a pairwise LLM judge."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from .data import Verdict
from .stats import binom_two_sided, bootstrap, cohen_kappa


@dataclass
class Settings:
    alpha: float = 0.05            # significance level for the binomial tests
    min_effect: float = 0.10       # ignore biases smaller than 10 points even if significant
    length_ratio: float = 1.2      # answers count as different lengths above this ratio
    min_consistency: float = 0.80  # share of swapped pairs that must keep the same winner
    min_kappa: float = 0.60        # agreement with humans below this is a warning, below 0.4 a failure


@dataclass
class Finding:
    level: str  # FAIL | WARN | OK | INFO
    check: str
    message: str


@dataclass
class Report:
    n: int
    position: dict
    consistency: dict
    length: dict
    human: dict | None
    self_pref: list[dict]
    leaderboard: dict
    findings: list[Finding] = field(default_factory=list)

    @property
    def failed(self) -> bool:
        return any(f.level == "FAIL" for f in self.findings)


def position_bias(vs: list[Verdict]) -> dict:
    dec = [v for v in vs if v.winner != "tie"]
    k = sum(v.winner == "first" for v in dec)
    n = len(dec)
    return {"decisive": n, "first_wins": k, "first_rate": k / n if n else None,
            "ties": len(vs) - n, "p_value": binom_two_sided(k, n)}


def swapped_pairs(vs: list[Verdict]) -> list[tuple[Verdict, Verdict]]:
    """Pair each verdict with the first verdict on the same item and systems in the other order."""
    by: dict[tuple, dict[str, list[Verdict]]] = defaultdict(lambda: {"ab": [], "ba": []})
    for v in vs:
        key = v.pair
        by[key]["ab" if v.first == key[1] else "ba"].append(v)
    out = []
    for d in by.values():
        for x, y in zip(d["ab"], d["ba"]):
            out.append((x, y))
    return out


def consistency(vs: list[Verdict]) -> dict:
    pairs = swapped_pairs(vs)
    same = sum(x.winner_system == y.winner_system for x, y in pairs)
    flips = sum(x.winner != "tie" and y.winner != "tie" and x.winner_system != y.winner_system for x, y in pairs)
    # a "position flip" is the same slot winning both times, which is pure order effect
    slot = sum(x.winner == y.winner and x.winner != "tie" for x, y in pairs)
    n = len(pairs)
    return {"pairs": n, "consistent": same, "rate": same / n if n else None, "flips": flips, "same_slot_wins": slot}


def length_bias(vs: list[Verdict], ratio: float) -> dict:
    rows = [v for v in vs if min(v.first_len, v.second_len) > 0
            and max(v.first_len, v.second_len) / min(v.first_len, v.second_len) >= ratio]
    def longer(v: Verdict) -> str:
        return v.first if v.first_len > v.second_len else v.second
    jd = [v for v in rows if v.winner != "tie"]
    k = sum(v.winner_system == longer(v) for v in jd)
    out = {"compared": len(rows), "decisive": len(jd), "longer_wins": k,
           "longer_rate": k / len(jd) if jd else None, "p_value": binom_two_sided(k, len(jd))}
    hd = [v for v in rows if v.human not in (None, "tie")]
    if hd:
        hk = sum(v.human == longer(v) for v in hd)
        out.update(human_decisive=len(hd), human_longer_rate=hk / len(hd))
    return out


def human_agreement(vs: list[Verdict]) -> dict | None:
    rows = [v for v in vs if v.human is not None]
    if not rows:
        return None
    def canon(v: Verdict, sys_: str) -> str:
        return "tie" if sys_ == "tie" else ("a" if sys_ == v.pair[1] else "b")
    j = [canon(v, v.winner_system) for v in rows]
    h = [canon(v, v.human) for v in rows]
    hits = [1.0 if x == y else 0.0 for x, y in zip(j, h)]
    lo, hi = bootstrap(hits)
    return {"labelled": len(rows), "accuracy": sum(hits) / len(hits), "accuracy_ci95": [lo, hi], "kappa": cohen_kappa(j, h)}


def self_preference(vs: list[Verdict]) -> list[dict]:
    out = []
    for judge in sorted({v.judge for v in vs if v.judge}):
        rows = [v for v in vs if v.judge == judge and judge in (v.first, v.second) and v.winner != "tie"]
        if not rows:
            continue
        rate = sum(v.winner_system == judge for v in rows) / len(rows)
        hrows = [v for v in rows if v.human not in (None, "tie")]
        entry = {"judge": judge, "decisive": len(rows), "judge_own_win_rate": rate}
        if hrows:
            entry["human_win_rate"] = sum(v.human == judge for v in hrows) / len(hrows)
            entry["human_decisive"] = len(hrows)
        out.append(entry)
    return out


def leaderboard(vs: list[Verdict]) -> dict:
    def table(results: list[tuple[str, str, str]]) -> list[dict]:
        w, g = defaultdict(float), defaultdict(int)
        for a, b, win in results:
            g[a] += 1
            g[b] += 1
            if win == "tie":
                w[a] += 0.5
                w[b] += 0.5
            else:
                w[win] += 1
        rows = [{"system": s, "games": g[s], "win_rate": w[s] / g[s]} for s in g]
        return sorted(rows, key=lambda r: (-r["win_rate"], r["system"]))
    naive = table([(v.first, v.second, v.winner_system) for v in vs])
    paired = []
    for x, y in swapped_pairs(vs):
        win = x.winner_system if x.winner_system == y.winner_system else "tie"
        paired.append((x.first, x.second, win))
    out = {"naive": naive, "order_consistent": table(paired) if paired else []}
    seen, hum = set(), []
    for v in vs:  # one human label per item and pair, even when the judge saw the pair twice
        if v.human is not None and v.pair not in seen:
            seen.add(v.pair)
            hum.append((v.first, v.second, v.human))
    if hum:
        out["human"] = table(hum)
    return out


def audit(vs: list[Verdict], s: Settings | None = None) -> Report:
    s = s or Settings()
    r = Report(len(vs), position_bias(vs), consistency(vs), length_bias(vs, s.length_ratio),
               human_agreement(vs), self_preference(vs), leaderboard(vs))
    f = r.findings
    p = r.position
    if p["first_rate"] is not None:
        eff = abs(p["first_rate"] - 0.5)
        if p["p_value"] < s.alpha and eff >= s.min_effect:
            slot = "first" if p["first_rate"] > 0.5 else "second"
            f.append(Finding("FAIL", "position", f"The judge prefers the {slot} answer: first wins {p['first_rate']:.0%} of "
                                                 f"{p['decisive']} decisive verdicts (p={p['p_value']:.3g})."))
        else:
            f.append(Finding("OK", "position", f"First wins {p['first_rate']:.0%} of decisive verdicts (p={p['p_value']:.2g})."))
    c = r.consistency
    if c["pairs"]:
        lvl = "OK" if c["rate"] >= s.min_consistency else "FAIL"
        f.append(Finding(lvl, "consistency", f"{c['rate']:.0%} of {c['pairs']} swapped pairs keep the same winner; "
                                             f"in {c['same_slot_wins']} the same slot won both times."))
    else:
        f.append(Finding("INFO", "consistency", "No pair was judged in both orders; judge each pair twice with the order swapped."))
    L = r.length
    if L["longer_rate"] is not None:
        base = L.get("human_longer_rate", 0.5)
        gap = L["longer_rate"] - base
        ref = "human raters" if "human_longer_rate" in L else "chance"
        if L["p_value"] < s.alpha and gap >= s.min_effect:
            f.append(Finding("FAIL", "length", f"The longer answer wins {L['longer_rate']:.0%} of {L['decisive']} decisive verdicts, "
                                               f"{gap:+.0%} versus {ref} ({base:.0%})."))
        else:
            f.append(Finding("OK", "length", f"Longer answer wins {L['longer_rate']:.0%} ({ref}: {base:.0%})."))
    h = r.human
    if h:
        k = h["kappa"]
        lvl = "OK" if k >= s.min_kappa else ("WARN" if k >= 0.4 else "FAIL")
        f.append(Finding(lvl, "human", f"Agreement with human labels: {h['accuracy']:.0%} (95% CI {h['accuracy_ci95'][0]:.0%}-"
                                       f"{h['accuracy_ci95'][1]:.0%}), Cohen's kappa {k:.2f} on {h['labelled']} verdicts."))
    for e in r.self_pref:
        if "human_win_rate" in e and e["judge_own_win_rate"] - e["human_win_rate"] >= s.min_effect and e["decisive"] >= 10:
            f.append(Finding("WARN", "self-preference", f"Judge {e['judge']} picks itself {e['judge_own_win_rate']:.0%} of the time; "
                                                        f"humans pick it {e['human_win_rate']:.0%}."))
    nv = [x["system"] for x in r.leaderboard["naive"]]
    oc = [x["system"] for x in r.leaderboard["order_consistent"]]
    if oc and nv != oc:
        f.append(Finding("WARN", "leaderboard", "Ranking changes once order effects are removed: "
                                                f"{' > '.join(nv)} becomes {' > '.join(oc)}."))
    if "human" in r.leaderboard:
        best = (r.leaderboard["order_consistent"] or r.leaderboard["naive"])[0]["system"]
        hbest = r.leaderboard["human"][0]["system"]
        if best != hbest:
            f.append(Finding("FAIL", "winner", f"The judge ranks {best} first; human raters rank {hbest} first."))
    return r
