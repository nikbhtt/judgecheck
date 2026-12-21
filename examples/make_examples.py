"""Generate the two synthetic example files (deterministic).

Three support-assistant versions answer 90 customer questions. Human raters compared each
pair once. Two judges compared every pair twice, once in each order:

* biased-judge.jsonl: an LLM judge (the same model as "vendor-xl") that favours whatever it
  reads first when answers are close, likes longer answers and leans towards its own model;
* fair-judge.jsonl: a judge that follows answer quality with some noise.
"""
import json
import random
from pathlib import Path

SYSTEMS = {"bot-v1": (0.0, 120), "bot-v2": (0.6, 110), "vendor-xl": (0.3, 260)}  # quality, mean words
HERE = Path(__file__).resolve().parent


def main() -> None:
    rng = random.Random(2026)
    names = list(SYSTEMS)
    items = []
    for i in range(90):
        a, b = rng.sample(names, 2)
        qa = SYSTEMS[a][0] + rng.gauss(0, 0.8)
        qb = SYSTEMS[b][0] + rng.gauss(0, 0.8)
        la = max(20, int(rng.gauss(SYSTEMS[a][1], 30)))
        lb = max(20, int(rng.gauss(SYSTEMS[b][1], 30)))
        human = a if qa - qb > 0.25 else b if qb - qa > 0.25 else "tie"
        items.append((f"q{i + 1:03d}", a, b, qa, qb, la, lb, human))

    def judge(first, second, q1, q2, l1, l2, biased):
        d = q1 - q2
        if biased:
            d += 0.5 * (l1 - l2) / 100            # likes length
            d += 0.4 if first == "vendor-xl" else -0.4 if second == "vendor-xl" else 0  # likes itself
            if abs(d) < 0.9:                        # close call: picks the first answer 80% of the time
                return "first" if rng.random() < 0.8 else "second"
        else:
            d += rng.gauss(0, 0.3)
        return "first" if d > 0.2 else "second" if d < -0.2 else "tie"

    for name, biased in (("biased-judge.jsonl", True), ("fair-judge.jsonl", False)):
        lines = []
        for item, a, b, qa, qb, la, lb, human in items:
            for first, second, q1, q2, l1, l2 in ((a, b, qa, qb, la, lb), (b, a, qb, qa, lb, la)):
                row = {"item": item, "first": first, "second": second, "first_len": l1, "second_len": l2,
                       "winner": judge(first, second, q1, q2, l1, l2, biased), "human": human}
                if biased:
                    row["judge"] = "vendor-xl"
                lines.append(json.dumps(row))
        (HERE / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
