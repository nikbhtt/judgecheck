# judgecheck

Audit an LLM-as-judge before you trust its scores.

Teams increasingly let a model decide which prompt, model or release is better ("LLM-as-judge"). Judges have well-documented biases: they favour the answer they read first, they favour longer answers, and a model judging itself tends to pick itself. If you ship on a biased judge, you ship the wrong version with a confident-looking chart.

judgecheck reads the judge's own pairwise verdicts and tells you, with exact tests and plain numbers, whether those biases are present, how far the judge agrees with your human raters, and what the leaderboard looks like once order effects are removed. It is pure Python, works offline and calls no model.

## What you need

A JSON Lines file with one pairwise verdict per line:

```json
{"item": "q017", "first": "bot-v2", "second": "vendor-xl", "first_len": 118, "second_len": 264,
 "winner": "second", "human": "bot-v2", "judge": "vendor-xl"}
```

- `winner` is `first`, `second` or `tie`, as the judge saw the pair.
- Lengths can be given as `first_len` / `second_len` (words or tokens) or as `first_text` / `second_text`.
- `human` (optional) is the system a human rater preferred, or `tie`.
- `judge` (optional) names the judge model, for the self-preference check.

**Judge every pair twice, once with the order swapped.** That one change is what lets judgecheck separate quality from position.

## What it checks

| Check | How | Fails when |
|---|---|---|
| Position bias | Share of decisive verdicts won by the first answer, exact two-sided binomial test against 50% | p < 0.05 and at least 10 points off |
| Order consistency | Share of swapped pairs that keep the same winner; counts cases where the same slot won both times | below 80% |
| Length bias | Among pairs whose lengths differ by 20% or more, how often the longer answer wins, compared with your human raters (or 50% without them) | p < 0.05 and at least 10 points above the reference |
| Human agreement | Accuracy with a bootstrap 95% interval, and Cohen's kappa over a / b / tie | kappa below 0.4 (warning below 0.6) |
| Self-preference | How often the judge picks its own model, against how often humans do | warning at 10 points or more |
| Winner | Whether the judge's top system is the humans' top system | they differ |

It also prints three leaderboards: as judged, order-consistent (a pair only counts as a win if the winner survives the swap, otherwise a tie) and from human labels.

All thresholds are options: `--alpha`, `--min-effect`, `--length-ratio`, `--min-consistency`, `--min-kappa`. Exit code 1 means at least one check failed, so it can gate a CI job; 2 means the input file is invalid (the message names the line).

## Run it

```bash
pip install -e .
judgecheck examples/biased-judge.jsonl --md report.md --json report.json
```

## Example

`examples/make_examples.py` generates a synthetic study: three support-assistant versions answer 90 customer questions, human raters compare each pair once, and two judges compare every pair in both orders. One judge follows quality with noise. The other is the same model as `vendor-xl`, picks the first answer on close calls, likes long answers and leans towards itself.

Biased judge (180 verdicts):

- FAIL position: first answer wins 61% of decisive verdicts (p = 0.006)
- FAIL consistency: only 72% of swapped pairs keep their winner
- FAIL length: the longer answer wins 71%, against 54% for human raters
- WARN human agreement: 68%, kappa 0.43
- WARN self-preference: picks vendor-xl 73% of the time; humans 50%
- FAIL winner: the judge ranks vendor-xl first; humans rank bot-v2 first

Fair judge: every check passes (first wins 51%, 84% consistent, kappa 0.78), and its leaderboard matches the humans' order.

## Limits

- It audits a judge from verdicts you already have; it does not run the judge.
- Self-preference needs the `judge` field and works best with human labels to compare against.
- Biases smaller than `--min-effect` are reported as OK even when significant, to avoid failing large studies on trivial effects.
- Example data is synthetic; the planted biases are documented in the generator.

## Tests

```bash
pip install -e ".[dev]" && pytest -q
```

10 tests cover the exact binomial test, kappa and bootstrap, position and consistency counting, length bias against human labels, the order-consistent leaderboard, end-to-end audits of biased and fair judges, self-preference, input validation and the CLI on both example files.

## License

MIT
