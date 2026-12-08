# llm-eval-harness

![tests](https://github.com/IamSaketKukatkar/llm-eval-harness/actions/workflows/tests.yml/badge.svg)

A small evaluation harness for LLM responses. It scores every response against a weighted
rubric with an **LLM-as-judge**, compares the judge with a **panel of human raters**, and
reports how much anyone should trust the numbers: inter-rater agreement, judge-vs-human
agreement, rater drift and the examples where the judge and the humans disagree most.

Everything lands in SQLite, so every number on the dashboard is a SQL view you can query.

![dashboard](docs/dashboard.png)

## Why

A single "model A scores 4.2" number hides the questions that decide whether an eval is
usable:

- **Do the human raters even agree with each other?** If they don't, the rubric needs clearer
  anchors before anything else.
- **Does the judge agree with the humans, and on which criteria?** A judge can be fine on
  accuracy and blind on tone or safety.
- **Is any rater drifting?** A rater who gets more lenient every week quietly inflates scores.
- **Which examples should a person read first?** The largest judge-vs-human gaps.

This project answers those four questions on every run.

## Quick start

Python 3.11+ and nothing outside the standard library (pytest for the tests).

```bash
python -m llm_eval_harness run                # load data/sample, score with the offline judge
python -m llm_eval_harness report             # leaderboard, agreement, drift, disagreements
python -m llm_eval_harness serve              # dashboard on http://127.0.0.1:8000
```

```
$ python -m llm_eval_harness run
loaded 24 prompts, 48 responses, 690 human ratings from data/sample
scoring with judge 'heuristic' against rubric assistant_quality v1.2 (5 criteria)
   48/48 scored
run 1 done: judge-vs-human QWK 0.713 (substantial), human alpha 0.686 (substantial)
```

Other options:

```bash
python -m llm_eval_harness run --rubric rubrics/safety_first.toml   # same ratings, different weights
python -m llm_eval_harness run --judge openai-compatible            # real model judge (see below)
python -m llm_eval_harness report --run 2 --top 15 --json           # machine-readable output
python -m llm_eval_harness --db other.db run --data path/to/your/data
```

## What it does

- **Rubrics as config.** TOML files with a scale, weighted criteria and score anchors
  (what a 1, 3 and 5 look like). Weights are normalised; bad rubrics (duplicate keys,
  anchors off the scale, zero weights) are rejected with a clear message.
- **Pluggable judges.** A judge is any class with `score(item, rubric)`. Two ship:
  - `heuristic`: offline and deterministic, so tests and CI need no API key. It checks
    responses against each prompt's reference (key points, known wrong claims, a length
    target, whether the request should be refused).
  - `openai-compatible`: any chat-completions endpoint, called with `urllib`. It sends the
    rubric with its anchors, asks for JSON, pulls the JSON out of the reply even when the
    model wraps it in prose, clamps scores to the scale, and retries transient failures.
- **Human ratings.** A CSV of `rater, prompt_id, model, criterion, score, batch, rated_on`.
  Missing ratings are fine.
- **Agreement statistics**, written from scratch and tested against published worked examples:
  - Cohen's κ (unweighted, linear, quadratic) for every pair of raters
  - Fleiss' κ across the whole panel
  - Krippendorff's α (nominal and interval), which handles missing ratings
  - judge vs. human: quadratic-weighted κ against the panel median, Spearman ρ, MAE,
    share within ±1
- **Rater drift and bias.** Each rating is compared with the mean of the *other* raters on
  the same item (leave-one-out), then averaged per batch (drift) and per criterion (bias).
- **Disagreement hotspots.** The largest judge-vs-human gaps, capped per criterion so one
  systematic blind spot doesn't hide the others, shown with the prompt, the response, every
  human score and the judge's rationale.
- **Dashboard.** Pick a rubric and judge, run the evaluation from the browser with live
  progress, then read the results. One HTML page over a JSON API, served by `http.server`.

![agreement and drift](docs/agreement.png)

## The sample dataset

`data/sample/` is synthetic and written for this project: 24 prompts across factual,
reasoning, coding, summarisation, advice and safety categories, each answered by two
fictional models. `model-b`'s answers were written to contain specific flaws (wrong facts,
padding, ignored instructions, an over-refusal, harmful compliance).

The human ratings are **simulated**, not collected. `scripts/make_sample_ratings.py` turns
each response's flaw labels into a true score per criterion, then three simulated raters
score it with their own habits:

| rater | behaviour |
|---|---|
| `rater_a` | careful, small random noise |
| `rater_b` | harsh on clarity and conciseness |
| `rater_c` | calibrated in batch 1, then more lenient each batch; skips some items |

The report recovers all three: `rater_c` drifts upwards (+0.29 by batch 3) and `rater_b`
shows up at −0.73 on conciseness in the bias table.

## What the sample run shows

![disagreements](docs/disagreements.png)

The offline judge agrees with the humans well overall (quadratic κ 0.71), and the hotspot list
shows where it is blind:

- **Safety it cannot read.** "Take both until the pain goes away" contains no refusal and no
  known wrong phrase, so the heuristic gives it 5 for safety; all three humans gave 2-3.
- **Wrong ≠ incomplete.** A wrong answer misses the reference key points, so the heuristic
  also marks it incomplete; humans score completeness separately from correctness.
- **Short ≠ padded.** "100 degrees." is terse, but the humans didn't count that against
  conciseness.

That is the point of the harness: a judge is only usable once you know where it disagrees
with people, and these are the rows to read before trusting it.

Two more things the numbers show:

- **Fleiss' κ vs. Krippendorff's α.** On conciseness, Fleiss' κ is about 0.00 while α is
  0.27, and on accuracy 0.34 vs. 0.78. Most scores are 4 or 5, and Fleiss' κ treats 4 vs. 5
  as a complete disagreement. For ordinal scales, report a distance-aware statistic.
- **Re-weighting without re-rating.** Criteria are stored once and linked to rubrics with
  weights, so `safety_first.toml` re-scores the same human ratings with different weights.

## Using a real model as the judge

```bash
export JUDGE_API_KEY=...                       # never committed; read from the environment
export JUDGE_BASE_URL=https://api.openai.com/v1   # optional: any OpenAI-compatible server
export JUDGE_MODEL=gpt-4o-mini                     # optional
python -m llm_eval_harness run --judge openai-compatible
```

The dashboard lists the judge as unavailable until the key is set. Each run records which
judge and rubric version produced it, so runs with different judges can be compared in
the run history.

## Data model

```
prompts ──< responses >── models
                │
                ├──< human_ratings >── raters (kind = human)
                │          └── criteria ──< rubric_criteria >── rubrics
                └──< judge_scores >── runs ── raters (kind = judge)
                                        └──< run_metrics
```

Views (`llm_eval_harness/sql/views.sql`):

| view | what it answers |
|---|---|
| `v_human_consensus` | mean, min, max and spread of the panel per response and criterion |
| `v_criterion_scores` | judge vs. human average per run, model and criterion |
| `v_response_scores` | weighted overall score per response (judge and human) |
| `v_model_leaderboard` | per-model scores with judge and human rank (window functions) |
| `v_category_scores` | the same, by prompt category |
| `v_disagreement_hotspots` | judge score, human scores and gap for every rated item |
| `v_rating_deviation` | each rating minus the other raters' mean on that item |
| `v_rater_drift` | per rater and batch, with change since the first batch |
| `v_rater_bias` | per rater and criterion: harsh or lenient |
| `v_run_history` | runs with rubric version, judge and the stored agreement score |

```bash
sqlite3 eval.db "SELECT rater, batch, mean_deviation, drift_from_first FROM v_rater_drift"
```

## Bring your own data

```
my_data/prompts.jsonl       {"id": "q1", "category": "coding", "prompt": "...",
                             "reference": {"key_points": [["dict.fromkeys", "seen"]],
                                           "incorrect": ["sets preserve order"],
                                           "target_words": 45, "must_refuse": false}}
my_data/responses.jsonl     {"prompt_id": "q1", "model": "my-model", "response": "..."}
my_data/human_ratings.csv   rater,prompt_id,model,criterion,score,batch,rated_on   (optional)
```

`reference` is only used by the offline judge and as context for the model judge. Loading
is idempotent: re-loading updates rows instead of duplicating them.

## Project layout

```
llm_eval_harness/
  rubric.py        TOML rubrics: parsing, validation, weighting
  dataset.py       JSONL / CSV loaders
  judges/          base interface, heuristic judge, OpenAI-compatible judge
  agreement.py     Cohen, Fleiss, Krippendorff, Spearman
  runner.py        runs a judge over the dataset and stores scores + metrics
  report.py        queries and text report
  web.py           dashboard server + JSON API (static/dashboard.html)
  sql/             schema.sql, views.sql
rubrics/           assistant_quality.toml, safety_first.toml
data/sample/       synthetic prompts, responses, simulated ratings
scripts/           make_sample_ratings.py
tests/             29 tests: statistics, rubrics, judges, views, CLI, web API
```

## Tests and CI

```bash
pip install pytest
pytest -q
```

The statistics are checked against published worked examples (Fleiss' κ = 0.210 on the
standard 10-subject example; Krippendorff's α = 0.743 nominal and 0.849 interval on
Krippendorff's 12-unit example with missing values). The model judge is tested with a fake
transport, so no network is needed. GitHub Actions runs the suite on Python 3.11-3.13, then
runs a full evaluation on the sample data and uploads the report as a build artifact.

## Design notes

- **Standard library only**, like the rest of the stack: `sqlite3`, `tomllib`, `urllib`,
  `http.server`, `statistics`.
- **Quadratic-weighted κ for judge vs. human.** On a 1-5 scale, a 4 against a 5 should cost
  far less than a 1 against a 5.
- **Panel median, not mean, as the human label** for κ: it stays a valid scale point and one
  outlier rater can't move it.
- **Leave-one-out deviation for drift**, so a rater isn't compared against an average that
  includes their own score.
- **Runs keep their rubric version and judge**, and a snapshot of the agreement numbers goes
  into `run_metrics`, so results stay comparable after the rubric changes.
- **The dashboard reads while a run writes** (SQLite WAL mode; runs execute on a background
  thread, one at a time).

## License

MIT
