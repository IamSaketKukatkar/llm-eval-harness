"""Run a judge over every response for a rubric and store the scores."""
from datetime import datetime, timezone

from . import db, report
from .dataset import items as load_items


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def start_run(con, rubric, judge):
    rubric_pk = db.save_rubric(con, rubric)
    judge_pk = db.rater_id(con, judge.name, "judge")
    total = con.execute("SELECT COUNT(*) FROM responses").fetchone()[0]
    run_id = con.execute(
        "INSERT INTO runs (rubric_id, judge_id, started_at, total) VALUES (?, ?, ?, ?)",
        (rubric_pk, judge_pk, _now(), total),
    ).lastrowid
    con.commit()
    return run_id


def execute_run(con, run_id, rubric, judge, on_progress=None):
    """Score every response. A failure marks the run as failed but keeps what was scored."""
    crit = db.criterion_ids(con)
    todo = load_items(con)
    try:
        for n, item in enumerate(todo, 1):
            scores = judge.score(item, rubric)
            con.executemany(
                """
                INSERT INTO judge_scores (run_id, response_id, criterion_id, score, rationale)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT (run_id, response_id, criterion_id)
                DO UPDATE SET score = excluded.score, rationale = excluded.rationale
                """,
                [(run_id, item.response_id, crit[key], s.value, s.rationale) for key, s in scores.items()],
            )
            con.execute("UPDATE runs SET scored = ? WHERE id = ?", (n, run_id))
            con.commit()
            if on_progress:
                on_progress(n, len(todo), item)
        con.execute("UPDATE runs SET status = 'done', finished_at = ? WHERE id = ?", (_now(), run_id))
        con.commit()
        save_metrics(con, run_id)
    except Exception as exc:
        con.execute("UPDATE runs SET status = 'failed', finished_at = ?, error = ? WHERE id = ?",
                    (_now(), str(exc)[:500], run_id))
        con.commit()
        raise
    return run_id


def save_metrics(con, run_id):
    """Snapshot the agreement numbers so later runs (other judges, other rubrics) can be compared."""
    rep = report.agreement(con, run_id)
    rows = [(run_id, "*", k, v) for k, v in rep["overall"].items() if not k.endswith("_label")]
    for c in rep["criteria"]:
        for metric in ("fleiss_kappa", "krippendorff_alpha", "judge_human_qwk", "judge_human_spearman",
                       "judge_human_mae", "within_one"):
            rows.append((run_id, c["criterion"], metric, c[metric]))
    con.executemany(
        "INSERT OR REPLACE INTO run_metrics (run_id, criterion, metric, value) VALUES (?, ?, ?, ?)", rows)
    con.commit()


def run_eval(con, rubric, judge, on_progress=None):
    run_id = start_run(con, rubric, judge)
    return execute_run(con, run_id, rubric, judge, on_progress)
