"""Queries and agreement numbers behind the CLI report and the dashboard."""
from collections import defaultdict
from itertools import combinations
from statistics import median

from . import agreement as ag


def _rows(cur):
    return [dict(r) for r in cur]


def latest_run_id(con):
    row = con.execute("SELECT MAX(id) FROM runs WHERE status = 'done'").fetchone()
    return row[0]


def run_info(con, run_id):
    row = con.execute("SELECT * FROM v_run_history WHERE run_id = ?", (run_id,)).fetchone()
    return dict(row) if row else None


def runs(con, limit=20):
    return _rows(con.execute("SELECT * FROM v_run_history ORDER BY run_id DESC LIMIT ?", (limit,)))


def leaderboard(con, run_id):
    return _rows(con.execute(
        "SELECT * FROM v_model_leaderboard WHERE run_id = ? ORDER BY judge_rank, model", (run_id,)))


def criterion_scores(con, run_id):
    return _rows(con.execute(
        "SELECT * FROM v_criterion_scores WHERE run_id = ? ORDER BY weight DESC, criterion, model", (run_id,)))


def category_scores(con, run_id):
    return _rows(con.execute(
        "SELECT * FROM v_category_scores WHERE run_id = ? ORDER BY category, model", (run_id,)))


def hotspots(con, run_id, limit=10, per_criterion=3, min_gap=1.0):
    """Largest judge-vs-human gaps. per_criterion caps how many come from one criterion, so a
    single systematic blind spot does not hide all the others."""
    rows = _rows(con.execute(
        """
        WITH ranked AS (
            SELECT h.*, ROW_NUMBER() OVER (PARTITION BY h.criterion
                                           ORDER BY h.abs_gap DESC, h.human_spread, h.prompt_id) AS nth
            FROM v_disagreement_hotspots h
            WHERE h.run_id = ? AND h.abs_gap >= ?
        )
        SELECT ranked.*, p.prompt, r.text AS response
        FROM ranked
        JOIN responses r ON r.id = ranked.response_id
        JOIN prompts p   ON p.id = r.prompt_id
        WHERE nth <= ?
        ORDER BY abs_gap DESC, human_spread, prompt_id
        LIMIT ?
        """,
        (run_id, min_gap, per_criterion, limit),
    ))
    raters = con.execute(
        """
        SELECT hr.response_id, c.key AS criterion, ra.name AS rater, hr.score
        FROM human_ratings hr JOIN raters ra ON ra.id = hr.rater_id JOIN criteria c ON c.id = hr.criterion_id
        """
    ).fetchall()
    by_key = defaultdict(dict)
    for r in raters:
        by_key[(r["response_id"], r["criterion"])][r["rater"]] = r["score"]
    for row in rows:
        row["human_scores"] = by_key.get((row["response_id"], row["criterion"]), {})
    return rows


def rater_drift(con):
    return _rows(con.execute("SELECT * FROM v_rater_drift ORDER BY rater, batch"))


def rater_bias(con):
    return _rows(con.execute("SELECT * FROM v_rater_bias ORDER BY rater, criterion"))


def _human_units(con, criterion_keys):
    """{criterion: {response_id: {rater: score}}}"""
    out = {k: defaultdict(dict) for k in criterion_keys}
    for r in con.execute(
        """
        SELECT c.key, hr.response_id, ra.name AS rater, hr.score
        FROM human_ratings hr JOIN criteria c ON c.id = hr.criterion_id JOIN raters ra ON ra.id = hr.rater_id
        """
    ):
        if r["key"] in out:
            out[r["key"]][r["response_id"]][r["rater"]] = r["score"]
    return out


def _judge_scores(con, run_id):
    out = defaultdict(dict)
    for r in con.execute(
        "SELECT c.key, js.response_id, js.score FROM judge_scores js JOIN criteria c ON c.id = js.criterion_id WHERE js.run_id = ?",
        (run_id,),
    ):
        out[r["key"]][r["response_id"]] = r["score"]
    return out


def _r(value):
    return None if value is None else round(value, 3)


def agreement(con, run_id):
    """Human inter-rater reliability and judge-vs-human agreement, per criterion and overall."""
    rubric = con.execute(
        "SELECT rb.scale_min, rb.scale_max FROM runs ru JOIN rubrics rb ON rb.id = ru.rubric_id WHERE ru.id = ?",
        (run_id,),
    ).fetchone()
    scale = list(range(rubric["scale_min"], rubric["scale_max"] + 1))
    keys = [r["key"] for r in con.execute(
        """
        SELECT c.key FROM rubric_criteria rc JOIN runs ru ON ru.rubric_id = rc.rubric_id
        JOIN criteria c ON c.id = rc.criterion_id WHERE ru.id = ? ORDER BY rc.weight DESC
        """,
        (run_id,),
    )]
    human = _human_units(con, keys)
    judge = _judge_scores(con, run_id)

    rows = []
    pooled_units, pooled_judge, pooled_human = {}, [], []
    for key in keys:
        units = human[key]
        raters = sorted({r for scores in units.values() for r in scores})
        pairs = []
        for a, b in combinations(raters, 2):
            shared = [u for u in units if a in units[u] and b in units[u]]
            k = ag.cohen_kappa([units[u][a] for u in shared], [units[u][b] for u in shared], scale, "quadratic")
            if k is not None:
                pairs.append({"raters": f"{a} / {b}", "kappa": _r(k), "n": len(shared)})

        values = {u: list(s.values()) for u, s in units.items()}
        j, h = [], []
        for u, scores in units.items():
            if u in judge[key]:
                j.append(judge[key][u])
                h.append(median(scores.values()))
        h_round = [int(round(x + 1e-9)) for x in h]
        pooled_units.update({(key, u): v for u, v in values.items()})
        pooled_judge += j
        pooled_human += h_round

        rows.append({
            "criterion": key,
            "items": len(units),
            "fleiss_kappa": _r(ag.fleiss_from_ratings(values, scale)),
            "krippendorff_alpha": _r(ag.krippendorff_alpha(values, "interval")),
            "pairwise_kappa": pairs,
            "judge_human_qwk": _r(ag.cohen_kappa(j, h_round, scale, "quadratic")) if j else None,
            "judge_human_spearman": _r(ag.spearman(j, h)) if len(j) > 1 else None,
            "judge_human_mae": _r(sum(abs(a - b) for a, b in zip(j, h)) / len(j)) if j else None,
            "within_one": _r(sum(abs(a - b) <= 1 for a, b in zip(j, h)) / len(j)) if j else None,
        })

    overall = {
        "krippendorff_alpha": _r(ag.krippendorff_alpha(pooled_units, "interval")),
        "fleiss_kappa": _r(ag.fleiss_from_ratings(pooled_units, scale)),
        "judge_human_qwk": _r(ag.cohen_kappa(pooled_judge, pooled_human, scale, "quadratic")) if pooled_judge else None,
        "exact_match": _r(sum(a == b for a, b in zip(pooled_judge, pooled_human)) / len(pooled_judge)) if pooled_judge else None,
    }
    for key in ("krippendorff_alpha", "judge_human_qwk"):
        overall[key + "_label"] = ag.interpret(overall[key])
    return {"overall": overall, "criteria": rows}


def full_report(con, run_id, hotspot_limit=10):
    return {
        "run": run_info(con, run_id),
        "leaderboard": leaderboard(con, run_id),
        "criteria": criterion_scores(con, run_id),
        "categories": category_scores(con, run_id),
        "agreement": agreement(con, run_id),
        "hotspots": hotspots(con, run_id, hotspot_limit),
        "drift": rater_drift(con),
        "bias": rater_bias(con),
    }


# -- plain-text rendering for the CLI ---------------------------------------------------
def _fmt(v, nd=2):
    if v is None:
        return "n/a"
    return f"{0.0 if abs(v) < 0.5 * 10 ** -nd else v:.{nd}f}"   # no "-0.00"


def _table(headers, rows):
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) if rows else len(str(h)) for i, h in enumerate(headers)]
    line = lambda cells: "  ".join(str(c).ljust(w) for c, w in zip(cells, widths)).rstrip()
    return "\n".join([line(headers), line("-" * w for w in widths), *(line(r) for r in rows)])


def render_text(rep):
    run = rep["run"]
    out = [f"Run {run['run_id']}  rubric {run['rubric']}  judge {run['judge']}  "
           f"({run['scored']}/{run['total']} responses, finished {run['finished_at']})", ""]

    out.append("Leaderboard (weighted score, 1-5)")
    out.append(_table(["model", "judge", "human", "judge rank", "human rank", "judge fails"],
                      [[r["model"], _fmt(r["judge_score"]), _fmt(r["human_score"]), r["judge_rank"],
                        r["human_rank"], r["judge_fails"]] for r in rep["leaderboard"]]))

    out += ["", "By criterion (judge / human)"]
    out.append(_table(["criterion", "weight", "model", "judge", "human"],
                      [[r["criterion"], _fmt(r["weight"]), r["model"], _fmt(r["judge_avg"]), _fmt(r["human_avg"])]
                       for r in rep["criteria"]]))

    a = rep["agreement"]
    o = a["overall"]
    out += ["", f"Agreement  human alpha {_fmt(o['krippendorff_alpha'])} ({o['krippendorff_alpha_label']})"
                f"  judge-vs-human QWK {_fmt(o['judge_human_qwk'])} ({o['judge_human_qwk_label']})"]
    out.append(_table(["criterion", "fleiss k", "kripp. alpha", "judge QWK", "spearman", "MAE", "within 1"],
                      [[r["criterion"], _fmt(r["fleiss_kappa"]), _fmt(r["krippendorff_alpha"]),
                        _fmt(r["judge_human_qwk"]), _fmt(r["judge_human_spearman"]),
                        _fmt(r["judge_human_mae"]), _fmt(r["within_one"])] for r in a["criteria"]]))

    out += ["", "Rater drift (mean deviation from the other raters, by batch)"]
    out.append(_table(["rater", "batch", "rated on", "ratings", "deviation", "drift"],
                      [[r["rater"], r["batch"], r["rated_on"], r["ratings"], f"{r['mean_deviation']:+.2f}",
                        f"{r['drift_from_first']:+.2f}"] for r in rep["drift"]]))

    out += ["", "Largest judge-vs-human disagreements"]
    out.append(_table(["prompt", "model", "criterion", "judge", "humans", "gap", "judge rationale"],
                      [[h["prompt_id"], h["model"], h["criterion"], h["judge_score"],
                        "/".join(str(v) for v in h["human_scores"].values()), f"{h['gap']:+.2f}",
                        (h["rationale"] or "")[:60]] for h in rep["hotspots"]]))
    return "\n".join(out)
