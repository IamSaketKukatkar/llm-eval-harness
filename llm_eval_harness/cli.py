"""Command line: python -m llm_eval_harness run | report | serve"""
import argparse
from contextlib import closing
import json
import sys

from . import db, report
from .dataset import load_dataset
from .judges import JudgeError, get_judge
from .rubric import RubricError, load_rubric
from .runner import run_eval


def cmd_run(args):
    rubric = load_rubric(args.rubric)
    judge = get_judge(args.judge)
    with closing(db.connect(args.db)) as con:
        return _run(con, rubric, judge, args)


def _run(con, rubric, judge, args):
    loaded = load_dataset(con, args.data)
    print(f"loaded {loaded['prompts']} prompts, {loaded['responses']} responses, "
          f"{loaded['human_ratings']} human ratings from {args.data}")
    print(f"scoring with judge '{judge.name}' against rubric {rubric.name} v{rubric.version} "
          f"({len(rubric.criteria)} criteria)")

    def progress(n, total, item):
        if n == total or n % 10 == 0:
            print(f"  {n:>3}/{total} scored", flush=True)

    run_id = run_eval(con, rubric, judge, progress)
    o = report.agreement(con, run_id)["overall"]
    print(f"run {run_id} done: judge-vs-human QWK {o['judge_human_qwk']} ({o['judge_human_qwk_label']}), "
          f"human alpha {o['krippendorff_alpha']} ({o['krippendorff_alpha_label']})")
    return run_id


def cmd_report(args):
    with closing(db.connect(args.db)) as con:
        return _report(con, args)


def _report(con, args):
    run_id = args.run or report.latest_run_id(con)
    if run_id is None:
        print("no finished runs yet; start one with: python -m llm_eval_harness run", file=sys.stderr)
        return 1
    rep = report.full_report(con, run_id, args.top)
    if args.json:
        print(json.dumps(rep, indent=2, default=str))
    else:
        print(report.render_text(rep))
    return 0


def cmd_serve(args):
    from .web import serve
    serve(args.db, args.data, args.rubrics, args.host, args.port)


def build_parser():
    p = argparse.ArgumentParser(prog="llm_eval_harness", description="Score model responses against rubrics "
                                "with an LLM judge and measure agreement with human raters.")
    p.add_argument("--db", default="eval.db", help="SQLite database path (default: eval.db)")
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="load the dataset and score every response")
    run.add_argument("--data", default="data/sample")
    run.add_argument("--rubric", default="rubrics/assistant_quality.toml")
    run.add_argument("--judge", default="heuristic", help="heuristic (offline) or openai-compatible")
    run.set_defaults(func=cmd_run)

    rep = sub.add_parser("report", help="leaderboard, agreement, drift and disagreements for a run")
    rep.add_argument("--run", type=int, help="run id (default: latest)")
    rep.add_argument("--top", type=int, default=8, help="how many disagreements to list")
    rep.add_argument("--json", action="store_true")
    rep.set_defaults(func=cmd_report)

    srv = sub.add_parser("serve", help="web dashboard")
    srv.add_argument("--host", default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8000)
    srv.add_argument("--data", default="data/sample")
    srv.add_argument("--rubrics", default="rubrics")
    srv.set_defaults(func=cmd_serve)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        result = args.func(args)
    except (RubricError, JudgeError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return result if isinstance(result, int) and args.command == "report" else 0


if __name__ == "__main__":
    sys.exit(main())
