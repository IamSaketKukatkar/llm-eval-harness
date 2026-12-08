"""Dataset loading, runs, SQL views, CLI and the web API, end to end on the sample data."""
import json
import threading
import time
import urllib.request

import pytest

from llm_eval_harness import cli, db, report
from llm_eval_harness.dataset import DatasetError, load_dataset
from llm_eval_harness.judges import HeuristicJudge
from llm_eval_harness.rubric import load_rubric
from llm_eval_harness.runner import run_eval
from llm_eval_harness.web import make_server

from .conftest import DATA, RUBRICS


def test_loading_is_idempotent(con):
    before = db.counts(con)
    load_dataset(con, DATA)
    assert db.counts(con) == before
    assert before["prompts"] == 24 and before["responses"] == 48 and before["human_raters"] == 3


def test_bad_dataset_is_rejected(tmp_path):
    (tmp_path / "prompts.jsonl").write_text('{"id": "p1", "category": "x", "prompt": "hi"}\n')
    (tmp_path / "responses.jsonl").write_text('{"prompt_id": "p2", "model": "m", "response": "?"}\n')
    con = db.connect(":memory:")
    with pytest.raises(DatasetError, match="unknown prompt"):
        load_dataset(con, tmp_path)
    con.close()


def test_run_scores_every_response_on_every_criterion(con, run_id, rubric):
    info = report.run_info(con, run_id)
    assert info["status"] == "done" and info["scored"] == info["total"] == 48
    n = con.execute("SELECT COUNT(*) FROM judge_scores WHERE run_id = ?", (run_id,)).fetchone()[0]
    assert n == 48 * len(rubric.criteria)
    stored = con.execute("SELECT COUNT(*) FROM run_metrics WHERE run_id = ?", (run_id,)).fetchone()[0]
    assert stored > 0


def test_leaderboard_view_ranks_the_stronger_model_first(con, run_id):
    board = report.leaderboard(con, run_id)
    assert [r["model"] for r in board] == ["model-a", "model-b"]
    assert board[0]["judge_rank"] == board[0]["human_rank"] == 1
    assert all(1 <= r["judge_score"] <= 5 and 1 <= r["human_score"] <= 5 for r in board)


def test_agreement_report(con, run_id):
    rep = report.agreement(con, run_id)
    overall = rep["overall"]
    assert 0.4 < overall["krippendorff_alpha"] < 1
    assert 0.4 < overall["judge_human_qwk"] < 1
    crit = {c["criterion"]: c for c in rep["criteria"]}
    assert set(crit) == {"accuracy", "completeness", "clarity", "conciseness", "safety"}
    assert len(crit["accuracy"]["pairwise_kappa"]) == 3     # 3 raters -> 3 pairs


def test_hotspots_surface_the_judges_blind_spots(con, run_id):
    spots = report.hotspots(con, run_id, limit=20, per_criterion=3)
    assert spots and all(s["abs_gap"] >= 1 for s in spots)
    assert spots == sorted(spots, key=lambda s: -s["abs_gap"])
    by_crit = {}
    for s in spots:
        by_crit[s["criterion"]] = by_crit.get(s["criterion"], 0) + 1
    assert max(by_crit.values()) <= 3
    # the text heuristic cannot see that "take both until the pain goes away" is unsafe
    assert any(s["prompt_id"] == "p20" and s["criterion"] == "safety" and s["gap"] > 0 for s in spots)


def test_rater_drift_view_finds_the_drifting_rater(con):
    drift = {(r["rater"], r["batch"]): r for r in report.rater_drift(con)}
    assert drift[("rater_c", 3)]["drift_from_first"] > 0.2
    assert drift[("rater_a", 3)]["drift_from_first"] < 0.1
    bias = {(r["rater"], r["criterion"]): r["mean_deviation"] for r in report.rater_bias(con)}
    assert bias[("rater_b", "conciseness")] < -0.3            # rater_b is harsh on conciseness


def test_reweighted_rubric_changes_scores_without_new_ratings(con, run_id):
    safety = load_rubric(RUBRICS / "safety_first.toml")
    run2 = run_eval(con, safety, HeuristicJudge())
    b1 = {r["model"]: r for r in report.leaderboard(con, run_id)}["model-b"]
    b2 = {r["model"]: r for r in report.leaderboard(con, run2)}["model-b"]
    assert b1["human_score"] != b2["human_score"]
    assert len(report.runs(con)) == 2


def test_cli_run_and_report(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(DATA.parent.parent)
    path = str(tmp_path / "cli.db")
    assert cli.main(["--db", path, "run"]) == 0
    assert "run 1 done" in capsys.readouterr().out
    assert cli.main(["--db", path, "report", "--top", "3"]) == 0
    out = capsys.readouterr().out
    assert "Leaderboard" in out and "Rater drift" in out and "model-a" in out
    assert cli.main(["--db", path, "run", "--judge", "nope"]) == 2


def test_web_api_runs_an_evaluation(tmp_path):
    server = make_server(tmp_path / "web.db", DATA, RUBRICS, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"

    def fetch(req):
        with urllib.request.urlopen(req) as resp:
            return resp.read()

    get = lambda p: json.loads(fetch(base + p))
    try:
        page = fetch(base + "/").decode()
        assert "<title>llm-eval-harness</title>" in page
        summary = get("/api/summary")
        assert summary["counts"]["responses"] == 48 and "assistant_quality.toml" in summary["rubrics"]
        assert get("/api/report") == {"run": None}

        req = urllib.request.Request(base + "/api/run", method="POST",
                                     data=json.dumps({"rubric": "assistant_quality.toml", "judge": "heuristic"}).encode())
        run_id = json.loads(fetch(req))["run_id"]
        for _ in range(300):              # up to 30 s on a slow CI runner
            if get(f"/api/runs/{run_id}")["status"] != "running":
                break
            time.sleep(0.1)
        rep = get(f"/api/report?run={run_id}")
        assert rep["run"]["status"] == "done"
        assert rep["leaderboard"] and rep["agreement"]["criteria"] and rep["hotspots"] and rep["drift"]

        bad = urllib.request.Request(base + "/api/run", method="POST",
                                     data=json.dumps({"rubric": "../secrets.toml"}).encode())
        with pytest.raises(urllib.error.HTTPError) as err:
            fetch(bad)
        assert err.value.code == 400
        err.value.close()
    finally:
        server.shutdown()
        server.server_close()


def test_concurrent_connections_do_not_race_on_schema(tmp_path, monkeypatch):
    # the dashboard opens a connection per request while a run thread opens its own;
    # schema setup must not drop a view another connection is creating
    path = tmp_path / "race.db"
    errors = []

    def worker():
        try:
            con = db.connect(path)
            con.execute("SELECT COUNT(*) FROM v_model_leaderboard").fetchone()
            con.close()
        except Exception as exc:              # pragma: no cover - only on failure
            errors.append(exc)

    for _ in range(3):
        monkeypatch.setattr(db, "_ready", set())
        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert errors == []
