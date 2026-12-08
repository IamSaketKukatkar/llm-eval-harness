"""Dashboard: a JSON API over the database plus one static page. Standard library only.

GET  /                      dashboard
GET  /api/summary           dataset counts, rubrics, judges, latest run
GET  /api/runs              run history
GET  /api/runs/<id>         status and progress of one run
GET  /api/report?run=<id>   everything the dashboard draws for a run (default: latest)
POST /api/run               {"rubric": "...toml", "judge": "heuristic"} starts a run in the background
"""
import json
import re
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import db, report
from .dataset import load_dataset
from .judges import JudgeError, available_judges, get_judge
from .rubric import RubricError, list_rubrics, load_rubric
from .runner import execute_run, start_run

STATIC_DIR = Path(__file__).parent / "static"


def _log(text):
    print(f"{datetime.now():%H:%M:%S}  {text}", flush=True)


def mark_failed(db_path, run_id, exc):
    """Make sure a crashed run never stays 'running' (execute_run records most failures itself)."""
    try:
        con = db.connect(db_path)
        con.execute("UPDATE runs SET status = 'failed', error = COALESCE(error, ?) WHERE id = ? AND status = 'running'",
                    (str(exc)[:500], run_id))
        con.commit()
        con.close()
    except Exception:
        pass


class App:
    """Holds configuration and starts runs; one instance per server."""

    def __init__(self, db_path, data_dir, rubrics_dir):
        self.db_path = str(db_path)
        self.data_dir = str(data_dir)
        self.rubrics_dir = str(rubrics_dir)
        self.lock = threading.Lock()
        con = db.connect(self.db_path)
        load_dataset(con, self.data_dir)
        con.close()

    def con(self):
        return db.connect(self.db_path)

    def rubric_files(self):
        return [Path(p).name for p in list_rubrics(self.rubrics_dir)]

    def summary(self):
        con = self.con()
        try:
            latest = report.latest_run_id(con)
            return {
                "counts": db.counts(con),
                "rubrics": self.rubric_files(),
                "judges": available_judges(),
                "latest_run": latest,
                "running": [dict(r) for r in con.execute("SELECT id FROM runs WHERE status = 'running'")],
            }
        finally:
            con.close()

    def start(self, rubric_file, judge_name):
        if rubric_file not in self.rubric_files():
            raise RubricError(f"unknown rubric: {rubric_file}")
        rubric = load_rubric(Path(self.rubrics_dir) / rubric_file)
        judge = get_judge(judge_name)
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("a run is already in progress")
        try:
            con = self.con()
            run_id = start_run(con, rubric, judge)
            con.close()
        except Exception:
            self.lock.release()
            raise

        def work():
            con = None
            try:
                con = self.con()
                _log(f"run {run_id}: {judge.name} on {rubric.name} v{rubric.version}")
                execute_run(con, run_id, rubric, judge)
                _log(f"run {run_id}: done")
            except Exception as exc:
                _log(f"run {run_id}: failed: {exc}")
                mark_failed(self.db_path, run_id, exc)
            finally:
                if con is not None:
                    con.close()
                self.lock.release()

        threading.Thread(target=work, daemon=True).start()
        return run_id


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, status, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body, default=str).encode()
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            url = urlparse(self.path)
            try:
                if url.path in ("/", "/index.html"):
                    return self._send(200, (STATIC_DIR / "dashboard.html").read_bytes(), "text/html; charset=utf-8")
                if url.path == "/api/summary":
                    return self._send(200, app.summary())
                if url.path == "/api/runs":
                    con = app.con()
                    try:
                        return self._send(200, report.runs(con))
                    finally:
                        con.close()
                m = re.fullmatch(r"/api/runs/(\d+)", url.path)
                if m:
                    con = app.con()
                    try:
                        info = report.run_info(con, int(m.group(1)))
                        err = con.execute("SELECT error FROM runs WHERE id = ?", (int(m.group(1)),)).fetchone()
                    finally:
                        con.close()
                    if not info:
                        return self._send(404, {"error": "no such run"})
                    info["error"] = err[0] if err else None
                    return self._send(200, info)
                if url.path == "/api/report":
                    q = parse_qs(url.query)
                    con = app.con()
                    try:
                        run_id = int(q["run"][0]) if q.get("run") else report.latest_run_id(con)
                        if run_id is None:
                            return self._send(200, {"run": None})
                        limit = min(int(q.get("top", ["12"])[0]), 50)
                        return self._send(200, report.full_report(con, run_id, limit))
                    finally:
                        con.close()
                return self._send(404, {"error": "not found"})
            except (ValueError, KeyError) as exc:
                return self._send(400, {"error": str(exc)})

        def do_POST(self):
            if urlparse(self.path).path != "/api/run":
                return self._send(404, {"error": "not found"})
            try:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                run_id = app.start(body.get("rubric", "assistant_quality.toml"), body.get("judge", "heuristic"))
                return self._send(202, {"run_id": run_id})
            except (RubricError, JudgeError, json.JSONDecodeError) as exc:
                return self._send(400, {"error": str(exc)})
            except RuntimeError as exc:
                return self._send(409, {"error": str(exc)})

    return Handler


def make_server(db_path, data_dir, rubrics_dir, host="127.0.0.1", port=8000):
    app = App(db_path, data_dir, rubrics_dir)
    return ThreadingHTTPServer((host, port), make_handler(app))


def serve(db_path, data_dir, rubrics_dir, host="127.0.0.1", port=8000):
    server = make_server(db_path, data_dir, rubrics_dir, host, port)
    _log(f"dashboard on http://{host}:{server.server_port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
