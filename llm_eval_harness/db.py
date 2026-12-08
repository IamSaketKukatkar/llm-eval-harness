"""SQLite connection, schema and the small upserts the loaders and runner need."""
import json
import sqlite3
import threading
from pathlib import Path

SQL_DIR = Path(__file__).parent / "sql"
_ready = set()                 # database files whose schema this process has already set up
_ready_lock = threading.Lock()


def _create_schema(con):
    # one IMMEDIATE transaction, so two connections never drop/create the views at the same time
    script = (SQL_DIR / "schema.sql").read_text() + "\n" + (SQL_DIR / "views.sql").read_text()
    script = script.replace("PRAGMA foreign_keys = ON;", "")
    con.executescript("BEGIN IMMEDIATE;\n" + script + "\nCOMMIT;")


def connect(path="eval.db"):
    con = sqlite3.connect(path, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    key = str(path)
    if key == ":memory:":
        _create_schema(con)
        return con
    with _ready_lock:
        if key not in _ready:
            # WAL lets the dashboard read while a run writes. It is stored in the file, so it is
            # set once here, where no other connection of this process can hold the database.
            con.execute("PRAGMA journal_mode = WAL")
            _create_schema(con)
            _ready.add(key)
    return con


def _get_or_create(con, table, unique, extra=None):
    cols = {**unique, **(extra or {})}
    where = " AND ".join(f"{k} = ?" for k in unique)
    row = con.execute(f"SELECT id FROM {table} WHERE {where}", tuple(unique.values())).fetchone()
    if row:
        if extra:
            sets = ", ".join(f"{k} = ?" for k in extra)
            con.execute(f"UPDATE {table} SET {sets} WHERE id = ?", (*extra.values(), row[0]))
        return row[0]
    names = ", ".join(cols)
    marks = ", ".join("?" for _ in cols)
    return con.execute(f"INSERT INTO {table} ({names}) VALUES ({marks})", tuple(cols.values())).lastrowid


def model_id(con, name):
    return _get_or_create(con, "models", {"name": name})


def rater_id(con, name, kind):
    return _get_or_create(con, "raters", {"name": name}, {"kind": kind})


def criterion_id(con, key, name=None, description=None):
    extra = {}
    if name:
        extra["name"] = name
    if description is not None:
        extra["description"] = description
    row = con.execute("SELECT id FROM criteria WHERE key = ?", (key,)).fetchone()
    if row is None and "name" not in extra:
        extra["name"] = key.replace("_", " ").title()
    return _get_or_create(con, "criteria", {"key": key}, extra or None)


def prompt_id(con, external_id, category, prompt, reference):
    return _get_or_create(
        con, "prompts", {"external_id": external_id},
        {"category": category, "prompt": prompt, "reference": json.dumps(reference, sort_keys=True)},
    )


def response_id(con, prompt_pk, model_pk, text):
    return _get_or_create(con, "responses", {"prompt_id": prompt_pk, "model_id": model_pk}, {"text": text})


def save_rubric(con, rubric):
    """Store a rubric and its weighted criteria. Re-saving the same name+version refreshes it."""
    rid = _get_or_create(
        con, "rubrics", {"name": rubric.name, "version": rubric.version},
        {"description": rubric.description, "scale_min": rubric.scale_min, "scale_max": rubric.scale_max},
    )
    con.execute("DELETE FROM rubric_criteria WHERE rubric_id = ?", (rid,))
    for c in rubric.criteria:
        cid = criterion_id(con, c.key, c.name, c.description)
        con.execute(
            "INSERT INTO rubric_criteria (rubric_id, criterion_id, weight, anchors) VALUES (?, ?, ?, ?)",
            (rid, cid, c.weight, json.dumps(c.anchors, sort_keys=True)),
        )
    return rid


def criterion_ids(con):
    return {r["key"]: r["id"] for r in con.execute("SELECT id, key FROM criteria")}


def counts(con):
    one = lambda q: con.execute(q).fetchone()[0]
    return {
        "prompts": one("SELECT COUNT(*) FROM prompts"),
        "responses": one("SELECT COUNT(*) FROM responses"),
        "models": one("SELECT COUNT(*) FROM models"),
        "human_raters": one("SELECT COUNT(*) FROM raters WHERE kind = 'human'"),
        "human_ratings": one("SELECT COUNT(*) FROM human_ratings"),
        "runs": one("SELECT COUNT(*) FROM runs WHERE status = 'done'"),
    }
