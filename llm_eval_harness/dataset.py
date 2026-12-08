"""Load prompts, model responses and human ratings from plain files into the database.

data/<name>/prompts.jsonl        {"id", "category", "prompt", "reference": {...}}
data/<name>/responses.jsonl      {"prompt_id", "model", "response"}
data/<name>/human_ratings.csv    rater,prompt_id,model,criterion,score,batch,rated_on
"""
import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

from . import db


class DatasetError(ValueError):
    pass


@dataclass
class Item:
    """One response to score, with what a judge needs to see."""
    response_id: int
    prompt_id: str
    category: str
    prompt: str
    model: str
    response: str
    reference: dict = field(default_factory=dict)


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise DatasetError(f"{Path(path).name} line {n}: {exc.msg}") from exc
    return rows


def load_dataset(con, data_dir):
    """Idempotent: re-loading the same files updates rows in place instead of duplicating them."""
    data_dir = Path(data_dir)
    prompts = read_jsonl(data_dir / "prompts.jsonl")
    responses = read_jsonl(data_dir / "responses.jsonl")

    prompt_pk = {}
    for p in prompts:
        for key in ("id", "category", "prompt"):
            if key not in p:
                raise DatasetError(f"prompt is missing '{key}': {p}")
        prompt_pk[p["id"]] = db.prompt_id(con, p["id"], p["category"], p["prompt"], p.get("reference", {}))

    response_pk = {}
    for r in responses:
        if r.get("prompt_id") not in prompt_pk:
            raise DatasetError(f"response points at unknown prompt: {r.get('prompt_id')}")
        mid = db.model_id(con, r["model"])
        response_pk[(r["prompt_id"], r["model"])] = db.response_id(con, prompt_pk[r["prompt_id"]], mid, r["response"])

    n_ratings = 0
    ratings_file = data_dir / "human_ratings.csv"
    if ratings_file.exists():
        n_ratings = load_human_ratings(con, ratings_file, response_pk)
    con.commit()
    return {"prompts": len(prompt_pk), "responses": len(response_pk), "human_ratings": n_ratings}


def load_human_ratings(con, path, response_pk):
    count = 0
    with Path(path).open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            key = (row["prompt_id"], row["model"])
            if key not in response_pk:
                raise DatasetError(f"rating for unknown response: {key}")
            con.execute(
                """
                INSERT INTO human_ratings (rater_id, response_id, criterion_id, score, batch, rated_on)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT (rater_id, response_id, criterion_id)
                DO UPDATE SET score = excluded.score, batch = excluded.batch, rated_on = excluded.rated_on
                """,
                (
                    db.rater_id(con, row["rater"], "human"),
                    response_pk[key],
                    db.criterion_id(con, row["criterion"]),
                    int(row["score"]),
                    int(row.get("batch") or 1),
                    row.get("rated_on") or None,
                ),
            )
            count += 1
    return count


def items(con):
    rows = con.execute(
        """
        SELECT r.id AS response_id, p.external_id, p.category, p.prompt, p.reference,
               m.name AS model, r.text
        FROM responses r
        JOIN prompts p ON p.id = r.prompt_id
        JOIN models m  ON m.id = r.model_id
        ORDER BY p.external_id, m.name
        """
    )
    return [
        Item(r["response_id"], r["external_id"], r["category"], r["prompt"], r["model"], r["text"],
             json.loads(r["reference"] or "{}"))
        for r in rows
    ]
