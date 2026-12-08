-- Normalised schema for evaluation runs. Safe to run repeatedly.
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS models (
    id    INTEGER PRIMARY KEY,
    name  TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS prompts (
    id           INTEGER PRIMARY KEY,
    external_id  TEXT NOT NULL UNIQUE,
    category     TEXT NOT NULL,
    prompt       TEXT NOT NULL,
    reference    TEXT NOT NULL DEFAULT '{}'      -- JSON: key points, known wrong claims, length target
);

CREATE TABLE IF NOT EXISTS responses (
    id         INTEGER PRIMARY KEY,
    prompt_id  INTEGER NOT NULL REFERENCES prompts(id) ON DELETE CASCADE,
    model_id   INTEGER NOT NULL REFERENCES models(id),
    text       TEXT NOT NULL,
    UNIQUE (prompt_id, model_id)
);

-- criteria are shared across rubrics, so human ratings collected once can be re-weighted
CREATE TABLE IF NOT EXISTS criteria (
    id           INTEGER PRIMARY KEY,
    key          TEXT NOT NULL UNIQUE,
    name         TEXT NOT NULL,
    description  TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS rubrics (
    id           INTEGER PRIMARY KEY,
    name         TEXT NOT NULL,
    version      TEXT NOT NULL,
    description  TEXT NOT NULL DEFAULT '',
    scale_min    INTEGER NOT NULL,
    scale_max    INTEGER NOT NULL,
    UNIQUE (name, version),
    CHECK (scale_min < scale_max)
);

CREATE TABLE IF NOT EXISTS rubric_criteria (
    rubric_id     INTEGER NOT NULL REFERENCES rubrics(id) ON DELETE CASCADE,
    criterion_id  INTEGER NOT NULL REFERENCES criteria(id),
    weight        REAL NOT NULL CHECK (weight > 0),
    anchors       TEXT NOT NULL DEFAULT '{}',
    PRIMARY KEY (rubric_id, criterion_id)
);

CREATE TABLE IF NOT EXISTS raters (
    id    INTEGER PRIMARY KEY,
    name  TEXT NOT NULL UNIQUE,
    kind  TEXT NOT NULL CHECK (kind IN ('human', 'judge'))
);

CREATE TABLE IF NOT EXISTS human_ratings (
    id            INTEGER PRIMARY KEY,
    rater_id      INTEGER NOT NULL REFERENCES raters(id),
    response_id   INTEGER NOT NULL REFERENCES responses(id) ON DELETE CASCADE,
    criterion_id  INTEGER NOT NULL REFERENCES criteria(id),
    score         INTEGER NOT NULL,
    batch         INTEGER NOT NULL DEFAULT 1,
    rated_on      TEXT,
    UNIQUE (rater_id, response_id, criterion_id)
);

CREATE TABLE IF NOT EXISTS runs (
    id           INTEGER PRIMARY KEY,
    rubric_id    INTEGER NOT NULL REFERENCES rubrics(id),
    judge_id     INTEGER NOT NULL REFERENCES raters(id),
    started_at   TEXT NOT NULL,
    finished_at  TEXT,
    status       TEXT NOT NULL DEFAULT 'running' CHECK (status IN ('running', 'done', 'failed')),
    total        INTEGER NOT NULL DEFAULT 0,
    scored       INTEGER NOT NULL DEFAULT 0,
    error        TEXT
);

CREATE TABLE IF NOT EXISTS judge_scores (
    id            INTEGER PRIMARY KEY,
    run_id        INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    response_id   INTEGER NOT NULL REFERENCES responses(id) ON DELETE CASCADE,
    criterion_id  INTEGER NOT NULL REFERENCES criteria(id),
    score         INTEGER NOT NULL,
    rationale     TEXT NOT NULL DEFAULT '',
    UNIQUE (run_id, response_id, criterion_id)
);

-- agreement numbers captured at the end of each run, so runs can be compared over time
CREATE TABLE IF NOT EXISTS run_metrics (
    run_id     INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    criterion  TEXT NOT NULL,              -- criterion key, or '*' for the whole rubric
    metric     TEXT NOT NULL,
    value      REAL,
    PRIMARY KEY (run_id, criterion, metric)
);

CREATE INDEX IF NOT EXISTS ix_responses_model   ON responses(model_id);
CREATE INDEX IF NOT EXISTS ix_human_resp_crit   ON human_ratings(response_id, criterion_id);
CREATE INDEX IF NOT EXISTS ix_human_rater_batch ON human_ratings(rater_id, batch);
CREATE INDEX IF NOT EXISTS ix_judge_run_crit    ON judge_scores(run_id, criterion_id);
