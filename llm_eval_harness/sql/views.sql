-- Reporting views. Recreated on every connect so they always match this file.

DROP VIEW IF EXISTS v_human_consensus;
CREATE VIEW v_human_consensus AS
SELECT response_id,
       criterion_id,
       AVG(score)              AS mean_score,
       MIN(score)              AS min_score,
       MAX(score)              AS max_score,
       MAX(score) - MIN(score) AS spread,
       COUNT(*)                AS n_raters
FROM human_ratings
GROUP BY response_id, criterion_id;

-- judge vs. human average per run, model and criterion
DROP VIEW IF EXISTS v_criterion_scores;
CREATE VIEW v_criterion_scores AS
SELECT js.run_id,
       m.name                        AS model,
       c.key                         AS criterion,
       c.name                        AS criterion_name,
       rc.weight,
       ROUND(AVG(js.score), 3)       AS judge_avg,
       ROUND(AVG(hc.mean_score), 3)  AS human_avg,
       COUNT(*)                      AS n
FROM judge_scores js
JOIN runs ru            ON ru.id = js.run_id
JOIN rubric_criteria rc ON rc.rubric_id = ru.rubric_id AND rc.criterion_id = js.criterion_id
JOIN criteria c         ON c.id = js.criterion_id
JOIN responses r        ON r.id = js.response_id
JOIN models m           ON m.id = r.model_id
LEFT JOIN v_human_consensus hc ON hc.response_id = js.response_id AND hc.criterion_id = js.criterion_id
GROUP BY js.run_id, m.name, c.key;

-- weighted overall score per response, from the judge and from the human consensus
DROP VIEW IF EXISTS v_response_scores;
CREATE VIEW v_response_scores AS
SELECT js.run_id,
       js.response_id,
       SUM(js.score * rc.weight) / SUM(rc.weight)            AS judge_weighted,
       SUM(hc.mean_score * rc.weight)
         / NULLIF(SUM(CASE WHEN hc.mean_score IS NOT NULL THEN rc.weight END), 0) AS human_weighted
FROM judge_scores js
JOIN runs ru            ON ru.id = js.run_id
JOIN rubric_criteria rc ON rc.rubric_id = ru.rubric_id AND rc.criterion_id = js.criterion_id
LEFT JOIN v_human_consensus hc ON hc.response_id = js.response_id AND hc.criterion_id = js.criterion_id
GROUP BY js.run_id, js.response_id;

DROP VIEW IF EXISTS v_model_leaderboard;
CREATE VIEW v_model_leaderboard AS
WITH per_model AS (
    SELECT rs.run_id,
           m.name                    AS model,
           AVG(rs.judge_weighted)    AS judge_score,
           AVG(rs.human_weighted)    AS human_score,
           COUNT(*)                  AS responses,
           SUM(rs.judge_weighted < 3) AS judge_fails
    FROM v_response_scores rs
    JOIN responses r ON r.id = rs.response_id
    JOIN models m    ON m.id = r.model_id
    GROUP BY rs.run_id, m.name
)
SELECT run_id,
       model,
       ROUND(judge_score, 3) AS judge_score,
       ROUND(human_score, 3) AS human_score,
       responses,
       judge_fails,
       RANK() OVER (PARTITION BY run_id ORDER BY judge_score DESC) AS judge_rank,
       RANK() OVER (PARTITION BY run_id ORDER BY human_score DESC) AS human_rank
FROM per_model;

DROP VIEW IF EXISTS v_category_scores;
CREATE VIEW v_category_scores AS
SELECT rs.run_id,
       p.category,
       m.name                           AS model,
       ROUND(AVG(rs.judge_weighted), 3) AS judge_score,
       ROUND(AVG(rs.human_weighted), 3) AS human_score
FROM v_response_scores rs
JOIN responses r ON r.id = rs.response_id
JOIN prompts p   ON p.id = r.prompt_id
JOIN models m    ON m.id = r.model_id
GROUP BY rs.run_id, p.category, m.name;

-- where the judge and the human panel disagree most; human spread flags rows the
-- humans could not agree on either (usually a rubric that needs a clearer anchor)
DROP VIEW IF EXISTS v_disagreement_hotspots;
CREATE VIEW v_disagreement_hotspots AS
SELECT js.run_id,
       js.response_id,
       p.external_id                        AS prompt_id,
       p.category,
       m.name                               AS model,
       c.key                                AS criterion,
       js.score                             AS judge_score,
       ROUND(hc.mean_score, 2)              AS human_mean,
       hc.min_score                         AS human_min,
       hc.max_score                         AS human_max,
       hc.spread                            AS human_spread,
       hc.n_raters,
       ROUND(js.score - hc.mean_score, 2)   AS gap,
       ROUND(ABS(js.score - hc.mean_score), 2) AS abs_gap,
       js.rationale
FROM judge_scores js
JOIN v_human_consensus hc ON hc.response_id = js.response_id AND hc.criterion_id = js.criterion_id
JOIN criteria c  ON c.id = js.criterion_id
JOIN responses r ON r.id = js.response_id
JOIN prompts p   ON p.id = r.prompt_id
JOIN models m    ON m.id = r.model_id;

-- each rating compared with the mean of the *other* raters on the same item (leave-one-out)
DROP VIEW IF EXISTS v_rating_deviation;
CREATE VIEW v_rating_deviation AS
SELECT hr.id                                   AS rating_id,
       hr.rater_id,
       hr.batch,
       hr.criterion_id,
       hr.score,
       hr.score - AVG(o.score)                 AS deviation
FROM human_ratings hr
JOIN human_ratings o
  ON o.response_id = hr.response_id
 AND o.criterion_id = hr.criterion_id
 AND o.rater_id <> hr.rater_id
GROUP BY hr.id;

-- rater drift: how each rater's leniency moves from batch to batch
DROP VIEW IF EXISTS v_rater_drift;
CREATE VIEW v_rater_drift AS
SELECT ra.name                                   AS rater,
       d.batch,
       MIN(hr.rated_on)                          AS rated_on,
       COUNT(*)                                  AS ratings,
       ROUND(AVG(d.score), 3)                    AS mean_score,
       ROUND(AVG(d.deviation), 3)                AS mean_deviation,
       ROUND(AVG(d.deviation) - FIRST_VALUE(AVG(d.deviation))
             OVER (PARTITION BY ra.name ORDER BY d.batch), 3) AS drift_from_first
FROM v_rating_deviation d
JOIN raters ra        ON ra.id = d.rater_id
JOIN human_ratings hr ON hr.id = d.rating_id
GROUP BY ra.name, d.batch;

-- per rater and criterion: consistently harsh (negative) or lenient (positive)
DROP VIEW IF EXISTS v_rater_bias;
CREATE VIEW v_rater_bias AS
SELECT ra.name                     AS rater,
       c.key                       AS criterion,
       COUNT(*)                    AS ratings,
       ROUND(AVG(d.deviation), 3)  AS mean_deviation
FROM v_rating_deviation d
JOIN raters ra   ON ra.id = d.rater_id
JOIN criteria c  ON c.id = d.criterion_id
GROUP BY ra.name, c.key;

DROP VIEW IF EXISTS v_run_history;
CREATE VIEW v_run_history AS
SELECT ru.id                 AS run_id,
       rb.name || ' v' || rb.version AS rubric,
       ra.name               AS judge,
       ru.status,
       ru.started_at,
       ru.finished_at,
       ru.scored,
       ru.total,
       (SELECT value FROM run_metrics m
         WHERE m.run_id = ru.id AND m.criterion = '*' AND m.metric = 'judge_human_qwk') AS judge_human_qwk
FROM runs ru
JOIN rubrics rb ON rb.id = ru.rubric_id
JOIN raters ra  ON ra.id = ru.judge_id;
