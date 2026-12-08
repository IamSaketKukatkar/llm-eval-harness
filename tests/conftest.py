from pathlib import Path

import pytest

from llm_eval_harness import db
from llm_eval_harness.dataset import load_dataset
from llm_eval_harness.judges import HeuristicJudge
from llm_eval_harness.rubric import load_rubric
from llm_eval_harness.runner import run_eval

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "sample"
RUBRICS = ROOT / "rubrics"


@pytest.fixture
def rubric():
    return load_rubric(RUBRICS / "assistant_quality.toml")


@pytest.fixture
def con(tmp_path):
    c = db.connect(tmp_path / "eval.db")
    load_dataset(c, DATA)
    yield c
    c.close()


@pytest.fixture
def run_id(con, rubric):
    return run_eval(con, rubric, HeuristicJudge())
