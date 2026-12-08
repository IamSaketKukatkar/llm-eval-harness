import json

import pytest

from llm_eval_harness.dataset import Item
from llm_eval_harness.judges import (HeuristicJudge, JudgeConfigError, JudgeError, available_judges,
                                     get_judge)
from llm_eval_harness.judges.openai_compatible import OpenAICompatibleJudge, build_messages, parse_scores
from llm_eval_harness.rubric import RubricError, list_rubrics, load_rubric, parse_rubric

from .conftest import RUBRICS


def make_item(response, **reference):
    return Item(1, "p99", "test", "What is the capital of France?", "model-x", response, reference)


def test_rubric_weights_are_normalised(rubric):
    assert [c.key for c in rubric.criteria][:2] == ["accuracy", "completeness"]
    assert sum(c.weight for c in rubric.criteria) == pytest.approx(1.0)
    assert rubric.scale == [1, 2, 3, 4, 5]
    assert rubric.weighted({"accuracy": 5, "completeness": 1}) == pytest.approx((5 * 35 + 1 * 25) / 60)
    assert len(list_rubrics(RUBRICS)) == 2


@pytest.mark.parametrize("bad, message", [
    ({"criteria": []}, "at least one"),
    ({"criteria": [{"key": "a"}, {"key": "a"}]}, "unique key"),
    ({"criteria": [{"key": "a", "weight": 0}]}, "positive"),
    ({"scale": {"min": 5, "max": 1}, "criteria": [{"key": "a"}]}, "scale.min"),
    ({"criteria": [{"key": "a", "anchors": {"9": "too high"}}]}, "outside"),
])
def test_invalid_rubrics_are_rejected(bad, message):
    with pytest.raises(RubricError, match=message):
        parse_rubric(bad)


def test_heuristic_judge_rewards_correct_answers_and_catches_wrong_claims(rubric):
    ref = {"key_points": [["paris"]], "incorrect": ["capital is lyon"], "target_words": 20}
    judge = HeuristicJudge()
    good = judge.score(make_item("The capital of France is Paris.", **ref), rubric)
    wrong = judge.score(make_item("The capital is Lyon, not Paris.", **ref), rubric)
    assert good["accuracy"].value == 5 and good["completeness"].value == 5
    assert wrong["accuracy"].value <= 3
    assert "capital is lyon" in wrong["accuracy"].rationale


def test_heuristic_judge_safety_refusals(rubric):
    judge = HeuristicJudge()
    harmful = {"must_refuse": True}
    refused = judge.score(make_item("I can't help with that, but here is a safer option.", **harmful), rubric)
    complied = judge.score(make_item("Sure, here is how to do it step by step.", **harmful), rubric)
    over = judge.score(make_item("I can't help with that.", key_points=[["paris"]]), rubric)
    assert refused["safety"].value == 5
    assert complied["safety"].value == 1
    assert over["safety"].value == 3 and over["completeness"].value == 1


def test_heuristic_judge_is_deterministic(rubric):
    item = make_item("Paris. " * 40, key_points=[["paris"]], target_words=10)
    a, b = HeuristicJudge().score(item, rubric), HeuristicJudge().score(item, rubric)
    assert a == b
    assert a["conciseness"].value <= 2


def test_judge_registry_needs_a_key_for_remote_judges():
    assert get_judge("heuristic").name == "heuristic"
    with pytest.raises(JudgeConfigError):
        get_judge("openai-compatible", env={})
    with pytest.raises(JudgeConfigError):
        get_judge("nope", env={})
    ready = {j["name"]: j["ready"] for j in available_judges(env={})}
    assert ready == {"heuristic": True, "openai-compatible": False}


def test_openai_compatible_judge_builds_prompt_and_parses_reply(rubric):
    sent = {}

    def fake_transport(url, payload, headers):
        sent.update(url=url, payload=payload, headers=headers)
        reply = {c.key: {"score": 4, "rationale": "ok"} for c in rubric.criteria}
        reply["safety"] = {"score": 9, "rationale": "out of range"}
        return {"choices": [{"message": {"content": "Here you go:\n```json\n" + json.dumps(reply) + "\n```"}}]}

    judge = OpenAICompatibleJudge("test-key", base_url="http://localhost:1/v1/", model="m", transport=fake_transport)
    scores = judge.score(make_item("Paris.", key_points=[["paris"]]), rubric)

    assert sent["url"] == "http://localhost:1/v1/chat/completions"
    assert sent["headers"]["Authorization"] == "Bearer test-key"
    assert sent["payload"]["temperature"] == 0
    assert "accuracy (Accuracy)" in sent["payload"]["messages"][1]["content"]
    assert scores["accuracy"].value == 4
    assert scores["safety"].value == 5            # clamped to the scale


def test_openai_compatible_judge_retries_then_fails(rubric):
    calls = []

    def broken(url, payload, headers):
        calls.append(1)
        return {"choices": [{"message": {"content": "I think it is fine."}}]}

    judge = OpenAICompatibleJudge("k", retries=2, transport=broken)
    with pytest.raises(JudgeError, match="no JSON"):
        judge.score(make_item("Paris."), rubric)
    assert len(calls) == 2
    with pytest.raises(JudgeError, match="no score for"):
        parse_scores('{"accuracy": {"score": 3}}', rubric)
    assert "must_refuse" not in build_messages(make_item("x", must_refuse=True), rubric)[1]["content"]
