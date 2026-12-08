"""Judges score one response against every criterion of a rubric.

A judge is any object with a `name` and a `score(item, rubric) -> {criterion_key: Score}`
method. Two ship with the project:

- heuristic           offline and deterministic; the default, used by tests and CI
- openai-compatible   any chat-completions endpoint; needs JUDGE_API_KEY in the environment
"""
import os

from .base import Judge, JudgeConfigError, JudgeError, Score
from .heuristic import HeuristicJudge
from .openai_compatible import OpenAICompatibleJudge

JUDGES = {
    HeuristicJudge.name: HeuristicJudge,
    OpenAICompatibleJudge.name: OpenAICompatibleJudge,
}


def get_judge(name="heuristic", env=None):
    env = os.environ if env is None else env
    try:
        cls = JUDGES[name]
    except KeyError:
        raise JudgeConfigError(f"unknown judge '{name}', choose from: {', '.join(JUDGES)}") from None
    return cls.from_env(env)


def available_judges(env=None):
    env = os.environ if env is None else env
    return [{"name": n, "ready": cls.is_configured(env), "needs": cls.needs} for n, cls in JUDGES.items()]


__all__ = ["Judge", "JudgeConfigError", "JudgeError", "Score", "get_judge", "available_judges", "JUDGES"]
