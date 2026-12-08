from dataclasses import dataclass


class JudgeError(RuntimeError):
    """The judge could not produce a usable score."""


class JudgeConfigError(JudgeError):
    """The judge is missing configuration (for example an API key)."""


@dataclass(frozen=True)
class Score:
    value: int
    rationale: str = ""


class Judge:
    name = "base"
    needs = ""          # human-readable configuration hint for the dashboard

    @classmethod
    def is_configured(cls, env):
        return True

    @classmethod
    def from_env(cls, env):
        return cls()

    def score(self, item, rubric):
        """Return {criterion_key: Score} for every criterion in the rubric."""
        raise NotImplementedError


def clamp(value, rubric):
    return max(rubric.scale_min, min(rubric.scale_max, int(round(value))))
