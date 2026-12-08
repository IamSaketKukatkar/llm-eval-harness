"""Rubrics are TOML files: a scale, plus weighted criteria with score anchors."""
import tomllib
from dataclasses import dataclass, field
from pathlib import Path


class RubricError(ValueError):
    pass


@dataclass(frozen=True)
class Criterion:
    key: str
    name: str
    description: str
    weight: float
    anchors: dict = field(default_factory=dict)   # {"1": "...", "3": "...", "5": "..."}
    check: str = ""                               # which offline heuristic scores it (defaults to key)


@dataclass(frozen=True)
class Rubric:
    name: str
    version: str
    description: str
    scale_min: int
    scale_max: int
    criteria: tuple

    @property
    def scale(self):
        return list(range(self.scale_min, self.scale_max + 1))

    def criterion(self, key):
        for c in self.criteria:
            if c.key == key:
                return c
        raise KeyError(key)

    def weighted(self, scores):
        """Weighted average of {criterion_key: score} over the criteria present."""
        total = sum(c.weight for c in self.criteria if c.key in scores)
        if not total:
            return None
        return sum(scores[c.key] * c.weight for c in self.criteria if c.key in scores) / total


def parse_rubric(data):
    meta = data.get("rubric", {})
    scale = data.get("scale", {})
    lo, hi = int(scale.get("min", 1)), int(scale.get("max", 5))
    if lo >= hi:
        raise RubricError("scale.min must be lower than scale.max")

    raw = data.get("criteria", [])
    if not raw:
        raise RubricError("a rubric needs at least one [[criteria]] entry")
    keys = [c.get("key") for c in raw]
    if not all(keys) or len(set(keys)) != len(keys):
        raise RubricError("every criterion needs a unique key")

    weights = [float(c.get("weight", 1)) for c in raw]
    if any(w <= 0 for w in weights):
        raise RubricError("criterion weights must be positive")
    total = sum(weights)

    criteria = tuple(
        Criterion(
            key=c["key"],
            name=c.get("name", c["key"].replace("_", " ").title()),
            description=c.get("description", ""),
            weight=round(w / total, 4),          # normalised so weights always sum to 1
            anchors={str(k): v for k, v in c.get("anchors", {}).items()},
            check=c.get("check", c["key"]),
        )
        for c, w in zip(raw, weights)
    )
    for c in criteria:
        bad = [k for k in c.anchors if not k.isdigit() or not lo <= int(k) <= hi]
        if bad:
            raise RubricError(f"{c.key}: anchors outside the {lo}-{hi} scale: {bad}")

    return Rubric(
        name=meta.get("name", "rubric"),
        version=str(meta.get("version", "1")),
        description=meta.get("description", ""),
        scale_min=lo,
        scale_max=hi,
        criteria=criteria,
    )


def load_rubric(path):
    path = Path(path)
    with path.open("rb") as fh:
        try:
            data = tomllib.load(fh)
        except tomllib.TOMLDecodeError as exc:
            raise RubricError(f"{path.name}: {exc}") from exc
    return parse_rubric(data)


def list_rubrics(directory="rubrics"):
    return sorted(str(p) for p in Path(directory).glob("*.toml"))
