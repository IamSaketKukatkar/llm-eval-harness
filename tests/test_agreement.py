"""Agreement statistics checked against published worked examples."""
import pytest

from llm_eval_harness.agreement import (cohen_kappa, fleiss_kappa, interpret, krippendorff_alpha,
                                        spearman)

# Krippendorff (2011), "Computing Krippendorff's Alpha-Reliability": 4 observers, 12 units, gaps allowed
_ = None
KRIPP = [
    [1, 2, 3, 3, 2, 1, 4, 1, 2, _, _, _],
    [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, _, 3],
    [_, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, _],
    [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, _],
]


def kripp_units():
    return {u: [row[u] for row in KRIPP if row[u] is not None] for u in range(12)}


def test_cohen_kappa_textbook_example():
    # 50 items: both yes 20, A yes/B no 5, A no/B yes 10, both no 15 -> kappa 0.4
    a = ["yes"] * 25 + ["no"] * 25
    b = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15
    assert cohen_kappa(a, b) == pytest.approx(0.4)


def test_weighted_kappa_rewards_near_misses():
    a = [1, 2, 3, 4, 5, 5, 4, 3]
    near = [2, 2, 3, 5, 5, 4, 4, 3]       # off by one at most
    far = [5, 2, 3, 1, 5, 1, 4, 3]        # same number of misses, but far apart
    scale = [1, 2, 3, 4, 5]
    assert cohen_kappa(a, a, scale, "quadratic") == pytest.approx(1.0)
    assert cohen_kappa(a, near, scale, "quadratic") > cohen_kappa(a, far, scale, "quadratic")
    assert cohen_kappa(a, near, scale, "linear") > cohen_kappa(a, near, scale)


def test_kappa_is_undefined_without_variation():
    assert cohen_kappa([5, 5, 5], [5, 5, 5]) is None
    with pytest.raises(ValueError):
        cohen_kappa([1, 2], [1])


def test_fleiss_kappa_wikipedia_example():
    counts = [[0, 0, 0, 0, 14], [0, 2, 6, 4, 2], [0, 0, 3, 5, 6], [0, 3, 9, 2, 0], [2, 2, 8, 1, 1],
              [7, 7, 0, 0, 0], [3, 2, 6, 3, 0], [2, 5, 3, 2, 2], [6, 5, 2, 1, 0], [0, 2, 2, 3, 7]]
    assert fleiss_kappa(counts) == pytest.approx(0.210, abs=5e-4)
    with pytest.raises(ValueError):
        fleiss_kappa([[1, 1], [3, 0]])


def test_krippendorff_alpha_matches_published_values_with_missing_data():
    assert krippendorff_alpha(kripp_units(), "nominal") == pytest.approx(0.743, abs=5e-4)
    assert krippendorff_alpha(kripp_units(), "interval") == pytest.approx(0.849, abs=5e-4)


def test_spearman_handles_ties_and_interpretation_labels():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 2, 2, 3], [1, 2, 3, 3]) == pytest.approx(5 / 6)   # average ranks for ties
    assert interpret(0.85) == "almost perfect"
    assert interpret(0.5) == "moderate"
    assert interpret(None) == "n/a"
