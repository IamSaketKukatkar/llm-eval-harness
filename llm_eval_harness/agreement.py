"""Agreement statistics, implemented with the standard library only.

- cohen_kappa:        two raters, unweighted / linear / quadratic weights
- fleiss_kappa:       any fixed number of raters per item (nominal)
- krippendorff_alpha: any number of raters, missing values allowed (nominal / interval)
- spearman:           rank correlation, average ranks for ties

Every function returns None when the statistic is undefined (for example when there is no
variation at all), so callers can show "n/a" instead of a misleading number.
"""
from collections import Counter
from itertools import combinations
from math import sqrt


def cohen_kappa(a, b, categories=None, weights=None):
    """Cohen's kappa for two raters who rated the same items.

    weights: None (unweighted), "linear" or "quadratic". Weighted kappa is the right choice
    for ordinal 1-5 scales, where 4 vs 5 is a smaller disagreement than 1 vs 5.
    """
    if len(a) != len(b):
        raise ValueError("both raters must rate the same items")
    if not a:
        return None
    cats = sorted(set(categories or []) | set(a) | set(b))
    k = len(cats)
    index = {c: i for i, c in enumerate(cats)}
    n = len(a)

    observed = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b):
        observed[index[x]][index[y]] += 1 / n
    row = [sum(r) for r in observed]
    col = [sum(observed[i][j] for i in range(k)) for j in range(k)]

    def weight(i, j):
        if weights is None:
            return 0.0 if i == j else 1.0
        span = (k - 1) or 1
        if weights == "linear":
            return abs(i - j) / span
        if weights == "quadratic":
            return (i - j) ** 2 / span ** 2
        raise ValueError(f"unknown weights: {weights}")

    obs = sum(weight(i, j) * observed[i][j] for i in range(k) for j in range(k))
    exp = sum(weight(i, j) * row[i] * col[j] for i in range(k) for j in range(k))
    if exp == 0:
        return None
    return 1 - obs / exp


def fleiss_kappa(counts):
    """Fleiss' kappa from an items x categories matrix of counts.

    counts[i][j] = how many raters put item i in category j. Every row must sum to the
    same number of raters.
    """
    if not counts:
        return None
    n = sum(counts[0])
    if n < 2 or any(sum(row) != n for row in counts):
        raise ValueError("every item needs the same number (>= 2) of ratings")
    items = len(counts)
    p_i = [(sum(c * c for c in row) - n) / (n * (n - 1)) for row in counts]
    p_bar = sum(p_i) / items
    p_j = [sum(row[j] for row in counts) / (items * n) for j in range(len(counts[0]))]
    p_e = sum(p * p for p in p_j)
    if p_e == 1:
        return None
    return (p_bar - p_e) / (1 - p_e)


def fleiss_from_ratings(units, categories):
    """Fleiss' kappa from {item: [score, score, ...]}; items without a full set of ratings are skipped."""
    full = max((len(v) for v in units.values()), default=0)
    rows = []
    for scores in units.values():
        if len(scores) == full:
            c = Counter(scores)
            rows.append([c.get(cat, 0) for cat in categories])
    return fleiss_kappa(rows) if rows and full >= 2 else None


def krippendorff_alpha(units, metric="interval"):
    """Krippendorff's alpha. units: {item: [values from whichever raters rated it]}.

    Items with fewer than two values are not pairable and are ignored, so missing ratings
    are handled naturally.
    """
    if metric == "nominal":
        delta = lambda x, y: 0.0 if x == y else 1.0
    elif metric == "interval":
        delta = lambda x, y: float(x - y) ** 2
    else:
        raise ValueError(f"unknown metric: {metric}")

    pairable = [list(v) for v in units.values() if len(v) >= 2]
    n = sum(len(v) for v in pairable)
    if n < 2:
        return None

    d_obs = 0.0
    for values in pairable:
        m = len(values)
        d_obs += sum(delta(x, y) for x, y in combinations(values, 2)) * 2 / (m - 1)
    d_obs /= n

    # expected disagreement: all pairs of pairable values, regardless of item
    counts = Counter(v for values in pairable for v in values)
    vals = list(counts)
    d_exp = sum(counts[x] * counts[y] * delta(x, y) for x in vals for y in vals) / (n * (n - 1))
    if d_exp == 0:
        return None
    return 1 - d_obs / d_exp


def _ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for t in range(i, j + 1):
            ranks[order[t]] = avg
        i = j + 1
    return ranks


def pearson(x, y):
    n = len(x)
    if n < 2:
        return None
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx == 0 or syy == 0:
        return None
    return sxy / sqrt(sxx * syy)


def spearman(x, y):
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")
    return pearson(_ranks(x), _ranks(y))


def interpret(value):
    """Landis & Koch style label, handy for reports."""
    if value is None:
        return "n/a"
    for limit, label in ((0, "poor"), (0.2, "slight"), (0.4, "fair"), (0.6, "moderate"), (0.8, "substantial")):
        if value <= limit:
            return label
    return "almost perfect"
