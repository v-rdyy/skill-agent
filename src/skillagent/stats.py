"""Error bars that treat tasks from one skill as related."""

import math
from collections import defaultdict
from statistics import NormalDist, mean


def t_value(df: int) -> float:
    """Two-sided 95% t value, by series, within 1% of the exact value from df = 4 up."""
    if df < 4:
        return {1: 12.706, 2: 4.303, 3: 3.182}[df]
    z = NormalDist().inv_cdf(0.975)
    return (z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)
            + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * df**3))


def clustered_margin(values: list[float], clusters: list[str]) -> float | None:
    """Half width of a 95% interval for the mean. None with fewer than two clusters."""
    groups: dict[str, float] = defaultdict(float)
    center = mean(values)
    for v, c in zip(values, clusters, strict=True):
        groups[c] += v - center
    k = len(groups)
    if k < 2:
        return None
    return t_value(k - 1) * math.sqrt(k / (k - 1) * sum(g * g for g in groups.values())) / len(
        values)


def wilson_margin(p: float, n: int) -> float:
    """Distance from p to the far end of the 95% Wilson interval. That interval is not centered
    on p, so its half width would be too short. Never shrinks to zero."""
    z = NormalDist().inv_cdf(0.975)
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z / (1 + z * z / n) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return half + abs(p - center)


def accuracy(correct: list[bool], skills: list[str], tasks: list[str]) -> tuple[float, float]:
    """Mean and 95% margin. Takes the wider of two margins, because grouping by skill is
    unreliable with few skills. More seeds do not count as more tasks."""
    values = [float(c) for c in correct]
    p = mean(values)
    return p, max(wilson_margin(p, len(set(tasks))), clustered_margin(values, skills) or 0.0)


def paired_difference(a: dict[str, float], b: dict[str, float], skill_of: dict[str, str]
                      ) -> tuple[float, float | None]:
    """Mean of b - a over the same tasks, with a 95% margin grouped by skill."""
    if a.keys() != b.keys():
        raise ValueError("the two settings ran different tasks")
    tasks = sorted(a)
    diffs = [b[t] - a[t] for t in tasks]
    skills = [skill_of[t] for t in tasks]
    return mean(diffs), clustered_margin(diffs, skills if len(set(skills)) > 1 else tasks)
