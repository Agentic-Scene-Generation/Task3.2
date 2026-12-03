"""Exact family-paired binary inference with visible unknown outcomes."""

from __future__ import annotations

from math import comb, fsum


def exact_mcnemar(rescues: int, regressions: int) -> float:
    """Two-sided exact conditional test given the discordant family count."""
    discordant = rescues + regressions
    small_tail = min(rescues, regressions)
    return min(
        1.0, 2 * sum(comb(discordant, k) for k in range(small_tail + 1)) / 2**discordant
    )


def _binomial_prob(n: int, k: int, p: float) -> float:
    return comb(n, k) * p**k * (1 - p) ** (n - k)


def exact_power(
    n: int, discordance: float, risk_difference: float, alpha: float = 0.05
) -> float:
    """Power under a three-category iid family model, averaged over discordance."""
    if not 0 <= abs(risk_difference) <= discordance <= 1 or n < 1 or not 0 < alpha < 1:
        raise ValueError("invalid paired power inputs")
    if discordance == 0:
        return 0.0
    rescue_prob = (discordance + risk_difference) / (2 * discordance)
    terms = []
    for d in range(1, n + 1):
        rejections = [
            _binomial_prob(d, r, rescue_prob)
            for r in range(d + 1)
            if exact_mcnemar(r, d - r) <= alpha
        ]
        terms.append(_binomial_prob(n, d, discordance) * fsum(rejections))
    return fsum(terms)


def _proportion_bounds(k: int, n: int, tail: float) -> tuple[float, float]:
    def solve(target: float, *, upper_tail: bool) -> float:
        lo, hi = 0.0, 1.0
        for _ in range(50):
            mid = (lo + hi) / 2
            if upper_tail:
                probability = fsum(_binomial_prob(n, j, mid) for j in range(k, n + 1))
                move_left = probability >= target
            else:
                probability = fsum(_binomial_prob(n, j, mid) for j in range(k + 1))
                move_left = probability <= target
            if move_left:
                hi = mid
            else:
                lo = mid
        return (lo + hi) / 2

    return (
        0.0 if k == 0 else solve(tail, upper_tail=True),
        1.0 if k == n else solve(tail, upper_tail=False),
    )


def summarize_binary(pairs: list[tuple[bool | None, bool | None]]) -> dict:
    """Summarize the assigned denominator, identified bounds, and complete-data test."""
    n = len(pairs)
    if not n:
        raise ValueError("at least one assigned family is required")
    if any(v is not None and type(v) is not bool for pair in pairs for v in pair):
        raise ValueError("binary evidence must contain only boolean or null")
    rescues = sum(a is False and b is True for a, b in pairs)
    regressions = sum(a is True and b is False for a, b in pairs)
    unknown = sum(a is None or b is None for a, b in pairs)
    lower = sum(int(b is True) - int(a is not False) for a, b in pairs) / n
    upper = sum(int(b is not False) - int(a is True) for a, b in pairs) / n
    interval = None
    if not unknown:
        # Two simultaneous 97.5% Clopper–Pearson intervals give at least
        # 95% joint coverage, even though the discordance types are dependent.
        rescue_bounds = _proportion_bounds(rescues, n, 0.0125)
        regression_bounds = _proportion_bounds(regressions, n, 0.0125)
        interval = [
            rescue_bounds[0] - regression_bounds[1],
            rescue_bounds[1] - regression_bounds[0],
        ]
    return {
        "assigned_families": n,
        "rescues": rescues,
        "regressions": regressions,
        "both_pass": sum(a is True and b is True for a, b in pairs),
        "both_fail": sum(a is False and b is False for a, b in pairs),
        "unknown_pairs": unknown,
        "risk_difference": (rescues - regressions) / n if not unknown else None,
        "identified_risk_difference_bounds": [lower, upper],
        "conservative_95pct_risk_difference_interval": interval,
        "exact_mcnemar_two_sided_p": (
            exact_mcnemar(rescues, regressions) if not unknown else None
        ),
    }
