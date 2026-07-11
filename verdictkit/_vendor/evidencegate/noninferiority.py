"""Noninferiority gate: a protected metric must stay within a margin of a
reference, with a real confidence guarantee. Pure stdlib.

You ship a change and need to *prove* it didn't quietly regress a protected
metric (safety, calibration, latency-as-a-score). A noninferiority test asks:
is the candidate's metric within ``margin`` of the reference, at confidence
``1 - alpha``? It passes only if the *lower* confidence bound on the difference
``mean(candidate) - mean(reference)`` is at least ``-margin`` — so a genuine
regression larger than the margin fails, and passing means the regression (if
any) is provably small.
"""

import math
import random
from dataclasses import dataclass


@dataclass
class NIResult:
    passed: bool
    diff: float                 # mean(candidate) - mean(reference)
    lower_bound: float          # (1 - alpha) lower confidence bound on diff
    margin: float
    method: str


def _hoeffding_halfwidth(n, value_range, alpha):
    # one-sided Hoeffding bound on the mean of a bounded variable
    return value_range * math.sqrt(math.log(1.0 / alpha) / (2.0 * n))


def noninferiority(candidate, reference, margin, alpha=0.05, paired=True,
                   value_range=1.0, method="bootstrap", n_boot=2000, seed=0):
    """Test whether ``candidate`` is noninferior to ``reference`` by ``margin``.

    ``paired=True`` (default) uses per-item differences (both lists same length,
    aligned) — tighter and the common case for a before/after comparison.
    ``method="hoeffding"`` gives a deterministic distribution-free bound;
    ``method="bootstrap"`` gives a seeded percentile lower bound.
    """
    cand = [float(x) for x in candidate]
    ref = [float(x) for x in reference]
    if paired:
        if len(cand) != len(ref):
            raise ValueError("paired test needs equal-length inputs")
        diffs = [c - r for c, r in zip(cand, ref)]
        diff = sum(diffs) / len(diffs)
        if method == "hoeffding":
            hw = _hoeffding_halfwidth(len(diffs), 2.0 * value_range, alpha)
            lower = diff - hw
        elif method == "bootstrap":
            lower = _bootstrap_lower(diffs, alpha, n_boot, seed)
        else:
            raise ValueError("method must be 'hoeffding' or 'bootstrap'")
    else:
        diff = sum(cand) / len(cand) - sum(ref) / len(ref)
        if method == "hoeffding":
            hw = (_hoeffding_halfwidth(len(cand), value_range, alpha / 2)
                  + _hoeffding_halfwidth(len(ref), value_range, alpha / 2))
            lower = diff - hw
        elif method == "bootstrap":
            lower = _bootstrap_lower_two(cand, ref, alpha, n_boot, seed)
        else:
            raise ValueError("method must be 'hoeffding' or 'bootstrap'")
    return NIResult(passed=lower >= -margin, diff=diff, lower_bound=lower,
                    margin=margin, method=method)


def _bootstrap_lower(diffs, alpha, n_boot, seed):
    rng = random.Random(seed)
    n = len(diffs)
    means = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n))
        means.append(s / n)
    means.sort()
    return means[max(0, int(alpha * n_boot) - 1)]


def _bootstrap_lower_two(cand, ref, alpha, n_boot, seed):
    rng = random.Random(seed)
    nc, nr = len(cand), len(ref)
    diffs = []
    for _ in range(n_boot):
        mc = sum(cand[rng.randrange(nc)] for _ in range(nc)) / nc
        mr = sum(ref[rng.randrange(nr)] for _ in range(nr)) / nr
        diffs.append(mc - mr)
    diffs.sort()
    return diffs[max(0, int(alpha * n_boot) - 1)]
