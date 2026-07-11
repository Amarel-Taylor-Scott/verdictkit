"""Anytime-valid sequential testing by betting (e-processes). Pure stdlib.

A p-value is only valid if you look once. Peek at it repeatedly — "is it
significant yet?" — and your false-positive rate balloons. An **e-process**
fixes that. It is a running *wealth* that starts at 1 and, under the null,
never grows in expectation (a non-negative supermartingale). By Ville's
inequality the probability it *ever* exceeds ``1/alpha`` is at most ``alpha`` —
so you may monitor it continuously, stop whenever you like, and reject the null
the moment wealth crosses ``1/alpha``, with the type-I error still controlled.

We test ``H0: mean(x_t) <= mu0`` for outcomes ``x_t in [0, 1]`` by *betting*:

    wealth_t = wealth_{t-1} * (1 + lambda_t * (x_t - mu0))

with ``lambda_t`` chosen **predictably** (from the past only) and kept in
``[0, 1/mu0)`` so each factor is non-negative. Under H0 each factor has
conditional mean ``<= 1``, so wealth is a supermartingale — that is the whole
guarantee. The ``validate`` module checks empirically that continuous monitoring
keeps type-I error at or below ``alpha`` while a naive repeated z-test does not.
"""

import math
from dataclasses import dataclass, field
from typing import List, Optional


class EProcess:
    """A betting e-process for ``H0: mean <= mu0``, outcomes in ``[0, 1]``.

    ``strategy="fixed"`` bets a constant fraction ``lam`` of the maximal safe
    bet each step. ``strategy="adaptive"`` grows the bet with the observed
    surplus over ``mu0`` (still predictable, so still valid).
    """

    def __init__(self, mu0=0.5, strategy="adaptive", lam=0.5, cap=0.9):
        if not 0.0 < mu0 < 1.0:
            raise ValueError("mu0 must be in (0, 1)")
        if strategy not in ("fixed", "adaptive"):
            raise ValueError("strategy must be 'fixed' or 'adaptive'")
        if not 0.0 <= cap < 1.0:
            raise ValueError("cap must be in [0, 1)")
        self.mu0 = float(mu0)
        self.strategy = strategy
        self.lam = float(lam)
        self.cap = float(cap)
        self.lam_max = self.cap / self.mu0          # keeps factors non-negative
        self.wealth = 1.0
        self.log_wealth = 0.0
        self.n = 0
        self._sum = 0.0                              # running sum of past x (predictable)
        self._sumsq = 0.0

    def _next_lambda(self):
        if self.strategy == "fixed":
            return min(self.lam * self.lam_max, self.lam_max)
        # adaptive (aGRAPA-style): a Kelly-optimal bet estimated from the past
        # mean and variance, capped at half the maximal safe bet for stability.
        if self.n < 1:
            return 0.1 * self.lam_max                # tiny warm-up bet
        m = self._sum / self.n
        v = max(self._sumsq / self.n - m * m, 1e-4)
        lam = max(0.0, (m - self.mu0) / v)
        return min(lam, 0.5 * self.lam_max)

    def update(self, x):
        """Fold in one outcome ``x in [0, 1]``; return the current wealth."""
        x = float(x)
        if not -1e-9 <= x <= 1.0 + 1e-9:
            raise ValueError("outcome must be in [0, 1]")
        lam = self._next_lambda()
        factor = 1.0 + lam * (x - self.mu0)
        factor = max(factor, 1e-300)
        self.wealth *= factor
        self.log_wealth += math.log(factor)
        self._sum += x
        self._sumsq += x * x
        self.n += 1
        return self.wealth

    def rejected(self, alpha):
        """Has wealth crossed the ``1/alpha`` boundary (anytime-valid reject)?"""
        return self.wealth >= 1.0 / alpha

    @property
    def evalue(self):
        return self.wealth


@dataclass
class SeqResult:
    rejected: bool
    reject_at: Optional[int]         # 1-based index where wealth first crossed, else None
    final_wealth: float
    wealth_curve: List[float] = field(default_factory=list)


def evalue_test(outcomes, mu0=0.5, alpha=0.05, strategy="adaptive", lam=0.5, cap=0.9):
    """Run an :class:`EProcess` over ``outcomes`` and report the first crossing.

    Because the test is anytime-valid, ``reject_at`` is a genuine stopping time:
    you could have stopped there and the ``alpha`` guarantee still holds.
    """
    ep = EProcess(mu0=mu0, strategy=strategy, lam=lam, cap=cap)
    curve = []
    reject_at = None
    for i, x in enumerate(outcomes, 1):
        w = ep.update(x)
        curve.append(w)
        if reject_at is None and w >= 1.0 / alpha:
            reject_at = i
    return SeqResult(rejected=reject_at is not None, reject_at=reject_at,
                     final_wealth=ep.wealth, wealth_curve=curve)


def paired_outcomes(candidate, baseline):
    """Map paired scores to ``[0, 1]`` outcomes for testing 'candidate beats
    baseline': 1 if candidate wins the pair, 0.5 on a tie, 0 if baseline wins.
    Then ``H0: mean <= 0.5`` is 'candidate is no better than baseline'."""
    out = []
    for c, b in zip(candidate, baseline):
        out.append(1.0 if c > b else (0.0 if c < b else 0.5))
    return out
