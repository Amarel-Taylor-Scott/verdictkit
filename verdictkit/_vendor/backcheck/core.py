"""backcheck — trust-but-verify overrides via held-out backtesting.

You have a *default* prediction for each instance (a well, a user, a series) and
one or more *candidate* predictors (a lookup, a physics model, a different
model) that might be better. Before you trust a candidate, backcheck **hides a
slice of the ground truth you already have for that instance, refits every
candidate on the rest, and scores them on the hidden slice** — across several
cut points. A candidate is accepted only if it beats the default by a margin,
*consistently*. Optionally you blend toward it in proportion to how convincingly
it won.

The one design choice that matters: **where you hold out from.** If you will
deploy a candidate on the *future* / *extrapolated* part of an instance, hold
out the *tail* (the region nearest the deployment zone), not a random subset —
a candidate that overfits the known data will interpolate a random holdout
happily but stumble on a tail holdout. This is the difference between catching
an extrapolation failure and being fooled by it.

Everything is pure standard library and deterministic (any randomness takes an
explicit seed). A candidate is a callable ``fn(known_pairs, query_indices) ->
predictions`` where ``known_pairs`` is the ``(index, value)`` ground truth it is
allowed to see and it must return one prediction per query index.
"""

import math
import random
from dataclasses import dataclass, field
from statistics import median, pstdev
from typing import Callable, Dict, List, Optional, Tuple

Number = float
Pair = Tuple[int, Number]


# --------------------------------------------------------------------------- #
# metrics                                                                      #
# --------------------------------------------------------------------------- #

def rmse(pred, true):
    if len(pred) != len(true):
        raise ValueError("pred/true length mismatch")
    if not true:
        return math.inf
    return math.sqrt(sum((p - t) ** 2 for p, t in zip(pred, true)) / len(true))


def mae(pred, true):
    if len(pred) != len(true):
        raise ValueError("pred/true length mismatch")
    if not true:
        return math.inf
    return sum(abs(p - t) for p, t in zip(pred, true)) / len(true)


# --------------------------------------------------------------------------- #
# backtest report                                                              #
# --------------------------------------------------------------------------- #

@dataclass
class CutResult:
    frac: float
    cut: int
    holdout: int
    scores: Dict[str, float]           # candidate -> metric on the held-out slice


@dataclass
class InstanceReport:
    agg: Dict[str, float]              # candidate -> aggregated score (lower better)
    cuts: List[CutResult] = field(default_factory=list)

    def ranked(self):
        return sorted(self.agg.items(), key=lambda kv: kv[1])

    def best(self):
        return self.ranked()[0][0] if self.agg else None

    def score(self, name):
        return self.agg.get(name, math.inf)

    def beats_at_cuts(self, name, other, margin=0.0):
        """Fraction of cuts where ``name`` beats ``other`` by ``margin``."""
        n = ok = 0
        for c in self.cuts:
            if name in c.scores and other in c.scores:
                n += 1
                if c.scores[name] <= c.scores[other] - margin:
                    ok += 1
        return ok / n if n else 0.0


def backtest_instance(candidates: Dict[str, Callable], known: List[Pair],
                      cut_fracs=(0.55, 0.70, 0.84), metric=rmse,
                      holdout="tail", min_holdout=5, std_penalty=0.10,
                      seed=0) -> InstanceReport:
    """Backtest ``candidates`` on the known ground truth of one instance.

    ``known`` is a list of ``(index, value)`` pairs. For each cut fraction we
    split ``known`` into a train part and a held-out part, refit every candidate
    on the train part, predict the held-out indices, and score. ``holdout``:

    * ``"tail"``  — the held-out slice is the tail of ``known`` (best proxy for
      extrapolating past the known region — the recommended default).
    * ``"random"``— a random subset (seeded); use only when the deployment zone
      is in-distribution with the known data.

    The per-candidate aggregate is ``median(scores) + std_penalty*stdev(scores)``
    so an unstable candidate is penalized. Lower is better.
    """
    known = sorted(known, key=lambda p: p[0])
    n = len(known)
    per_cand: Dict[str, List[float]] = {name: [] for name in candidates}
    cuts: List[CutResult] = []
    rng = random.Random(seed)

    for frac in cut_fracs:
        cut = int(round(n * frac))
        cut = max(min_holdout, min(cut, n - min_holdout))
        if cut < min_holdout or n - cut < min_holdout:
            continue
        if holdout == "tail":
            train, hold = known[:cut], known[cut:]
        elif holdout == "random":
            idx = list(range(n))
            rng.shuffle(idx)
            hold_set = set(idx[cut:])
            train = [known[i] for i in range(n) if i not in hold_set]
            hold = [known[i] for i in range(n) if i in hold_set]
        else:
            raise ValueError("holdout must be 'tail' or 'random'")
        q_idx = [i for i, _ in hold]
        q_true = [v for _, v in hold]
        row = CutResult(frac=frac, cut=cut, holdout=len(hold), scores={})
        for name, fn in candidates.items():
            try:
                pred = list(fn(list(train), list(q_idx)))
                s = float(metric(pred, q_true))
                if not math.isfinite(s):
                    s = math.inf
            except Exception:
                s = math.inf
            per_cand[name].append(s)
            row.scores[name] = s
        cuts.append(row)

    agg = {}
    for name, scores in per_cand.items():
        finite = [s for s in scores if math.isfinite(s)]
        if not finite:
            agg[name] = math.inf
        elif len(finite) == 1:
            agg[name] = finite[0]
        else:
            agg[name] = median(finite) + std_penalty * pstdev(finite)
    return InstanceReport(agg=agg, cuts=cuts)


# --------------------------------------------------------------------------- #
# the gate                                                                     #
# --------------------------------------------------------------------------- #

@dataclass
class Decision:
    winner: str                 # the chosen candidate (may equal the default)
    accept: bool                # did a candidate beat the default enough?
    alpha: float                # blend weight toward the winner in [0, cap]
    reason: str
    gain: float = 0.0           # default_score - winner_score
    consistency: float = 0.0    # fraction of cuts the winner beat the default
    margin: float = 0.0         # runner-up_score - winner_score


@dataclass
class Gate:
    """Turns an InstanceReport into an accept/blend decision."""
    min_gain: float = 0.5           # winner must beat default by this (metric units)
    min_consistency: float = 0.5    # ...on at least this fraction of cuts
    max_winner_score: float = math.inf   # reject if even the winner is this bad
    base_alpha: float = 0.25        # blend floor when accepted
    gain_scale: float = 0.15        # extra alpha per unit gain (saturating)
    gain_ref: float = 5.0           # gain that saturates gain_scale
    cap: float = 0.6                # maximum blend weight

    def decide(self, report: InstanceReport, default: str) -> Decision:
        if default not in report.agg:
            raise ValueError("default %r not among candidates" % default)
        ranked = report.ranked()
        winner, wscore = ranked[0]
        dscore = report.score(default)
        if winner == default:
            return Decision(default, False, 0.0, "default already best",
                            gain=0.0)
        gain = dscore - wscore
        second = ranked[1][1] if len(ranked) > 1 else wscore
        margin = second - wscore
        consistency = report.beats_at_cuts(winner, default, margin=0.0)

        if (not math.isfinite(wscore) or wscore > self.max_winner_score
                or gain < self.min_gain or consistency < self.min_consistency):
            reason = ("winner too weak/inconsistent "
                      "(gain=%.3f cons=%.2f score=%.3f)"
                      % (gain, consistency, wscore))
            return Decision(default, False, 0.0, reason, gain, consistency, margin)

        alpha = self.base_alpha + self.gain_scale * min(gain, self.gain_ref) / self.gain_ref
        alpha = max(0.0, min(self.cap, alpha))
        return Decision(winner, True, alpha,
                        "accepted (gain=%.3f cons=%.2f margin=%.3f)"
                        % (gain, consistency, margin),
                        gain, consistency, margin)


def select(candidates: Dict[str, Callable], known: List[Pair], default: str,
           gate: Optional[Gate] = None, **backtest_kw):
    """Backtest + gate in one call → (Decision, InstanceReport)."""
    report = backtest_instance(candidates, known, **backtest_kw)
    return (gate or Gate()).decide(report, default), report


# --------------------------------------------------------------------------- #
# blending                                                                     #
# --------------------------------------------------------------------------- #

def blend(default_vals, cand_vals, alpha, ramp=False):
    """Move ``default_vals`` toward ``cand_vals`` by ``alpha`` per element.

    ``ramp=True`` eases the move in from 0 across the sequence (like the
    notebook's warm-up: trust the candidate more the further you are from the
    known region), which avoids a discontinuity at the handoff point.
    """
    if len(default_vals) != len(cand_vals):
        raise ValueError("length mismatch")
    n = len(default_vals)
    out = []
    for i, (d, c) in enumerate(zip(default_vals, cand_vals)):
        a = alpha
        if ramp and n > 1:
            a = alpha * (1.0 - math.exp(-i / max(1.0, 0.15 * n)))
        out.append((1.0 - a) * d + a * c)
    return out
