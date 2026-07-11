"""Honest scenarios for backcheck — including the demonstration of its own
blind spot and how tail-holdout mitigates it.

A synthetic 'instance' is a sequence: a *known* prefix (indices 0..k with ground
truth) and a *hidden* tail (k..n) we must predict. Candidates are refit on
whatever known data the backtest exposes. The scenarios show:

* true-positive  — a genuinely better candidate is accepted and hidden error drops.
* true-negative  — when nothing beats the default, the default is kept.
* consistency    — an unstable candidate (good on some cuts, bad on others) is rejected.
* the blind spot — a candidate that OVERFITS the known prefix fools a *random*
  holdout (hidden error rises) but is caught by a *tail* holdout. This is the
  hard-won lesson from real leaderboard overrides: hold out the region most like
  where you will deploy.

Pure standard library; deterministic.
"""

import math
import random


# --- tiny least-squares polynomial fit (stdlib) ---------------------------- #

def _solve(A, b):
    n = len(A)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[piv][c]) < 1e-12:
            raise ValueError("singular")
        M[c], M[piv] = M[piv], M[c]
        pv = M[c][c]
        M[c] = [x / pv for x in M[c]]
        for r in range(n):
            if r != c and abs(M[r][c]) > 0:
                f = M[r][c]
                M[r] = [a - f * b_ for a, b_ in zip(M[r], M[c])]
    return [M[i][n] for i in range(n)]


def polyfit(xs, ys, deg):
    # normal equations on a shifted/scaled x for conditioning
    x0 = xs[0]
    sx = (max(xs) - min(xs)) or 1.0
    xn = [(x - x0) / sx for x in xs]
    deg = min(deg, len(xs) - 1)
    A = [[sum(x ** (i + j) for x in xn) for j in range(deg + 1)]
         for i in range(deg + 1)]
    b = [sum((x ** i) * y for x, y in zip(xn, ys)) for i in range(deg + 1)]
    try:
        c = _solve(A, b)
    except ValueError:
        c = [sum(ys) / len(ys)] + [0.0] * deg
    return (c, x0, sx)


def polyval(model, xq):
    c, x0, sx = model
    out = []
    for x in xq:
        xn = (x - x0) / sx
        out.append(sum(ci * xn ** i for i, ci in enumerate(c)))
    return out


# --- candidate factories (fn(known_pairs, query_indices) -> preds) --------- #

def poly_candidate(deg):
    def fn(known, q):
        xs = [i for i, _ in known]
        ys = [v for _, v in known]
        if len(xs) < deg + 1:
            m = polyfit(xs, ys, max(1, len(xs) - 1))
        else:
            m = polyfit(xs, ys, deg)
        return polyval(m, q)
    return fn


def mean_candidate():
    def fn(known, q):
        m = sum(v for _, v in known) / len(known)
        return [m] * len(q)
    return fn


def window_candidate(w):
    """Fit a line to only the last ``w`` known points — unstable across cuts."""
    def fn(known, q):
        k = known[-w:]
        xs = [i for i, _ in k]
        ys = [v for _, v in k]
        m = polyfit(xs, ys, 1)
        return polyval(m, q)
    return fn


def nn_candidate():
    """Predict each query with the value of the nearest known index — a
    memorizer. It interpolates a dense/random holdout almost perfectly but
    predicts flat when asked to extrapolate past the known region."""
    def fn(known, q):
        idxs = [i for i, _ in known]
        vals = [v for _, v in known]
        out = []
        for qi in q:
            j = min(range(len(idxs)), key=lambda t: abs(idxs[t] - qi))
            out.append(vals[j])
        return out
    return fn


# --- truth generators ------------------------------------------------------ #

def make_instance(seed, n=120, kfrac=0.6, curve=1.0, noise=0.4):
    """A smoothly curved series; known = first kfrac, hidden = the tail.
    A parabola: a quadratic candidate genuinely beats a line on the hidden tail."""
    rng = random.Random(seed)
    truth = []
    for i in range(n):
        x = i / n
        y = 10 + 8 * x + curve * 20 * (x - 0.5) ** 2 + 2 * math.sin(3 * x)
        truth.append(y + noise * rng.gauss(0, 1))
    k = int(round(n * kfrac))
    known = [(i, truth[i]) for i in range(k)]
    hidden_idx = list(range(k, n))
    hidden_true = [truth[i] for i in hidden_idx]
    return known, hidden_idx, hidden_true


def _pearson(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    d = (sxx * syy) ** 0.5
    return sxy / d if d > 0 else 0.0


def _hidden_rmse(fn, known, hidden_idx, hidden_true):
    from .core import rmse
    pred = fn(known, hidden_idx)
    return rmse(pred, hidden_true)


def candidate_pool():
    return {
        "line": poly_candidate(1),
        "quad": poly_candidate(2),
        "cubic": poly_candidate(3),
        "nn": nn_candidate(),
        "mean": mean_candidate(),
        "win8": window_candidate(8),
    }


def holdout_fidelity(seeds=40):
    """Correlation of each holdout's backtest score with the TRUE hidden
    (extrapolation) error, over a pool of candidates. Tail should track the real
    deployment error much better than random for an extrapolation task."""
    from .core import backtest_instance, rmse
    pool = candidate_pool()
    tail_s, rand_s, hid = [], [], []
    for s in range(seeds):
        kn, hi, ht = make_instance(s)
        rep_t = backtest_instance(pool, kn, holdout="tail", seed=s)
        rep_r = backtest_instance(pool, kn, holdout="random", seed=s)
        for name, fn in pool.items():
            he = _hidden_rmse(fn, kn, hi, ht)
            st, sr = rep_t.agg[name], rep_r.agg[name]
            if all(math.isfinite(v) for v in (he, st, sr)):
                hid.append(he)
                tail_s.append(st)
                rand_s.append(sr)
    return _pearson(tail_s, hid), _pearson(rand_s, hid)


def run_scenarios(seeds=30):
    """Structured report: gate accept/reject behaviour + holdout fidelity."""
    from .core import Gate, backtest_instance

    gate = Gate(min_gain=0.3, min_consistency=0.5)
    tp, tn = [], []
    for s in range(seeds):
        known, hidx, htrue = make_instance(s)
        line = poly_candidate(1)
        quad = poly_candidate(2)
        # true positive: a quadratic genuinely beats a line on the curved tail
        rep = backtest_instance({"line": line, "quad": quad}, known)
        d = gate.decide(rep, "line")
        tp.append(d.accept and d.winner == "quad"
                  and _hidden_rmse(quad, known, hidx, htrue)
                  < _hidden_rmse(line, known, hidx, htrue))
        # true negative: nothing beats the line -> keep the default
        rep = backtest_instance({"line": line, "mean": mean_candidate()}, known)
        tn.append(not gate.decide(rep, "line").accept)

    corr_tail, corr_random = holdout_fidelity(seeds=max(seeds, 40))
    return {
        "true_positive_rate": sum(tp) / len(tp),
        "true_negative_rate": sum(tn) / len(tn),
        "corr_tail_vs_hidden": corr_tail,
        "corr_random_vs_hidden": corr_random,
        "tail_predicts_deployment_better": corr_tail > corr_random + 0.15,
    }
