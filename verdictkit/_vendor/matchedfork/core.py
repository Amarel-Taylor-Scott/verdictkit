"""matchedfork — reproducible causal testing for interventions. Pure stdlib.

You changed X (a flag, an optimizer knob, a prompt) and Y moved. Did X *cause*
it, or was it noise, a confound, or something else that changed at the same time?
matchedfork answers that with **matched siblings**: run treatment and control
from an *identical* initial state and the *same* random seed, so the only
difference between the pair is the intervention. Pairing cancels the between-run
variance, and — crucially — it cancels confounds that ride along with the seed,
which an unmatched comparison would mistake for an effect.

You supply one function ``run(seed, config) -> metric``. matchedfork drives it
through four protocols:

* **matched effect** — the mean paired difference (treatment - control) with a
  bootstrap confidence interval;
* **sham** — an intervention matched in magnitude/cost but not mechanism; a real
  effect must beat its sham;
* **dose-response** — increasing intervention strength should move the metric
  monotonically if the effect is real;
* **knockout -> rescue** — removing X should erase the effect and restoring X
  should bring it back (necessity + sufficiency).

Deterministic given seeds. No numpy, no network.
"""

import math
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List


def _mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def _bootstrap_ci(values, alpha=0.05, n_boot=2000, seed=0):
    """Percentile bootstrap CI for the mean of ``values``."""
    rng = random.Random(seed)
    n = len(values)
    if n == 0:
        return (float("nan"), float("nan"))
    means = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += values[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo = means[max(0, int((alpha / 2) * n_boot) - 1)]
    hi = means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return (lo, hi)


@dataclass
class EffectResult:
    mean_effect: float
    ci_low: float
    ci_high: float
    n: int
    per_pair: List[float] = field(default_factory=list)

    @property
    def significant(self):
        """Does the confidence interval exclude zero?"""
        return self.ci_low > 0.0 or self.ci_high < 0.0


def matched_effect(run: Callable, treatment, control, seeds, alpha=0.05,
                   n_boot=2000, boot_seed=0):
    """Paired treatment-minus-control effect over ``seeds`` (matched siblings).

    ``run(seed, config)`` is called with the *same* seed for treatment and
    control, so their difference isolates the intervention.
    """
    diffs = [run(s, treatment) - run(s, control) for s in seeds]
    lo, hi = _bootstrap_ci(diffs, alpha, n_boot, boot_seed)
    return EffectResult(_mean(diffs), lo, hi, len(diffs), diffs)


def unmatched_effect(run: Callable, treatment, control, treat_seeds,
                     control_seeds, alpha=0.05, n_boot=2000, boot_seed=0):
    """Two-sample treatment-vs-control effect using *different* seeds for each
    arm — the naive comparison matched forking is meant to replace. Provided so
    you can see it get fooled by a seed-borne confound."""
    t = [run(s, treatment) for s in treat_seeds]
    c = [run(s, control) for s in control_seeds]
    rng = random.Random(boot_seed)
    means = []
    for _ in range(n_boot):
        mt = sum(t[rng.randrange(len(t))] for _ in range(len(t))) / len(t)
        mc = sum(c[rng.randrange(len(c))] for _ in range(len(c))) / len(c)
        means.append(mt - mc)
    means.sort()
    lo = means[max(0, int((alpha / 2) * n_boot) - 1)]
    hi = means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return EffectResult(_mean(t) - _mean(c), lo, hi, min(len(t), len(c)))


@dataclass
class ShamResult:
    real: EffectResult
    sham: EffectResult

    @property
    def mechanism_specific(self):
        """The real intervention has an effect and clearly beats its sham."""
        return (self.real.significant
                and abs(self.real.mean_effect) > 2 * abs(self.sham.mean_effect)
                and not (self.sham.significant
                         and abs(self.sham.mean_effect) >= abs(self.real.mean_effect)))


def sham_test(run: Callable, treatment, control, sham, seeds, **kw):
    """Compare the real intervention's matched effect to a sham's. A sham matches
    the intervention's surface (magnitude, cost) but not its mechanism; if it
    reproduces the effect, the effect is not mechanism-specific."""
    real = matched_effect(run, treatment, control, seeds, **kw)
    shameff = matched_effect(run, sham, control, seeds, **kw)
    return ShamResult(real=real, sham=shameff)


@dataclass
class DoseResult:
    doses: List[float]
    effects: List[float]
    monotone: bool
    spearman: float


def _spearman(x, y):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for rank, i in enumerate(order):
            r[i] = rank
        return r
    rx, ry = ranks(x), ranks(y)
    n = len(x)
    mx, my = _mean(rx), _mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den > 0 else 0.0


def dose_response(run: Callable, control, dose_configs, doses, seeds,
                  tol=1e-9, **kw):
    """Matched effect at each increasing dose. A real causal effect should be
    (weakly) monotone in the dose; ``dose_configs`` are configs of increasing
    strength and ``doses`` their numeric levels."""
    effects = [matched_effect(run, dc, control, seeds, **kw).mean_effect
               for dc in dose_configs]
    monotone = all(effects[i + 1] >= effects[i] - tol for i in range(len(effects) - 1))
    return DoseResult(list(doses), effects, monotone, _spearman(doses, effects))


@dataclass
class KnockoutResult:
    baseline: float
    treat: float
    knockout: float
    rescue: float
    effect_when_on: EffectResult

    @property
    def toggles(self):
        """Effect present when on, and removing/restoring X returns to the
        matching phase (necessity + sufficiency)."""
        scale = max(abs(self.treat - self.baseline), 1e-9)
        returns_to_baseline = abs(self.knockout - self.baseline) <= 0.25 * scale
        rescue_restores = abs(self.rescue - self.treat) <= 0.25 * scale
        return (self.effect_when_on.significant and returns_to_baseline
                and rescue_restores)


def knockout_rescue(run: Callable, off_config, on_config, seeds, **kw):
    """Four-phase necessity/sufficiency test: baseline(off) -> treat(on) ->
    knockout(off) -> rescue(on). The effect should appear only in the on phases,
    vanish on knockout, and return on rescue."""
    base = _mean([run(s, off_config) for s in seeds])
    treat = _mean([run(s, on_config) for s in seeds])
    knock = _mean([run(s, off_config) for s in seeds])
    rescue = _mean([run(s, on_config) for s in seeds])
    eff = matched_effect(run, on_config, off_config, seeds, **kw)
    return KnockoutResult(base, treat, knock, rescue, eff)
