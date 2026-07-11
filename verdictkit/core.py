"""verdictkit — turn an experiment into a *defensible* verdict.

A composed honest-evaluation harness. You ran a change (a flag, an optimizer
knob, a prompt, a model) and something moved. Should you ship it? A single
number ("+2.3%!") answers nothing — it could be noise, a seed-borne confound, a
peeked p-value, or a primary win that quietly regressed a protected metric.
verdictkit runs the change through the checks that a defensible answer actually
requires, each drawn from a dedicated primitive, and returns one ``Verdict``:

* **Causal isolation** — `matchedfork`. Treatment and control from the *same*
  seed (matched siblings), so pairing cancels the between-run variance *and* the
  confounds that ride along with the seed. The point estimate a naive two-sample
  comparison would report is identical; what pairing buys is a trustworthy
  interval and immunity to seed confounds (shown in the demo).
* **Anytime-valid significance** — `evidencegate`. An e-process (testing by
  betting) over the per-seed win/loss stream: you may monitor it continuously
  and stop whenever, and the false-positive rate is still controlled — unlike a
  z-test you peeked at.
* **Protected-metric noninferiority** — `evidencegate`. A primary win must not
  come at the cost of a *provable* regression in a protected metric (safety,
  calibration, latency-as-a-score) beyond a stated margin.
* **Portfolio FDR + no double-spending** — `evidencegate`. Over a *stream* of
  experiments, LORD++ controls the false-discovery rate and an audit ledger
  refuses to let one evidence receipt back two claims.

There is also an **override** path (`adjudicate_override`, built on `backcheck`)
for the different question "should I let this candidate predictor override my
default on this instance?", answered by held-out backtesting rather than a
hypothesis test — so it deliberately does *not* feed the FDR stream.

Pure standard library (numpy is not required). Deterministic given seeds.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from ._deps import backcheck, evidencegate, matchedfork

ACCEPT = "ACCEPT"
REJECT = "REJECT"
INCONCLUSIVE = "INCONCLUSIVE"


@dataclass
class Verdict:
    """The unified outcome of an adjudication.

    ``decision`` is one of ``ACCEPT`` / ``REJECT`` / ``INCONCLUSIVE``. ``gates``
    maps each check to ``True`` (passed), ``False`` (failed) or ``None``
    (skipped / not applicable). ``evidence`` holds the raw numbers behind the
    call. ``p_anytime`` is a valid anytime p-value for the primary "no better
    than baseline" null (``1 / e-value``), suitable for feeding a
    :class:`Portfolio`; it is ``None`` for override verdicts.
    """
    decision: str
    kind: str                                  # "experiment" | "override"
    reasons: List[str] = field(default_factory=list)
    gates: Dict[str, Optional[bool]] = field(default_factory=dict)
    effect: Optional[float] = None
    evidence: Dict[str, object] = field(default_factory=dict)
    p_anytime: Optional[float] = None

    @property
    def accepted(self):
        return self.decision == ACCEPT

    @property
    def rejected(self):
        return self.decision == REJECT

    def __str__(self):
        head = "%s  [%s]" % (self.decision, self.kind)
        body = "\n".join("  - " + r for r in self.reasons)
        return head + ("\n" + body if body else "")


def _sign_outcome(diff, sign):
    """Map a paired (treatment-control) difference to a [0,1] win indicator,
    oriented so ``1`` == candidate is better. ``sign`` = +1 higher-is-better,
    -1 lower-is-better."""
    d = diff * sign
    return 1.0 if d > 0 else (0.0 if d < 0 else 0.5)


def adjudicate_experiment(run: Callable, treatment, control, seeds, *,
                          direction="higher", alpha=0.05,
                          protected_run: Optional[Callable] = None,
                          protected_margin: Optional[float] = None,
                          protected_direction="higher",
                          ni_method="bootstrap", n_boot=2000, boot_seed=0):
    """Adjudicate a treatment-vs-control experiment into a :class:`Verdict`.

    ``run(seed, config) -> float`` produces the **primary** metric.
    ``direction`` says whether higher or lower primary is better.
    ``protected_run`` (optional) produces a **protected** metric that must not
    regress by more than ``protected_margin`` (in ``protected_direction`` terms).

    Decision logic (a protected regression or a wrong-direction primary move
    both veto, even if the other signal is favourable):

    * **REJECT** if a protected metric is provably worse by more than the margin,
      or the primary effect is significant *in the wrong direction*;
    * **ACCEPT** if the matched primary effect is significant in the desired
      direction **and** the anytime-valid test rejects "no better", and no
      protected metric regressed;
    * **INCONCLUSIVE** otherwise (not enough evidence to ship *or* to reject).
    """
    seeds = list(seeds)
    if direction not in ("higher", "lower"):
        raise ValueError("direction must be 'higher' or 'lower'")
    if protected_run is not None and protected_margin is None:
        raise ValueError("protected_run requires protected_margin")
    sign = 1.0 if direction == "higher" else -1.0

    # 1) CAUSAL ISOLATION — matched siblings (matchedfork).
    matched = matchedfork.matched_effect(run, treatment, control, seeds,
                                         alpha=alpha, n_boot=n_boot,
                                         boot_seed=boot_seed)
    effect_dir = matched.mean_effect * sign          # >0 means "in the good direction"
    causal_sig = matched.significant

    # 2) ANYTIME-VALID SIGNIFICANCE — e-process over the paired win stream.
    outcomes = [_sign_outcome(d, sign) for d in matched.per_pair]
    seq = evidencegate.evalue_test(outcomes, mu0=0.5, alpha=alpha)
    p_anytime = min(1.0, 1.0 / seq.final_wealth) if seq.final_wealth > 0 else 1.0

    # 3) PROTECTED-METRIC NONINFERIORITY (optional).
    ni = None
    if protected_run is not None:
        psign = 1.0 if protected_direction == "higher" else -1.0
        cand_p = [psign * protected_run(s, treatment) for s in seeds]
        ref_p = [psign * protected_run(s, control) for s in seeds]
        ni = evidencegate.noninferiority(cand_p, ref_p, protected_margin,
                                         alpha=alpha, paired=True,
                                         method=ni_method, n_boot=n_boot,
                                         seed=boot_seed)

    # ---- combine -------------------------------------------------------------
    gates: Dict[str, Optional[bool]] = {
        "causal_significant": bool(causal_sig),
        "direction_ok": (bool(effect_dir > 0) if causal_sig else None),
        "anytime_significant": bool(seq.rejected),
        "protected_noninferior": (None if ni is None else bool(ni.passed)),
    }
    reasons: List[str] = []
    reasons.append("matched effect = %+.4g  (95%% CI [%.4g, %.4g], %s)"
                   % (matched.mean_effect, matched.ci_low, matched.ci_high,
                      "significant" if causal_sig else "n.s."))
    reasons.append("anytime e-value = %.3g%s  (reject 'no better'=%s)"
                   % (seq.final_wealth,
                      "" if seq.reject_at is None else " first crossed at t=%d" % seq.reject_at,
                      seq.rejected))
    if ni is not None:
        reasons.append("protected metric: diff=%+.4g lower-bound=%+.4g margin=%.4g -> %s"
                       % (ni.diff, ni.lower_bound, ni.margin,
                          "noninferior" if ni.passed else "REGRESSED"))

    protected_failed = ni is not None and not ni.passed
    wrong_direction = causal_sig and effect_dir < 0

    if protected_failed:
        decision = REJECT
        reasons.append("REJECT: protected metric provably regressed beyond the margin.")
    elif wrong_direction:
        decision = REJECT
        reasons.append("REJECT: primary metric significantly moved the wrong way.")
    elif causal_sig and effect_dir > 0 and seq.rejected:
        decision = ACCEPT
        reasons.append("ACCEPT: significant matched effect in the desired direction, "
                       "anytime-valid, no protected regression.")
    else:
        decision = INCONCLUSIVE
        reasons.append("INCONCLUSIVE: not enough evidence to ship or to reject.")

    evidence = {
        "mean_effect": matched.mean_effect,
        "ci_low": matched.ci_low, "ci_high": matched.ci_high, "n": matched.n,
        "e_value": seq.final_wealth, "reject_at": seq.reject_at,
        "win_rate": sum(outcomes) / len(outcomes) if outcomes else float("nan"),
        "direction": direction,
    }
    if ni is not None:
        evidence.update({"ni_diff": ni.diff, "ni_lower_bound": ni.lower_bound,
                         "ni_margin": ni.margin, "ni_method": ni.method})

    return Verdict(decision=decision, kind="experiment", reasons=reasons,
                   gates=gates, effect=matched.mean_effect, evidence=evidence,
                   p_anytime=p_anytime)


def adjudicate_override(candidates: Dict[str, Callable], known, default, *,
                        gate=None, **backtest_kw):
    """Adjudicate a *predictor override* into a :class:`Verdict` (backcheck).

    Different question, different statistical object: "should this candidate
    predictor override my ``default`` on this instance?", answered by holding
    out a slice of the instance's own ground truth and refitting — **not** a
    hypothesis test. Hence ``p_anytime`` is ``None`` and these verdicts do not
    enter a :class:`Portfolio` FDR stream.
    """
    dec, report = backcheck.select(candidates, known, default, gate, **backtest_kw)
    min_cons = getattr(gate, "min_consistency", 0.5) if gate is not None else 0.5
    if dec.accept:
        decision = ACCEPT
    else:
        decision = INCONCLUSIVE          # backcheck declines to override; never "REJECT"
    gates = {
        "beats_default_by_margin": bool(dec.accept),
        "consistent_across_cuts": bool(dec.consistency >= min_cons),
    }
    return Verdict(
        decision=decision, kind="override",
        reasons=["winner=%s  %s" % (dec.winner, dec.reason)],
        gates=gates, effect=dec.gain,
        evidence={"winner": dec.winner, "blend_alpha": dec.alpha,
                  "gain": dec.gain, "consistency": dec.consistency,
                  "margin": dec.margin, "scores": dict(report.agg)},
        p_anytime=None)


class Portfolio:
    """Portfolio-level rigor across a *stream* of experiment verdicts.

    Two composed guarantees from `evidencegate`:

    * **LORD++ online FDR** — feed each experiment's anytime p-value; the set of
      ``discoveries`` has its false-discovery rate controlled at ``alpha`` over
      the whole (open-ended) stream, so "we ran 200 experiments and shipped the
      40 that looked good" doesn't quietly become mostly false positives.
    * **No double-spending** — pass an ``evidence_id`` and the audit ledger
      refuses to let the same evidence receipt back two different claims.

    A standalone :class:`Verdict` says "defensible in isolation"; ``discoveries``
    says "survives multiplicity control across everything you tried."
    """

    def __init__(self, alpha=0.05, w0=None):
        self.alpha = alpha
        self._lord = (evidencegate.LORD(alpha=alpha) if w0 is None
                      else evidencegate.LORD(alpha=alpha, w0=w0))
        self._ledger = evidencegate.AuditLedger()
        self.results: List[dict] = []

    def submit(self, claim_id, verdict: Verdict, evidence_id=None):
        """Record one verdict. If ``evidence_id`` is given it is spent in the
        audit ledger (raising ``evidencegate.DoubleSpend`` on reuse). If the
        verdict carries an anytime p-value it is passed through LORD++ and the
        return dict says whether it is an FDR-controlled discovery."""
        if evidence_id is not None:
            self._ledger.promote(claim_id, evidence_id)
        discovery = None
        if verdict.p_anytime is not None:
            discovery = self._lord.test(verdict.p_anytime)
        rec = {"claim": claim_id, "decision": verdict.decision,
               "p_anytime": verdict.p_anytime, "fdr_discovery": discovery}
        self.results.append(rec)
        return rec

    @property
    def discoveries(self):
        """Claims that passed FDR-controlled significance across the stream."""
        return [r["claim"] for r in self.results if r["fdr_discovery"]]

    @property
    def n_tested(self):
        return self._lord.n

    @property
    def n_discoveries(self):
        return len(self.discoveries)
