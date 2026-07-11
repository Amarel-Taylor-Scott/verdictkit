"""Honest validation of the composed verdict pipeline.

Every scenario is built from a *known* ground truth, so each control is
checkable rather than asserted:

* **A — real effect** → ACCEPT (all gates pass on a genuine improvement).
* **B — confounded null (the headline)** → a seed-borne confound makes the
  *naive* unmatched+peeked comparison report a large "significant" effect, while
  the truth is *no effect*. verdictkit's matched pipeline correctly returns
  INCONCLUSIVE. This is both a true-negative control for verdictkit and a
  demonstration that the naive method fails it.
* **C — primary up, protected metric regresses** → REJECT (the protected gate
  vetoes a change that the primary alone would have shipped).
* **D — significant move in the wrong direction** → REJECT.
* **E — predictor override (backcheck path)** → ACCEPT the candidate that beats
  the default on held-out cuts; decline when nothing beats the default.
* **F — portfolio FDR + no double-spending** → over a stream of real + null
  experiments, LORD++ discoveries are the real ones with a controlled
  false-discovery fraction, and the audit ledger catches evidence reuse.

Deterministic (pure stdlib randomness, explicit seeds).
"""

import random

from ._deps import evidencegate, matchedfork
from .core import (
    ACCEPT, INCONCLUSIVE, REJECT, Portfolio, adjudicate_experiment,
    adjudicate_override,
)


def _run(effect, stream, noise=1.0, eff_noise=0.5, base_slope=0.0):
    """A deterministic ``run(seed, cfg) -> metric``.

    ``effect`` is the true per-``on`` effect (with per-seed jitter ``eff_noise``);
    ``base_slope`` adds a seed-correlated baseline used to build a confound. The
    noise draw is a function of the seed alone, so a matched pair cancels it.
    """
    def run(seed, cfg):
        r = random.Random(seed * 131 + stream * 7919)
        base = noise * r.gauss(0.0, 1.0)
        kick = effect + eff_noise * r.gauss(0.0, 1.0)
        return base + kick * cfg.get("on", 0) + base_slope * seed
    return run


ON, OFF = {"on": 1}, {"on": 0}


def scenario_real_effect():
    run = _run(effect=1.0, stream=1)
    v = adjudicate_experiment(run, ON, OFF, range(60), direction="higher")
    return {"decision": v.decision, "effect": v.effect,
            "e_value": v.evidence["e_value"], "gates": v.gates}


def scenario_confounded_null():
    # truth: NO effect (effect=0); a seed-correlated baseline is the confound.
    run = _run(effect=0.0, stream=2, base_slope=0.02)
    # naive comparison: different seed groups per arm -> fooled by the baseline.
    naive = matchedfork.unmatched_effect(run, ON, OFF,
                                         treat_seeds=range(60, 120),
                                         control_seeds=range(0, 60))
    # honest: matched siblings over the full seed set.
    v = adjudicate_experiment(run, ON, OFF, range(120), direction="higher")
    return {"naive_effect": naive.mean_effect,
            "naive_significant": naive.significant,
            "matched_effect": v.effect,
            "decision": v.decision, "gates": v.gates}


def scenario_protected_regression():
    primary = _run(effect=1.0, stream=3)                 # primary clearly improves
    protected = _run(effect=-0.6, stream=4)              # ...but protected drops 0.6
    with_gate = adjudicate_experiment(
        primary, ON, OFF, range(60), direction="higher",
        protected_run=protected, protected_margin=0.2,
        protected_direction="higher")
    without_gate = adjudicate_experiment(primary, ON, OFF, range(60),
                                         direction="higher")
    return {"with_protected": with_gate.decision,
            "without_protected": without_gate.decision,
            "protected_gate": with_gate.gates["protected_noninferior"],
            "ni_lower_bound": with_gate.evidence.get("ni_lower_bound")}


def scenario_wrong_direction():
    run = _run(effect=-1.0, stream=5)                    # treatment hurts the metric
    v = adjudicate_experiment(run, ON, OFF, range(60), direction="higher")
    return {"decision": v.decision, "effect": v.effect,
            "causal_significant": v.gates["causal_significant"]}


def scenario_override():
    cands = {
        "line": lambda k, q: [k[-1][1] + (qi - k[-1][0]) for qi in q],
        "flat": lambda k, q: [k[-1][1] for _ in q],
    }
    known = [(i, float(i)) for i in range(40)]           # a clean line
    accept = adjudicate_override(cands, known, default="flat")
    # nothing to override when the only alternative equals the default:
    same = {"flat": cands["flat"], "flat2": cands["flat"]}
    decline = adjudicate_override(same, known, default="flat")
    return {"accept_decision": accept.decision,
            "winner": accept.evidence["winner"],
            "decline_decision": decline.decision,
            "p_anytime_is_none": accept.p_anytime is None}


def scenario_portfolio():
    port = Portfolio(alpha=0.05)
    truth = {}
    # 8 real experiments, 24 null experiments, independent streams.
    specs = ([("real_%d" % i, 0.8, 10 + i) for i in range(8)]
             + [("null_%d" % i, 0.0, 100 + i) for i in range(24)])
    for name, eff, stream in specs:
        truth[name] = eff > 0
        run = _run(effect=eff, stream=stream, eff_noise=0.6)
        v = adjudicate_experiment(run, ON, OFF, range(40), direction="higher",
                                  n_boot=200)
        port.submit(name, v, evidence_id="probe_%s" % name)

    disc = port.discoveries
    real_found = sum(1 for d in disc if truth[d])
    false_found = sum(1 for d in disc if not truth[d])
    fdp = false_found / len(disc) if disc else 0.0

    # audit ledger: the same evidence receipt cannot back a second claim.
    double_spend_caught = False
    try:
        port.submit("piggyback", _dummy_verdict(), evidence_id="probe_real_0")
    except evidencegate.DoubleSpend:
        double_spend_caught = True

    return {"n_tested": port.n_tested, "n_discoveries": len(disc),
            "real_found": real_found, "false_found": false_found,
            "false_discovery_prop": fdp, "n_real": 8,
            "double_spend_caught": double_spend_caught}


def _dummy_verdict():
    from .core import Verdict
    return Verdict(decision=INCONCLUSIVE, kind="experiment", p_anytime=0.5)


def run_scenarios():
    a = scenario_real_effect()
    b = scenario_confounded_null()
    c = scenario_protected_regression()
    d = scenario_wrong_direction()
    e = scenario_override()
    f = scenario_portfolio()

    controls = {
        "real_effect_accepted": a["decision"] == ACCEPT,
        "naive_is_fooled": b["naive_effect"] > 0.5 and b["naive_significant"],
        "matched_effect_near_zero": abs(b["matched_effect"]) < 0.15,
        "confounded_null_not_accepted": b["decision"] != ACCEPT,
        "protected_gate_flips_to_reject": (c["without_protected"] == ACCEPT
                                           and c["with_protected"] == REJECT),
        "wrong_direction_rejected": d["decision"] == REJECT and d["causal_significant"],
        "override_accepts_the_line": (e["accept_decision"] == ACCEPT
                                      and e["winner"] == "line"),
        "override_declines_when_no_gain": e["decline_decision"] != ACCEPT,
        "portfolio_finds_reals": f["real_found"] >= 6,
        "portfolio_controls_fdr": f["false_discovery_prop"] <= 0.25,
        "audit_ledger_blocks_double_spend": f["double_spend_caught"],
    }
    report = {"real_effect": a, "confounded_null": b, "protected": c,
              "wrong_direction": d, "override": e, "portfolio": f,
              "controls": controls, "all_pass": all(controls.values())}
    return report
