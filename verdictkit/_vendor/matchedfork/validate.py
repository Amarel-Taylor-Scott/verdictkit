"""Honest validation: give matchedfork systems whose causal truth we know and
check it gets them right.

* A **genuinely causal** system (the intervention shifts the metric): the matched
  effect is significant, a sham of equal magnitude shows nothing, the dose-response
  is monotone, and knockout->rescue toggles.
* A **confounded** system (the metric is driven by a hidden variable that rides
  with the seed; the intervention does nothing): the *matched* fork correctly
  finds no effect, while a naive *unmatched* comparison is fooled into a false
  positive. This is the whole reason to fork from matched state.

Deterministic: the systems are seeded.
"""

import random

from .core import (
    dose_response, knockout_rescue, matched_effect, sham_test, unmatched_effect,
)


def causal_run(seed, cfg):
    """Metric = seed-borne baseline + a REAL dose effect (with a per-seed
    heterogeneous multiplier) + noise. The 'sham' knob has no mechanism."""
    env = random.Random(seed)
    base = 10.0 + 0.1 * seed + env.gauss(0.0, 1.0)
    het = env.gauss(1.0, 0.3)                       # per-seed effect multiplier
    noise = env.gauss(0.0, 0.4)
    dose = cfg.get("dose", 0.0)
    eff = 3.0 * dose if cfg.get("knob", "real") == "real" else 0.0
    return base + eff * het + noise


def confounded_run(seed, cfg):
    """Metric is ENTIRELY a function of the seed (the confounder); the config
    does nothing. X does not cause Y — but X is applied to high-seed runs."""
    env = random.Random(seed)
    base = 10.0 + 0.1 * seed + env.gauss(0.0, 1.0)
    noise = env.gauss(0.0, 0.4)
    return base + noise


TREAT = {"dose": 1.0, "knob": "real"}
CONTROL = {"dose": 0.0, "knob": "real"}
SHAM = {"dose": 1.0, "knob": "sham"}          # same magnitude, no mechanism


def run_scenarios(n_seeds=80):
    seeds = list(range(n_seeds))

    # --- genuinely causal system ---
    eff = matched_effect(causal_run, TREAT, CONTROL, seeds)
    sham = sham_test(causal_run, TREAT, CONTROL, SHAM, seeds)
    doses = [0.0, 0.5, 1.0, 1.5]
    dr = dose_response(causal_run, CONTROL,
                       [{"dose": d, "knob": "real"} for d in doses], doses, seeds)
    kr = knockout_rescue(causal_run, CONTROL, TREAT, seeds)

    # --- confounded system: matched right, unmatched fooled ---
    m_conf = matched_effect(confounded_run, TREAT, CONTROL, seeds)
    treat_seeds = list(range(100, 160))          # high-seed (high-baseline) runs
    control_seeds = list(range(0, 60))           # low-seed runs
    u_conf = unmatched_effect(confounded_run, TREAT, CONTROL,
                              treat_seeds, control_seeds)

    report = {
        "causal_effect": {"mean": eff.mean_effect, "ci": (eff.ci_low, eff.ci_high),
                          "significant": eff.significant},
        "sham": {"real": sham.real.mean_effect, "sham": sham.sham.mean_effect,
                 "mechanism_specific": sham.mechanism_specific},
        "dose_response": {"effects": dr.effects, "monotone": dr.monotone,
                          "spearman": dr.spearman},
        "knockout_rescue": {"baseline": kr.baseline, "treat": kr.treat,
                            "knockout": kr.knockout, "rescue": kr.rescue,
                            "toggles": kr.toggles},
        "confound_matched": {"mean": m_conf.mean_effect, "significant": m_conf.significant},
        "confound_unmatched": {"mean": u_conf.mean_effect, "significant": u_conf.significant},
    }
    report["controls"] = {
        "detects_real_cause": eff.significant and abs(eff.mean_effect - 3.0) < 1.0,
        "sham_rejected": sham.mechanism_specific,
        "dose_response_monotone": dr.monotone and dr.spearman > 0.9,
        "knockout_rescue_toggles": kr.toggles,
        "matched_avoids_confound": not m_conf.significant and abs(m_conf.mean_effect) < 0.5,
        "unmatched_is_fooled": u_conf.significant and u_conf.mean_effect > 2.0,
    }
    report["all_pass"] = all(report["controls"].values())
    return report
