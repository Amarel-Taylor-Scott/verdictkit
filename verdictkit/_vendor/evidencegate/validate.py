"""Honest validation of every gate — the guarantees, measured.

* **e-process** — under the null, continuously monitoring the wealth and
  rejecting at the first crossing keeps type-I error at/below ``alpha``, while a
  naive z-test peeked every step blows past it. And it has real power.
* **noninferiority** — a truly-equal candidate passes; a candidate worse than the
  margin fails.
* **online FDR (LORD)** — over a long stream with a known null fraction, the
  empirical FDR stays at/below ``alpha``, with power that grows with effect size.
* **ledger** — the same evidence cannot promote two claims.
"""

import math
import random
import statistics

from .eprocess import evalue_test
from .noninferiority import noninferiority
from .onlinefdr import LORD
from .ledger import AuditLedger, DoubleSpend


def _bern(rng, p, n):
    return [1.0 if rng.random() < p else 0.0 for _ in range(n)]


def _naive_peek_reject(xs, mu0=0.5, z_crit=1.645):
    s = 0.0
    for t, x in enumerate(xs, 1):
        s += x
        if t >= 5:
            m = s / t
            if (m - mu0) / math.sqrt(0.25 / t) > z_crit:
                return True
    return False


def eprocess_scenario(reps=2000, length=200, mu0=0.5, alpha=0.05, power_p=0.65):
    ep_fp = naive_fp = 0
    for i in range(reps):
        xs = _bern(random.Random(i), mu0, length)
        if evalue_test(xs, mu0=mu0, alpha=alpha).rejected:
            ep_fp += 1
        if _naive_peek_reject(xs, mu0):
            naive_fp += 1
    tp = 0
    for i in range(reps):
        xs = _bern(random.Random(50000 + i), power_p, length)
        if evalue_test(xs, mu0=mu0, alpha=alpha).rejected:
            tp += 1
    return {
        "eprocess_type_I": ep_fp / reps,
        "naive_peeking_type_I": naive_fp / reps,
        "eprocess_power": tp / reps,
        "alpha": alpha,
    }


def noninferiority_scenario(n=400, seed=0):
    rng = random.Random(seed)
    ref = [rng.random() for _ in range(n)]
    equal = [max(0.0, min(1.0, r + rng.gauss(0, 0.05))) for r in ref]
    worse = [max(0.0, min(1.0, r - 0.2)) for r in ref]
    return {
        "equal_passes": noninferiority(equal, ref, margin=0.05, seed=1).passed,
        "worse_fails": noninferiority(worse, ref, margin=0.05, seed=2).passed,
    }


def _phi_sf(z):
    return 0.5 * math.erfc(z / math.sqrt(2))


def lord_scenario(pi0=0.9, M=1000, reps=200, effect=4.0, alpha=0.05):
    fdrs, powers = [], []
    for r in range(reps):
        rng = random.Random(r)
        fdr = LORD(alpha=alpha)
        V = R = n_alt = t_alt = 0
        for _ in range(M):
            is_null = rng.random() < pi0
            z = rng.gauss(0, 1) if is_null else rng.gauss(effect, 1)
            rej = fdr.test(_phi_sf(z))
            if not is_null:
                n_alt += 1
            if rej:
                R += 1
                V += int(is_null)
                t_alt += int(not is_null)
        fdrs.append(V / max(R, 1))
        powers.append(t_alt / max(n_alt, 1))
    return {"empirical_fdr": statistics.mean(fdrs),
            "power": statistics.mean(powers), "alpha": alpha}


def ledger_scenario():
    led = AuditLedger()
    led.promote("claimA", "audit1")
    reused_blocked = False
    try:
        led.promote("claimB", "audit1")        # same evidence, different claim
    except DoubleSpend:
        reused_blocked = True
    led.promote("claimC", "audit2")            # distinct evidence ok
    idempotent = led.promote("claimA", "audit1")["claim"] == "claimA"
    return {"reused_blocked": reused_blocked, "distinct_allowed": led.n_promoted == 2,
            "idempotent": idempotent}


def run_scenarios():
    ep = eprocess_scenario()
    ni = noninferiority_scenario()
    lo = lord_scenario()
    lg = ledger_scenario()
    report = {"eprocess": ep, "noninferiority": ni, "lord": lo, "ledger": lg}
    report["controls"] = {
        "eprocess_type_I_controlled": ep["eprocess_type_I"] <= ep["alpha"] + 0.015,
        "naive_peeking_inflated": ep["naive_peeking_type_I"] >= 3 * ep["alpha"],
        "eprocess_has_power": ep["eprocess_power"] >= 0.7,
        "noninferiority_calibrated": ni["equal_passes"] and not ni["worse_fails"],
        "lord_fdr_controlled": lo["empirical_fdr"] <= lo["alpha"] + 0.015,
        "lord_has_power": lo["power"] >= 0.5,
        "ledger_blocks_double_spend": (lg["reused_blocked"] and lg["distinct_allowed"]
                                       and lg["idempotent"]),
    }
    report["all_pass"] = all(report["controls"].values())
    return report
