# verdictkit

> **You ran a change and something moved. Should you ship it?** A single number
> ("+2.3%!") can't answer — it might be noise, a seed-borne confound, a peeked
> p-value, or a primary win that quietly regressed a protected metric.
> verdictkit runs the change through the checks a *defensible* answer actually
> requires and returns one `Verdict`: **ACCEPT / REJECT / INCONCLUSIVE**, with
> the numbers and reasons behind it.

```python
import random
from verdictkit import adjudicate_experiment

def run(seed, cfg):                       # your experiment: metric given a config
    r = random.Random(seed)
    return r.gauss(0, 1) + 1.0 * cfg.get("on", 0)

v = adjudicate_experiment(run, {"on": 1}, {"on": 0}, range(60), direction="higher")
print(v.decision)          # 'ACCEPT'
print(v)                   # the full reasoned verdict
```

verdictkit is a **composed system**: it orchestrates three standalone primitives,
each doing the one job it's good at, into a single verdict pipeline.

| Check | Question it answers | Primitive |
|---|---|---|
| **Causal isolation** | Is the effect *caused* by the change, or a seed confound? | [`matchedfork`](https://github.com/Amarel-Taylor-Scott/matchedfork) |
| **Anytime-valid significance** | Is it real if I monitor continuously (no p-hacking)? | [`evidencegate`](https://github.com/Amarel-Taylor-Scott/evidencegate) |
| **Protected-metric noninferiority** | Did the primary win regress something protected? | [`evidencegate`](https://github.com/Amarel-Taylor-Scott/evidencegate) |
| **Portfolio FDR + no double-spending** | Across *many* experiments, is my discovery set trustworthy? | [`evidencegate`](https://github.com/Amarel-Taylor-Scott/evidencegate) |
| **Predictor override** | Should this candidate override my default on this instance? | [`backcheck`](https://github.com/Amarel-Taylor-Scott/backcheck) |

## The headline: the naive comparison gets fooled, verdictkit doesn't

`verdictkit demo` builds a scenario where the **truth is no effect**, but a
seed-correlated baseline confounds the arms. The naive "compare the two arms and
peek at a z-test" reads a large, significant effect. The matched pipeline sees
through it:

```
B. Confounded NULL — truth is *no effect*:
   naive unmatched+peeked : effect=+1.223  significant=True   <- FOOLED
   verdictkit (matched)   : effect=-0.025  decision=INCONCLUSIVE   <- honest
```

Matched siblings run treatment and control from the *same* seed, so pairing
cancels the confound that rides along with it — the naive comparison mistakes it
for an effect.

## What the honest study shows

`verdictkit demo` — every scenario is built from a *known* ground truth, so each
control is checkable:

| Scenario | Truth | Verdict |
|---|---|---|
| **A** genuine +1.0 improvement | real effect | **ACCEPT** (e-value 5.2e8) |
| **B** seed-confounded null | no effect | **INCONCLUSIVE** (naive said "significant") |
| **C** primary +1.0 but protected −0.6 | must not ship | **REJECT** (would ACCEPT without the gate) |
| **D** significant move the wrong way | must not ship | **REJECT** |
| **E** candidate beats default on held-out cuts | override | **ACCEPT** the candidate |
| **F** 8 real + 24 null experiments | control FDR | 8 discoveries, **0 false** (FDP 0.00) |

All eleven controls pass, and the CLI exits nonzero if any fails.

## The verdict logic

A protected-metric regression or a significant move in the *wrong* direction
both **veto** — even if the other signal is favourable:

- **REJECT** — a protected metric is provably worse by more than its margin, *or*
  the primary is significant in the wrong direction.
- **ACCEPT** — the matched primary effect is significant in the desired
  direction **and** the anytime-valid test rejects "no better", **and** nothing
  protected regressed.
- **INCONCLUSIVE** — not enough evidence to ship *or* to reject.

## Portfolio: one verdict is "defensible in isolation"; a portfolio adds multiplicity control

```python
from verdictkit import Portfolio

port = Portfolio(alpha=0.05)
for name, run in my_experiments.items():
    v = adjudicate_experiment(run, {"on": 1}, {"on": 0}, range(40))
    port.submit(name, v, evidence_id=f"probe::{name}")   # ledger blocks reuse

port.discoveries        # the FDR-controlled subset across everything you tried
```

LORD++ controls the false-discovery rate over the whole (open-ended) stream, and
the audit ledger refuses to let one evidence receipt back two claims — so "we ran
200 experiments and shipped the 40 that looked good" doesn't quietly become
mostly false positives.

## Install

```bash
pip install -e .        # pure standard library — no numpy, no third-party deps
verdictkit demo
```

The three composed primitives are **vendored** under `verdictkit/_vendor/` so a
fresh clone runs with zero external installs. If you `pip install` the canonical
[`matchedfork`](https://github.com/Amarel-Taylor-Scott/matchedfork),
[`evidencegate`](https://github.com/Amarel-Taylor-Scott/evidencegate) and
[`backcheck`](https://github.com/Amarel-Taylor-Scott/backcheck), verdictkit uses
those maintained copies instead. See [NOTICE](NOTICE).

## API

| Symbol | Purpose |
|---|---|
| `adjudicate_experiment(run, treatment, control, seeds, *, direction, alpha, protected_run, protected_margin, ...)` | Adjudicate an A/B experiment → `Verdict`. |
| `adjudicate_override(candidates, known, default, *, gate, ...)` | Adjudicate a predictor override (held-out backtest) → `Verdict`. |
| `Portfolio(alpha)` | `.submit(claim, verdict, evidence_id)` → FDR-controlled `.discoveries`. |
| `Verdict` | `.decision`, `.accepted`, `.rejected`, `.gates`, `.effect`, `.evidence`, `.p_anytime`, `.reasons`. |
| `validate.run_scenarios()` | The full known-ground-truth study + control pass/fail. |

## Limitations

- **`run(seed, cfg)` must be reproducible from the seed** — that's what makes the
  siblings matched. If your system has hidden nondeterminism the pairing can't
  cancel it (a real constraint, not a bug).
- **The portfolio FDR assumes the per-experiment anytime p-values are valid and
  roughly independent** — LORD++'s guarantee is under independence; strongly
  dependent experiments weaken it. verdictkit uses `p = 1 / e-value`, a valid
  (if conservative) anytime p-value.
- **verdictkit can't catch a bias that contaminates *every* seed equally** — like
  any held-out method, it validates against the variation it can see. If a
  confound is constant across all seeds, matching won't reveal it.
- **Bootstrap CIs are seeded and finite-sample** — deterministic given the seed,
  but the usual bootstrap caveats apply at small `n`.
- **`direction` and `protected_direction` must state which way is better** —
  verdictkit orients the tests from them; get them wrong and the verdict flips.

## License

MIT — see [LICENSE](LICENSE). Composes MIT-licensed primitives; see [NOTICE](NOTICE).
