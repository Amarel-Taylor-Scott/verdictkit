"""verdictkit — turn an experiment into a *defensible* verdict.

A composed honest-evaluation harness. It orchestrates three sibling primitives —
`matchedfork` (causal isolation via matched siblings), `evidencegate`
(anytime-valid significance, protected-metric noninferiority, portfolio FDR) and
`backcheck` (held-out predictor override) — into one ``Verdict`` that says
ACCEPT / REJECT / INCONCLUSIVE with the numbers and reasons behind it.

    >>> import random
    >>> from verdictkit import adjudicate_experiment
    >>> def run(seed, cfg):                       # a genuine +1.0 improvement
    ...     r = random.Random(seed)
    ...     return r.gauss(0, 1) + 1.0 * cfg.get("on", 0)
    >>> adjudicate_experiment(run, {"on": 1}, {"on": 0}, range(60)).decision
    'ACCEPT'

The three primitives are used from an installed copy if present, else from the
pinned copy vendored under ``_vendor/`` (so a fresh clone runs with zero external
installs). Pure standard library. Deterministic given seeds.
"""

from .core import (
    ACCEPT,
    INCONCLUSIVE,
    REJECT,
    Portfolio,
    Verdict,
    adjudicate_experiment,
    adjudicate_override,
)
from . import validate

__version__ = "0.1.0"

__all__ = [
    "adjudicate_experiment",
    "adjudicate_override",
    "Portfolio",
    "Verdict",
    "ACCEPT",
    "REJECT",
    "INCONCLUSIVE",
    "validate",
    "__version__",
]
