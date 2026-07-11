"""evidencegate — the honest-validation doctrine as an enforceable library.

Four anytime-valid / online gates for a discovery process that never stops:

* ``EProcess`` / ``evalue_test`` — sequential testing by betting: peek at the
  evidence as often as you like without inflating the false-positive rate.
* ``noninferiority`` — prove a protected metric didn't regress beyond a margin.
* ``LORD`` — control the false discovery rate over an open-ended stream of tests.
* ``AuditLedger`` — stop one audit result from backing many "independent" claims.

    >>> from evidencegate import evalue_test
    >>> # a stream where the candidate beats the baseline (mean > 0.5):
    >>> outs = [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0] * 10
    >>> evalue_test(outs, mu0=0.5, alpha=0.05).rejected
    True

Pure standard library, deterministic.
"""

from .eprocess import EProcess, SeqResult, evalue_test, paired_outcomes
from .noninferiority import NIResult, noninferiority
from .onlinefdr import LORD
from .ledger import AuditLedger, DoubleSpend
from . import validate

__version__ = "0.1.0"

__all__ = [
    "EProcess", "SeqResult", "evalue_test", "paired_outcomes",
    "noninferiority", "NIResult",
    "LORD",
    "AuditLedger", "DoubleSpend",
    "validate", "__version__",
]
