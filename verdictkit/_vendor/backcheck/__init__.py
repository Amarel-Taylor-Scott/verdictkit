"""backcheck — trust-but-verify overrides via held-out backtesting.

Before you let a candidate predictor override your default, backtest it on a
held-out slice of the ground truth you already have — and only accept it if it
wins by a margin, consistently. Hold out the *tail* when you'll deploy on the
future/extrapolated region.

    >>> from backcheck import backtest_instance, Gate
    >>> known = [(i, float(i)) for i in range(40)]           # a clean line
    >>> cands = {"line": lambda k, q: [k[-1][1] + (qi - k[-1][0]) for qi in q],
    ...          "flat": lambda k, q: [k[-1][1] for _ in q]}
    >>> rep = backtest_instance(cands, known)
    >>> Gate().decide(rep, default="flat").winner
    'line'
"""

from .core import (
    CutResult,
    Decision,
    Gate,
    InstanceReport,
    backtest_instance,
    blend,
    mae,
    rmse,
    select,
)
from . import validate

__version__ = "0.1.0"

__all__ = [
    "backtest_instance",
    "Gate",
    "Decision",
    "InstanceReport",
    "CutResult",
    "select",
    "blend",
    "rmse",
    "mae",
    "validate",
    "__version__",
]
