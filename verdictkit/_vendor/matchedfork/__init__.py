"""matchedfork — reproducible causal testing for interventions.

Did X cause Y? Run treatment and control from an identical state and the same
seed (matched siblings) so X is the only difference, then confirm with sham,
dose-response, and knockout->rescue protocols.

    >>> from matchedfork import matched_effect
    >>> def run(seed, cfg):            # metric = seed baseline + a real effect
    ...     import random; r = random.Random(seed)
    ...     return r.gauss(0, 1) + 2.0 * cfg.get("dose", 0)
    >>> matched_effect(run, {"dose": 1}, {"dose": 0}, range(60)).significant
    True

Pure standard library, deterministic.
"""

from .core import (
    DoseResult,
    EffectResult,
    KnockoutResult,
    ShamResult,
    dose_response,
    knockout_rescue,
    matched_effect,
    sham_test,
    unmatched_effect,
)
from . import validate

__version__ = "0.1.0"

__all__ = [
    "matched_effect", "unmatched_effect", "sham_test", "dose_response",
    "knockout_rescue",
    "EffectResult", "ShamResult", "DoseResult", "KnockoutResult",
    "validate", "__version__",
]
