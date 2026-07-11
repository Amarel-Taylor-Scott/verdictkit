"""Online FDR control (LORD++) for an open-ended stream of tests. Pure stdlib.

When you keep testing hypotheses forever — every new candidate primitive, every
new audit — the fraction of your "discoveries" that are false (the FDR) creeps
up unless you spend a shrinking significance budget. LORD++ (Ramdas et al. 2017)
does exactly that: each test ``t`` gets a level ``alpha_t`` derived from the
initial wealth and the *times of past rejections*, so the FDR over the whole
stream stays at or below ``alpha`` under independence — no need to know how many
tests there will be.

    fdr = LORD(alpha=0.05)
    for p in p_value_stream:
        if fdr.test(p):
            print("discovery", fdr.n)
"""

import math
from dataclasses import dataclass, field
from typing import List


def _gamma_lord(j):
    """The standard LORD spending sequence (Ramdas et al.): a slowly-decaying
    nonneg sequence that sums to <= 1, keeping later tests powered rather than
    starving them the way a fast 1/j^2 decay would."""
    j = max(int(j), 1)
    return 0.07720838 * math.log(max(j, 2)) / (j * math.exp(math.sqrt(math.log(j))) if j > 1 else 1.0)


@dataclass
class LORD:
    """LORD++ online-FDR procedure.

    ``test(p) -> bool`` returns whether hypothesis ``t`` is rejected. The test
    level ``alpha_t`` is computed from the initial wealth ``w0`` and the gaps
    since past rejections; rejecting refunds budget so later tests aren't starved.
    """
    alpha: float = 0.05
    w0: float = None                       # initial wealth (< alpha); default alpha/2
    n: int = field(default=0, init=False)
    rejections: List[int] = field(default_factory=list, init=False)  # 1-based times

    def __post_init__(self):
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if self.w0 is None:
            self.w0 = self.alpha / 2.0
        if not 0 < self.w0 < self.alpha:
            raise ValueError("w0 must be in (0, alpha)")

    def level(self, t):
        """The LORD++ significance level for test ``t`` (1-based)."""
        g = _gamma_lord
        a = self.w0 * g(t)
        if self.rejections:
            tau1 = self.rejections[0]
            a += (self.alpha - self.w0) * g(t - tau1)
            for tau in self.rejections[1:]:
                a += self.alpha * g(t - tau)
        return a

    def test(self, p):
        """Feed the next p-value; return True if it is a (FDR-controlled) reject."""
        self.n += 1
        alpha_t = self.level(self.n)
        if p <= alpha_t:
            self.rejections.append(self.n)
            return True
        return False

    @property
    def n_rejections(self):
        return len(self.rejections)
