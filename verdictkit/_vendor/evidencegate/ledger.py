"""A no-double-spending audit ledger. Pure stdlib.

An honest discovery process must not reuse one audit result as evidence for many
independent claims — that inflates apparent confidence (the "generic holdout"
must be spent once). This ledger records which evidence backs which promoted
claim and refuses to promote a second claim on the *same* evidence receipt.
"""

from dataclasses import dataclass, field
from typing import Dict, List


class DoubleSpend(Exception):
    """Raised when the same evidence is used to promote more than one claim."""


@dataclass
class AuditLedger:
    """Append-only ledger binding evidence -> at most one promoted claim."""
    _evidence_to_claim: Dict[str, str] = field(default_factory=dict)
    entries: List[dict] = field(default_factory=list)

    def promote(self, claim_id, evidence_id):
        """Promote ``claim_id`` backed by ``evidence_id``.

        Idempotent for the *same* (claim, evidence) pair; raises
        :class:`DoubleSpend` if ``evidence_id`` already backs a different claim.
        """
        claim_id = str(claim_id)
        evidence_id = str(evidence_id)
        prior = self._evidence_to_claim.get(evidence_id)
        if prior is not None and prior != claim_id:
            raise DoubleSpend(
                "evidence %r already promoted claim %r; cannot reuse it for %r"
                % (evidence_id, prior, claim_id))
        self._evidence_to_claim[evidence_id] = claim_id
        self.entries.append({"claim": claim_id, "evidence": evidence_id})
        return {"claim": claim_id, "evidence": evidence_id,
                "seq": len(self.entries)}

    def is_spent(self, evidence_id):
        return str(evidence_id) in self._evidence_to_claim

    def claim_for(self, evidence_id):
        return self._evidence_to_claim.get(str(evidence_id))

    @property
    def n_promoted(self):
        return len(set(self._evidence_to_claim.values()))
