"""UNG node adapters for verdictkit: verdicts from pre-computed per-seed metric arrays.

``adjudicate_experiment`` takes a ``run(seed, cfg)`` callable; the node feeds it
matched per-seed metric values (treatment_values[i] and control_values[i] must
come from the same seed) so the whole evidence flow stays JSON-serializable.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from ._deps import evidencegate
from .core import Portfolio, Verdict, adjudicate_experiment

_TAGS = ["license.mit", "runtime.python", "dependency-free"]


def _clean(value: Any) -> Any:
    """Replace non-finite floats with None so outputs are strict JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def ung_adjudicate(
    treatment_values: List[float],
    control_values: List[float],
    protected_treatment: Optional[List[float]] = None,
    protected_control: Optional[List[float]] = None,
    direction: str = "higher",
    alpha: float = 0.05,
    protected_margin: Optional[float] = None,
    protected_direction: str = "higher",
    n_boot: int = 2000,
    boot_seed: int = 0,
) -> Dict[str, Any]:
    """Adjudicate matched per-seed metric arrays into an ACCEPT/REJECT/INCONCLUSIVE verdict."""
    if len(treatment_values) != len(control_values):
        raise ValueError("treatment_values and control_values must be seed-aligned")
    arms = {"treatment": treatment_values, "control": control_values}

    def run(seed, cfg):
        return arms[cfg["arm"]][seed]

    protected_run = None
    if protected_treatment is not None or protected_control is not None:
        if protected_treatment is None or protected_control is None:
            raise ValueError("both protected arrays are required together")
        if len(protected_treatment) != len(treatment_values):
            raise ValueError("protected arrays must be seed-aligned with the primary")
        protected = {"treatment": protected_treatment, "control": protected_control}

        def protected_run(seed, cfg):
            return protected[cfg["arm"]][seed]

    verdict = adjudicate_experiment(
        run, {"arm": "treatment"}, {"arm": "control"},
        range(len(treatment_values)), direction=direction, alpha=alpha,
        protected_run=protected_run, protected_margin=protected_margin,
        protected_direction=protected_direction, n_boot=n_boot, boot_seed=boot_seed,
    )
    return {
        "decision": verdict.decision,
        "effect": _clean(verdict.effect),
        "gates": _clean(verdict.gates),
        "reasons": list(verdict.reasons),
        "evidence": _clean(verdict.evidence),
        "p_anytime": _clean(verdict.p_anytime),
    }


def ung_portfolio(
    experiments: List[Dict[str, Any]], alpha: float = 0.05
) -> Dict[str, Any]:
    """Run a stream of experiment claims through LORD++ online FDR plus the audit ledger."""
    port = Portfolio(alpha=alpha)
    results = []
    for exp in experiments:
        verdict = Verdict(decision=exp.get("decision", "INCONCLUSIVE"),
                          kind="experiment", p_anytime=exp.get("p_anytime"))
        try:
            rec = dict(port.submit(exp["claim"], verdict,
                                   evidence_id=exp.get("evidence_id")))
            rec["double_spent"] = False
        except evidencegate.DoubleSpend:
            rec = {"claim": exp["claim"], "decision": verdict.decision,
                   "p_anytime": verdict.p_anytime, "fdr_discovery": None,
                   "double_spent": True}
        results.append(_clean(rec))
    return {
        "discoveries": port.discoveries,
        "n_tested": port.n_tested,
        "results": results,
    }


def _port(name: str, type_id: str, description: str) -> Dict[str, str]:
    return {"name": name, "type_id": type_id, "description": description}


def _param(name, value_type, default, required=False, choices=None):
    spec = {"name": name, "value_type": value_type, "default": default, "required": required}
    if choices is not None:
        spec["choices"] = choices
    return spec


def _node(fn, action, capability, summary, inputs, outputs, parameters=()):
    return {
        "fn": fn,
        "id": "amarel.verdictkit." + action,
        "capabilities": [capability],
        "summary": summary,
        "inputs": list(inputs),
        "outputs": list(outputs),
        "parameters": list(parameters),
        "effects": [],
        "determinism": "deterministic",
        "idempotency": "idempotent",
        "tags": list(_TAGS),
    }


_JSON = "amarel.types.json-value"
_RECORDS = "amarel.types.records"

NODES = [
    _node(
        ung_adjudicate,
        "adjudicate-experiment",
        "evaluation.adjudicate",
        "Turn matched per-seed treatment/control metric arrays into a defensible "
        "ACCEPT/REJECT/INCONCLUSIVE verdict (matched effect + anytime-valid e-process "
        "+ optional protected-metric noninferiority gate).",
        [_port("treatment_values", _JSON, "Primary metric per seed under treatment."),
         _port("control_values", _JSON, "Primary metric per seed under control (seed-aligned)."),
         _port("protected_treatment", _JSON, "Optional protected metric per seed under treatment."),
         _port("protected_control", _JSON, "Optional protected metric per seed under control.")],
        [_port("decision", _JSON, "ACCEPT, REJECT, or INCONCLUSIVE."),
         _port("effect", _JSON, "Matched mean effect (treatment - control)."),
         _port("gates", _JSON, "Per-check pass/fail/skipped map."),
         _port("reasons", _JSON, "Human-readable reasoning lines."),
         _port("evidence", _JSON, "Raw numbers behind the call (CI, e-value, win rate)."),
         _port("p_anytime", _JSON, "Valid anytime p-value for the portfolio stream.")],
        [_param("direction", "string", "higher", choices=["higher", "lower"]),
         _param("alpha", "number", 0.05),
         _param("protected_margin", "number", None),
         _param("protected_direction", "string", "higher", choices=["higher", "lower"]),
         _param("n_boot", "integer", 2000),
         _param("boot_seed", "integer", 0)],
    ),
    _node(
        ung_portfolio,
        "adjudicate-portfolio",
        "evaluation.portfolio-fdr",
        "Run a stream of experiment claims through LORD++ online FDR control plus a "
        "no-double-spending audit ledger; returns the FDR-controlled discovery set.",
        [_port("experiments", _RECORDS,
               "Stream of {claim, p_anytime, decision?, evidence_id?} records in order.")],
        [_port("discoveries", _JSON, "Claims surviving FDR control across the stream."),
         _port("n_tested", _JSON, "Number of p-values tested."),
         _port("results", _JSON, "Per-claim record incl. fdr_discovery and double_spent.")],
        [_param("alpha", "number", 0.05)],
    ),
]
