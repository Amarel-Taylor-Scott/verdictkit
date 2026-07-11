"""Resolve the three primitives verdictkit composes.

verdictkit orchestrates three sibling primitives — **backcheck**, **evidencegate**
and **matchedfork**. It prefers a real *installed* copy of each (so if you
``pip install`` them from their canonical repos you compose the maintained code)
and otherwise falls back to the pinned copy vendored under ``_vendor/`` — so a
fresh clone runs its full test suite with **zero external installs**.

The sentinel check guards against a namespace-package shell shadowing the real
package on ``sys.path`` (which happens when the sibling repo roots are on the
path but their inner package dir is what actually holds the code): if the
top-level import doesn't expose the expected function it is not the real thing,
and we fall back to the vendored subpackage.
"""

import importlib


def _load(name, sentinel):
    """Import ``name``, preferring an installed copy that actually exposes
    ``sentinel``; fall back to the vendored subpackage otherwise."""
    try:
        mod = importlib.import_module(name)
        if hasattr(mod, sentinel):
            return mod
    except Exception:
        pass
    return importlib.import_module("verdictkit._vendor." + name)


backcheck = _load("backcheck", "backtest_instance")
evidencegate = _load("evidencegate", "evalue_test")
matchedfork = _load("matchedfork", "matched_effect")

__all__ = ["backcheck", "evidencegate", "matchedfork"]
