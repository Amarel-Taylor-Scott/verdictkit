"""verdictkit tests: the composed verdict pipeline and its honest controls."""

import os
import random
import subprocess
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from verdictkit import (  # noqa: E402
    ACCEPT, INCONCLUSIVE, REJECT, Portfolio, Verdict, adjudicate_experiment,
    adjudicate_override,
)
from verdictkit import validate  # noqa: E402
from verdictkit._deps import backcheck, evidencegate, matchedfork  # noqa: E402


def run_effect(effect, stream=0, eff_noise=0.5):
    def run(seed, cfg):
        r = random.Random(seed * 131 + stream * 7919)
        base = r.gauss(0.0, 1.0)
        kick = effect + eff_noise * r.gauss(0.0, 1.0)
        return base + kick * cfg.get("on", 0)
    return run


ON, OFF = {"on": 1}, {"on": 0}


class DepsLoad(unittest.TestCase):
    def test_vendored_primitives_resolve_with_real_functions(self):
        # the fallback loader must return the real packages, not a namespace shell
        self.assertTrue(hasattr(backcheck, "backtest_instance"))
        self.assertTrue(hasattr(evidencegate, "evalue_test"))
        self.assertTrue(hasattr(matchedfork, "matched_effect"))
        self.assertEqual(matchedfork.__version__, "0.1.0")


class ExperimentVerdicts(unittest.TestCase):
    def test_real_effect_accepts(self):
        v = adjudicate_experiment(run_effect(1.0, 1), ON, OFF, range(60))
        self.assertEqual(v.decision, ACCEPT)
        self.assertTrue(v.accepted)
        self.assertGreater(v.effect, 0.5)
        self.assertTrue(v.gates["causal_significant"])
        self.assertTrue(v.gates["anytime_significant"])
        self.assertIsNotNone(v.p_anytime)
        self.assertLess(v.p_anytime, 0.05)

    def test_no_effect_is_inconclusive_not_accept(self):
        v = adjudicate_experiment(run_effect(0.0, 2), ON, OFF, range(80))
        self.assertEqual(v.decision, INCONCLUSIVE)
        self.assertFalse(v.accepted)
        self.assertGreater(v.p_anytime, 0.05)

    def test_wrong_direction_rejects(self):
        v = adjudicate_experiment(run_effect(-1.0, 3), ON, OFF, range(60),
                                  direction="higher")
        self.assertEqual(v.decision, REJECT)
        self.assertTrue(v.rejected)

    def test_lower_is_better_direction(self):
        # an effect that lowers the metric is GOOD when direction='lower'
        v = adjudicate_experiment(run_effect(-1.0, 4), ON, OFF, range(60),
                                  direction="lower")
        self.assertEqual(v.decision, ACCEPT)

    def test_protected_regression_vetoes(self):
        primary = run_effect(1.0, 5)
        protected = run_effect(-0.6, 6)
        v = adjudicate_experiment(primary, ON, OFF, range(60),
                                  protected_run=protected, protected_margin=0.2)
        self.assertEqual(v.decision, REJECT)
        self.assertFalse(v.gates["protected_noninferior"])
        # ...and without the gate the same primary would have shipped
        v2 = adjudicate_experiment(primary, ON, OFF, range(60))
        self.assertEqual(v2.decision, ACCEPT)

    def test_protected_within_margin_still_accepts(self):
        primary = run_effect(1.0, 7)
        protected = run_effect(-0.05, 8)          # tiny, within a 0.2 margin
        v = adjudicate_experiment(primary, ON, OFF, range(60),
                                  protected_run=protected, protected_margin=0.2)
        self.assertEqual(v.decision, ACCEPT)
        self.assertTrue(v.gates["protected_noninferior"])

    def test_bad_direction_raises(self):
        with self.assertRaises(ValueError):
            adjudicate_experiment(run_effect(1.0), ON, OFF, range(10),
                                  direction="sideways")

    def test_protected_run_requires_margin(self):
        with self.assertRaises(ValueError):
            adjudicate_experiment(run_effect(1.0), ON, OFF, range(10),
                                  protected_run=run_effect(0.0))


class OverrideVerdicts(unittest.TestCase):
    def _cands(self):
        return {
            "line": lambda k, q: [k[-1][1] + (qi - k[-1][0]) for qi in q],
            "flat": lambda k, q: [k[-1][1] for _ in q],
        }

    def test_override_accepts_better_predictor(self):
        known = [(i, float(i)) for i in range(40)]
        v = adjudicate_override(self._cands(), known, default="flat")
        self.assertEqual(v.decision, ACCEPT)
        self.assertEqual(v.evidence["winner"], "line")
        self.assertEqual(v.kind, "override")
        self.assertIsNone(v.p_anytime)          # override verdicts never feed FDR

    def test_override_declines_without_gain(self):
        known = [(i, float(i)) for i in range(40)]
        same = {"flat": self._cands()["flat"], "flat2": self._cands()["flat"]}
        v = adjudicate_override(same, known, default="flat")
        self.assertNotEqual(v.decision, ACCEPT)


class PortfolioFDR(unittest.TestCase):
    def test_stream_finds_reals_and_controls_fdr(self):
        port = Portfolio(alpha=0.05)
        truth = {}
        specs = ([("real_%d" % i, 0.8, 200 + i) for i in range(6)]
                 + [("null_%d" % i, 0.0, 300 + i) for i in range(18)])
        for name, eff, stream in specs:
            truth[name] = eff > 0
            v = adjudicate_experiment(run_effect(eff, stream, eff_noise=0.6),
                                      ON, OFF, range(40), n_boot=150)
            port.submit(name, v, evidence_id=name)
        disc = port.discoveries
        self.assertGreaterEqual(sum(truth[d] for d in disc), 4)
        fdp = sum(not truth[d] for d in disc) / len(disc) if disc else 0.0
        self.assertLessEqual(fdp, 0.25)

    def test_double_spend_is_blocked(self):
        port = Portfolio(alpha=0.05)
        v = Verdict(decision=INCONCLUSIVE, kind="experiment", p_anytime=0.5)
        port.submit("claimA", v, evidence_id="receipt-1")
        with self.assertRaises(evidencegate.DoubleSpend):
            port.submit("claimB", v, evidence_id="receipt-1")

    def test_verdict_without_p_anytime_is_not_a_discovery(self):
        port = Portfolio(alpha=0.05)
        rec = port.submit("ov", Verdict(decision=ACCEPT, kind="override"))
        self.assertIsNone(rec["fdr_discovery"])
        self.assertEqual(port.n_discoveries, 0)


class Scenarios(unittest.TestCase):
    def test_all_controls_pass(self):
        r = validate.run_scenarios()
        self.assertTrue(r["all_pass"], r["controls"])


class Cli(unittest.TestCase):
    def _run(self, args):
        env = dict(os.environ)
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
        return subprocess.run([sys.executable, "-m", "verdictkit"] + args,
                              cwd=root, env=env, capture_output=True, text=True)

    def test_demo_exits_zero(self):
        r = self._run(["demo"])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("ALL CONTROLS PASS", r.stdout)

    def test_help(self):
        r = self._run([])
        self.assertEqual(r.returncode, 0)
        self.assertIn("verdictkit", r.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
