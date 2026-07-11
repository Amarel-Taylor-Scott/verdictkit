"""verdictkit command-line interface.

``verdictkit demo`` runs the honest validation — a real effect accepted, a
seed-confounded null that fools the naive comparison but not the matched
pipeline, a protected-metric regression that vetoes a primary win, a
wrong-direction rejection, the predictor-override path, and portfolio-level FDR
with double-spend protection — and self-checks (nonzero exit if any control
fails).
"""

import argparse
import sys

from .validate import run_scenarios


def cmd_demo(out=sys.stdout):
    out.write("verdictkit demo — turn an experiment into a defensible verdict\n")
    out.write("(composing matchedfork + evidencegate + backcheck)\n\n")
    r = run_scenarios()

    a = r["real_effect"]
    out.write("A. Real effect:            decision=%s  (matched effect=%+.3f, e-value=%.1f)\n"
              % (a["decision"], a["effect"], a["e_value"]))

    b = r["confounded_null"]
    out.write("\nB. Confounded NULL (the headline) — truth is *no effect*:\n")
    out.write("   naive unmatched+peeked : effect=%+.3f  significant=%s  <- FOOLED\n"
              % (b["naive_effect"], b["naive_significant"]))
    out.write("   verdictkit (matched)   : effect=%+.3f  decision=%s   <- honest\n"
              % (b["matched_effect"], b["decision"]))

    c = r["protected"]
    out.write("\nC. Primary up, protected metric regresses:\n")
    out.write("   without protected gate = %s   with protected gate = %s"
              "  (NI lower bound=%+.3f)\n"
              % (c["without_protected"], c["with_protected"], c["ni_lower_bound"]))

    d = r["wrong_direction"]
    out.write("\nD. Significant move in the WRONG direction: decision=%s (effect=%+.3f)\n"
              % (d["decision"], d["effect"]))

    e = r["override"]
    out.write("\nE. Predictor override (backcheck path): accept=%s winner=%s ; decline=%s\n"
              % (e["accept_decision"], e["winner"], e["decline_decision"]))

    f = r["portfolio"]
    out.write("\nF. Portfolio over %d experiments (%d real): %d discoveries, "
              "%d real / %d false (FDP=%.2f); double-spend caught=%s\n"
              % (f["n_tested"], f["n_real"], f["n_discoveries"],
                 f["real_found"], f["false_found"], f["false_discovery_prop"],
                 f["double_spend_caught"]))

    out.write("\n  Controls:\n")
    for name, ok in r["controls"].items():
        out.write("    [%s] %s\n" % ("PASS" if ok else "FAIL", name))
    out.write("\n  %s\n" % ("ALL CONTROLS PASS" if r["all_pass"] else "SOME CONTROLS FAILED"))
    return 0 if r["all_pass"] else 1


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="verdictkit",
        description="Turn an experiment into a defensible ACCEPT/REJECT/INCONCLUSIVE verdict.")
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("demo", help="run the honest validation and self-check")
    args = p.parse_args(argv)
    if args.cmd == "demo":
        return cmd_demo()
    p.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
