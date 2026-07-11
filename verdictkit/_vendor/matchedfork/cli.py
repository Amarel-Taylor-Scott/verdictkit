"""matchedfork command-line interface.

``matchedfork demo`` runs the honest validation — a genuinely causal system
(matched effect, sham, dose-response, knockout->rescue) and a confounded one
where matched forking is right and the naive unmatched comparison is fooled —
and self-checks.
"""

import argparse
import sys

from .validate import run_scenarios


def cmd_demo(args, out=sys.stdout):
    out.write("matchedfork demo — did X actually cause Y?\n\n")
    r = run_scenarios()

    ce = r["causal_effect"]
    out.write("Genuinely causal system:\n")
    out.write("  matched effect = %.2f  CI [%.2f, %.2f]  significant=%s\n"
              % (ce["mean"], ce["ci"][0], ce["ci"][1], ce["significant"]))
    sh = r["sham"]
    out.write("  sham of equal magnitude: real=%.2f vs sham=%.2f -> mechanism-specific=%s\n"
              % (sh["real"], sh["sham"], sh["mechanism_specific"]))
    dr = r["dose_response"]
    out.write("  dose-response: %s  monotone=%s (spearman=%.2f)\n"
              % ([round(e, 2) for e in dr["effects"]], dr["monotone"], dr["spearman"]))
    kr = r["knockout_rescue"]
    out.write("  knockout->rescue: base=%.1f -> on=%.1f -> knockout=%.1f -> rescue=%.1f  toggles=%s\n"
              % (kr["baseline"], kr["treat"], kr["knockout"], kr["rescue"], kr["toggles"]))

    out.write("\nConfounded system (X does NOT cause Y; a hidden variable rides the seed):\n")
    out.write("  MATCHED fork  = %.2f  significant=%s   <- correct: no effect\n"
              % (r["confound_matched"]["mean"], r["confound_matched"]["significant"]))
    out.write("  unmatched cmp = %.2f  significant=%s   <- FOOLED by the confound\n"
              % (r["confound_unmatched"]["mean"], r["confound_unmatched"]["significant"]))

    out.write("\n  Controls:\n")
    for name, ok in r["controls"].items():
        out.write("    [%s] %s\n" % ("PASS" if ok else "FAIL", name))
    out.write("\n  %s\n" % ("ALL CONTROLS PASS" if r["all_pass"] else "SOME CONTROLS FAILED"))
    return 0 if r["all_pass"] else 1


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="matchedfork",
        description="Reproducible causal testing for interventions.")
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("demo", help="run the honest validation and self-check")
    args = p.parse_args(argv)
    if args.cmd == "demo":
        return cmd_demo(args)
    p.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
