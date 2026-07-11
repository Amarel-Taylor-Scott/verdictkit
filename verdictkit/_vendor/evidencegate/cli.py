"""evidencegate command-line interface.

``evidencegate demo`` runs the honest validation of all four gates — the
anytime-valid e-process vs naive peeking, the noninferiority gate, online-FDR
(LORD), and the audit ledger — and self-checks.
"""

import argparse
import sys

from .validate import run_scenarios


def cmd_demo(args, out=sys.stdout):
    out.write("evidencegate demo — the honest-validation doctrine, enforced\n\n")
    r = run_scenarios()
    ep = r["eprocess"]
    out.write("1. Anytime-valid e-process (peek as often as you like):\n")
    out.write("   type-I error, continuously monitored:\n")
    out.write("     e-process       = %.3f   (target <= %.2f — controlled)\n"
              % (ep["eprocess_type_I"], ep["alpha"]))
    out.write("     naive z-test, peeked every step = %.3f   (%.1fx inflated!)\n"
              % (ep["naive_peeking_type_I"], ep["naive_peeking_type_I"] / ep["alpha"]))
    out.write("   power at a real effect = %.3f\n\n" % ep["eprocess_power"])

    ni = r["noninferiority"]
    out.write("2. Noninferiority gate: equal candidate passes=%s, worse-than-margin passes=%s\n\n"
              % (ni["equal_passes"], ni["worse_fails"]))

    lo = r["lord"]
    out.write("3. Online FDR (LORD) over a 1000-test stream:\n")
    out.write("   empirical FDR = %.3f (target <= %.2f)   power = %.3f\n\n"
              % (lo["empirical_fdr"], lo["alpha"], lo["power"]))

    lg = r["ledger"]
    out.write("4. Audit ledger: double-spend blocked=%s, distinct evidence allowed=%s\n"
              % (lg["reused_blocked"], lg["distinct_allowed"]))

    out.write("\n  Controls:\n")
    for name, ok in r["controls"].items():
        out.write("    [%s] %s\n" % ("PASS" if ok else "FAIL", name))
    out.write("\n  %s\n" % ("ALL CONTROLS PASS" if r["all_pass"] else "SOME CONTROLS FAILED"))
    return 0 if r["all_pass"] else 1


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="evidencegate",
        description="Anytime-valid evidence gates: e-process, noninferiority, online-FDR, ledger.")
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("demo", help="run the honest validation of all gates")
    args = p.parse_args(argv)
    if args.cmd == "demo":
        return cmd_demo(args)
    p.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
