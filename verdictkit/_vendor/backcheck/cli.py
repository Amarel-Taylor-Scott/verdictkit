"""backcheck command-line interface.

``backcheck demo`` runs the honest scenarios — gate accept/reject behaviour and
the tail-vs-random holdout fidelity study — and self-checks the results.
"""

import argparse
import sys

from .validate import run_scenarios


def cmd_demo(args, out=sys.stdout):
    out.write("backcheck demo — held-out backtest gate (%d seeds)\n\n" % args.seeds)
    r = run_scenarios(seeds=args.seeds)
    out.write("Gate behaviour:\n")
    out.write("  accepts a genuinely-better candidate (true positive): %.2f\n"
              % r["true_positive_rate"])
    out.write("  keeps the default when nothing is better (true negative): %.2f\n"
              % r["true_negative_rate"])
    out.write("\nWhere to hold out from (extrapolation task):\n")
    out.write("  corr(tail-holdout backtest,   true hidden error) = %.3f\n"
              % r["corr_tail_vs_hidden"])
    out.write("  corr(random-holdout backtest, true hidden error) = %.3f\n"
              % r["corr_random_vs_hidden"])
    out.write("  -> tail-holdout tracks real deployment error far better.\n")

    checks = {
        "gate accepts real improvements": r["true_positive_rate"] >= 0.8,
        "gate does no harm (true negative)": r["true_negative_rate"] >= 0.9,
        "tail-holdout predicts deployment better": r["tail_predicts_deployment_better"],
    }
    out.write("\nSelf-check:\n")
    for name, ok in checks.items():
        out.write("  [%s] %s\n" % ("PASS" if ok else "FAIL", name))
    allpass = all(checks.values())
    out.write("\n  %s\n" % ("ALL CHECKS PASS" if allpass else "SOME CHECKS FAILED"))
    return 0 if allpass else 1


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="backcheck",
        description="Trust-but-verify overrides via held-out backtesting.")
    sub = p.add_subparsers(dest="cmd")
    d = sub.add_parser("demo", help="run the honest scenarios and self-check")
    d.add_argument("--seeds", type=int, default=30)
    args = p.parse_args(argv)
    if args.cmd == "demo":
        return cmd_demo(args)
    p.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
