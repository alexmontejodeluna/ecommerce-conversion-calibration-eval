"""CLI for shopcal: download, run, report, plot, check."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .benchmark import audit_session_csv, run_full_benchmark
from .data import download_shoppers, load_shoppers


def _cmd_download(args: argparse.Namespace) -> int:
    p = download_shoppers(Path(args.data_dir), force=args.force)
    print(f"Verified dataset ready: {p}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    csv_p = download_shoppers(Path(args.data_dir))
    df = load_shoppers(csv_p)
    metrics = run_full_benchmark(df)
    out = Path(args.results_dir) / "metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    met_path = Path(args.results_dir) / "metrics.json"
    if not met_path.exists():
        print(f"Missing {met_path}", file=sys.stderr)
        return 1
    m = json.loads(met_path.read_text(encoding="utf-8"))
    for view_key, title in (
        ("with_page_values", "Peak-season adaptation WITH PageValues (4,225 eval sessions)"),
        ("early_session_no_page_values", "Peak-season adaptation WITHOUT PageValues / early-session (4,225 eval sessions)"),
    ):
        print(f"\n=== {title} ===")
        header = f"{'Method':40s} {'ROC':>6s} {'PR':>6s} {'Brier':>7s} {'ECE':>6s} {'Acts':>6s} {'Prec':>6s} {'Net €':>9s}"
        print(header)
        print("-" * len(header))
        for rec in m["peak_adaptation"][view_key]["methods"]:
            print(
                f"{rec['label']:40s} {rec['roc_auc']:6.3f} {rec['pr_auc']:6.3f} {rec['brier']:7.4f} "
                f"{rec['ece']:6.4f} {rec['assists_triggered']:6d} {rec['assist_precision']*100:5.1f}% {rec['net_value_eur']:9,.0f}"
            )
    return 0


def _cmd_plot(args: argparse.Namespace) -> int:
    from .plot import generate_overview_plot

    out = generate_overview_plot(Path(args.results_dir) / "metrics.json", Path(args.output))
    print(f"Wrote chart: {out}")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    ref_df = pd.read_csv(args.ref_csv)
    cur_df = pd.read_csv(args.cur_csv)
    report = audit_session_csv(ref_df, cur_df, target_col=args.target_col, pred_col=args.pred_col)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Verdict: {report['verdict']} (flags={report['flags']})")
        print(f"Calibration: {report['calibration']}")
        if report["dominant_proxies"]:
            print(f"Dominant proxies: {report['dominant_proxies']}")
    return 2 if report["verdict"] != "OK" else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="shopcal", description="Seasonal e-commerce conversion calibration benchmark & audit CLI.")
    sub = p.add_subparsers(dest="command", required=True)

    p_d = sub.add_parser("download", help="Download UCI Online Shoppers (12,330 sessions) and verify SHA-256.")
    p_d.add_argument("--data-dir", default="data")
    p_d.add_argument("--force", action="store_true")
    p_d.set_defaults(func=_cmd_download)

    p_r = sub.add_parser("run", help="Run full benchmark and write results/metrics.json.")
    p_r.add_argument("--data-dir", default="data")
    p_r.add_argument("--results-dir", default="results")
    p_r.set_defaults(func=_cmd_run)

    p_rep = sub.add_parser("report", help="Print peak adaptation summary tables.")
    p_rep.add_argument("--results-dir", default="results")
    p_rep.set_defaults(func=_cmd_report)

    p_pl = sub.add_parser("plot", help="Generate assets/ecommerce_calibration_overview.png.")
    p_pl.add_argument("--results-dir", default="results")
    p_pl.add_argument("--output", default="assets/ecommerce_calibration_overview.png")
    p_pl.set_defaults(func=_cmd_plot)

    p_c = sub.add_parser("check", help="Audit reference & current session CSVs for proxy dominance, seasonal prior shift, and ECE.")
    p_c.add_argument("ref_csv")
    p_c.add_argument("cur_csv")
    p_c.add_argument("--target-col", default="target")
    p_c.add_argument("--pred-col", default=None)
    p_c.add_argument("--json", action="store_true")
    p_c.set_defaults(func=_cmd_check)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
