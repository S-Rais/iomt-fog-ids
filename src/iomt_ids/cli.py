"""Command-line interface: ``iomt-ids <command>`` (or ``python -m iomt_ids``)."""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from tabulate import tabulate

from . import __version__

BANNER = "IoMT Fog-Node IDS v" + __version__


def _cfg(args):
    from .config import load_config
    return load_config(args.config)


def cmd_synth(args):
    from .data.synthetic import make_ciciomt, make_iomtind
    out = Path(args.out)
    m1 = make_ciciomt(out / "ciciomt2024", rows=args.rows, test_rows=args.test_rows, seed=args.seed)
    m2 = make_iomtind(out / "iomtind2026" / "original_data_iot.csv", rows=args.ind_rows, seed=args.seed + 4)
    print(f"[synthetic] CICIoMT2024-shaped: {sum(m1['files'].values()):,} rows in {len(m1['files'])} files "
          f"-> {out / 'ciciomt2024'}")
    print(f"[synthetic] IoMT-IND2026-shaped: {m2['rows']:,} rows -> {out / 'iomtind2026'}")
    print("[synthetic] NOTE: synthetic stand-in data, for pipeline demonstration only.")


def _is_synthetic(path: Path) -> bool:
    """True when the data folder (or one of its 3 nearest parents) carries the synthetic marker."""
    path = path.resolve()
    candidates = [path if path.is_dir() else path.parent, *path.parents][:4]
    return any((p / "SYNTHETIC_README.json").exists() for p in candidates)


def cmd_train(args):
    from .train import train_model_set
    cfg = _cfg(args)
    if args.dataset == "ciciomt":
        from .data.ciciomt import FEATURES_44, load_ciciomt
        from .labels import PRIMARY_CLASSES
        df = load_ciciomt(args.data, split=args.split, max_rows_per_file=args.max_rows_per_file, seed=args.seed)
        feats, classes = FEATURES_44, PRIMARY_CLASSES
    else:
        from .data.iomtind import FEATURES, load_iomtind
        from .labels import SECONDARY_CLASSES
        df = load_iomtind(args.data)
        feats, classes = FEATURES, SECONDARY_CLASSES
    synthetic = _is_synthetic(Path(args.data))
    out = Path(args.out or f"models/{args.dataset}")
    print(f"[train] {args.dataset}: {len(df):,} rows, {len(feats)} features, classes={classes}"
          f"{'  (SYNTHETIC)' if synthetic else ''}")
    t0 = time.time()
    res = train_model_set(df, feats, classes, out, cfg, args.dataset, synthetic, args.seed,
                          args.max_rows_per_class)
    print(f"[train] done in {time.time() - t0:.1f}s -> {out}")
    _print_bench(res["benchmark"])


def _print_bench(bench):
    rows = []
    for t in ("FULL", "REDUCED", "MINIMAL"):
        b = bench[t]
        rows.append([t, b["features"], b["binary_accuracy"], b["detection_rate"], b["false_alarm_rate"],
                     b["multiclass_accuracy"], b["macro_f1"], b["latency_ms_p50"], b["latency_ms_p95"],
                     b["size_kb"], "yes" if b["envelope"]["met"] else "NO"])
    fs = bench["FAILSAFE_rules"]
    rows.append(["FAILSAFE", f"{fs['rules']} rules", fs["binary_accuracy"], fs["detection_rate"],
                 fs["false_alarm_rate"], "-", "-", "-", "-", "-", "-"])
    print(tabulate(rows, headers=["tier", "feat", "bin_acc", "DR", "FAR", "mc_acc", "macroF1",
                                  "p50 ms", "p95 ms", "KB", "envelope"], tablefmt="github"))


def cmd_benchmark(args):
    p = Path(args.models) / "benchmark.json"
    if not p.exists():
        sys.exit(f"No benchmark at {p}; run `iomt-ids train` first.")
    bench = json.loads(p.read_text())
    _print_bench(bench)
    print("\nPer-class recall (FULL):")
    print(tabulate(sorted(bench["FULL"]["per_class_recall"].items()), headers=["class", "recall"],
                   tablefmt="github"))


def _print_summary(s):
    f, d, r, run = s["fast_path"], s.get("detection", {}), s["response"], s.get("run", {})
    print(f"\n== {s['meta']['scenario']} | mode={s['meta']['mode']} | {s['meta']['title']}")
    print(tabulate([
        ["packets in / forwarded / held", f"{f['packets_in']} / {f['forwarded']} / {f['held']}"],
        ["held reasons", f['held_reasons'] or "-"],
        ["benign packets held (by reason)", f"{f['benign_packets_held']} of {f['benign_packets_in']} "
                                            f"{f.get('benign_held_reasons') or ''}"],
        ["patient-critical forwarded / held", f"{f['critical_forwarded']} / {f['critical_held']}"],
        ["forwarding latency p50 / p95 / p99 (µs)",
         f"{f['fwd_latency_us_p50']} / {f['fwd_latency_us_p95']} / {f['fwd_latency_us_p99']}"],
        ["windows detected", d.get("windows", 0)],
        ["detection rate / false-alarm rate", f"{d.get('binary_detection_rate', '-')} / {d.get('false_alarm_rate', '-')}"],
        ["multiclass accuracy", d.get("multiclass_accuracy", "-")],
        ["detection lag p50 / p95 / p99 (ms)", f"{d.get('lag_ms_p50', '-')} / {d.get('lag_ms_p95', '-')} / {d.get('lag_ms_p99', '-')}"],
        ["deadline-miss rate", d.get("deadline_miss_rate", "-")],
        ["windows by tier", d.get("windows_by_tier", "-")],
        ["alerts / restricted / alert-only (critical)", f"{r['alerts']} / {r['restricted']} / {r['alert_only_patient_critical']}"],
        ["tier switches", s["resources"]["tier_switches"]],
        ["CPU mean / max %", f"{s['resources']['cpu_mean']} / {s['resources']['cpu_max']}"],
        ["final tier", run.get("final_tier")],
    ], tablefmt="simple"))
    for sw in s["resources"]["switch_log"]:
        print(f"   t={sw['t_rel']:>6}s  {sw['from']:>8} -> {sw['to']:<8} {sw['reason']}")


def cmd_simulate(args):
    from .scenarios import run_scenario
    s = run_scenario(args.scenario, args.mode, args.models, args.out, args.config, args.duration, args.seed)
    _print_summary(s)
    print(f"\nrun folder: {Path(args.out) / (args.scenario + '_' + args.mode)}")


def cmd_run_all(args):
    from .scenarios import run_all
    scen = args.scenarios.split(",") if args.scenarios else None
    modes = args.modes.split(",") if args.modes else None
    run_all(scen, modes, args.models, args.out, args.config, args.duration, args.seed)
    print(f"\nall runs in {args.out}; build the report with `iomt-ids report`")


def cmd_report(args):
    from .report import build_report, comparison_rows, load_runs
    p = build_report(args.models, args.runs, args.out)
    runs = load_runs(args.runs)
    if runs:
        rows = comparison_rows(runs)
        cols = ["scenario", "mode", "DR", "FAR", "lag_p95_ms", "deadline_miss", "fwd_p99_us",
                "benign_held", "critical_held", "alerts", "switches", "cpu_mean"]
        print(tabulate([[r[c] for c in cols] for r in rows], headers=cols, tablefmt="github"))
    print(f"\nreport: {p}")


def cmd_explain(args):
    import pandas as pd

    from .m3_features import FeatureExtractor
    from .m4_detector import load_model_set
    from .m7_explainer import Explainer
    ms = load_model_set(args.models)
    test = pd.read_pickle(Path(args.models) / "test_records.pkl")
    feats = ms["meta"]["features"]
    ex = FeatureExtractor(ms["preprocessor"], test[feats].to_numpy(), feats)
    model = ms["models"][args.tier]
    x = ex.extract(args.record, model.features)
    p = model.predict_binary(x)
    cls, _ = model.predict_class(x)
    print(f"record {args.record}: true={test['label'].iloc[args.record]}  tier={args.tier}  "
          f"P(attack)={p:.3f}  class={cls}")
    rows = Explainer(ms["models"], ex, top_k=args.top_k).explain_now(args.record, args.tier, cls)
    print(tabulate([[r["feature"], r["value"], r["shap"]] for r in rows],
                   headers=["feature", "raw value", "SHAP (toward class)"], tablefmt="github"))


def cmd_demo(args):
    """Everything in one go: synthetic data -> train both sets -> all scenarios -> report."""
    ns = argparse.Namespace
    cmd_synth(ns(out="data/synthetic", rows=args.rows, test_rows=args.rows // 3, ind_rows=args.rows // 3,
                 seed=7))
    for ds, path in (("ciciomt", "data/synthetic/ciciomt2024"),
                     ("iomtind", "data/synthetic/iomtind2026/original_data_iot.csv")):
        cmd_train(ns(dataset=ds, data=path, split=None, max_rows_per_file=None, max_rows_per_class=None,
                     out=None, seed=42, config=args.config))
    cmd_run_all(ns(scenarios=None, modes=None, models="models", out="reports/runs", config=args.config,
                   duration=args.duration, seed=0))
    cmd_report(ns(models="models", runs="reports/runs", out="reports"))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="iomt-ids", description=BANNER)
    ap.add_argument("--config", default="configs/gateway.yaml" if Path("configs/gateway.yaml").exists() else None)
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--version", action="version", version=BANNER)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("synth", help="generate SYNTHETIC stand-in datasets")
    s.add_argument("--out", default="data/synthetic"); s.add_argument("--rows", type=int, default=60000)
    s.add_argument("--test-rows", type=int, default=20000); s.add_argument("--ind-rows", type=int, default=20000)
    s.add_argument("--seed", type=int, default=7); s.set_defaults(fn=cmd_synth)

    s = sub.add_parser("train", help="train FULL/REDUCED/MINIMAL tiers + rules for one dataset")
    s.add_argument("--dataset", choices=["ciciomt", "iomtind"], default="ciciomt")
    s.add_argument("--data", required=True, help="folder with CICIoMT2024 CSVs, or IoMT-IND2026 CSV")
    s.add_argument("--split", default=None, help="only use files whose path contains train/test")
    s.add_argument("--max-rows-per-file", type=int, default=None)
    s.add_argument("--max-rows-per-class", type=int, default=None)
    s.add_argument("--out", default=None); s.add_argument("--seed", type=int, default=42)
    s.set_defaults(fn=cmd_train)

    s = sub.add_parser("benchmark", help="print the tier benchmark of a trained model set")
    s.add_argument("--models", default="models/ciciomt"); s.set_defaults(fn=cmd_benchmark)

    for name, fn, hlp in (("simulate", cmd_simulate, "run one scenario in one mode"),
                          ("run-all", cmd_run_all, "run scenarios x modes")):
        s = sub.add_parser(name, help=hlp)
        if name == "simulate":
            s.add_argument("--scenario", default="S2", choices=["S1", "S2", "S3", "S4", "S5", "S6"])
            s.add_argument("--mode", default="tiered", choices=["tiered", "full", "noids"])
        else:
            s.add_argument("--scenarios", default=None, help="comma list, e.g. S1,S2")
            s.add_argument("--modes", default=None, help="comma list of tiered,full,noids")
        s.add_argument("--duration", type=float, default=30.0)
        s.add_argument("--models", default="models"); s.add_argument("--out", default="reports/runs")
        s.add_argument("--seed", type=int, default=0); s.set_defaults(fn=fn)

    s = sub.add_parser("report", help="build reports/report.html from all runs")
    s.add_argument("--models", default="models"); s.add_argument("--runs", default="reports/runs")
    s.add_argument("--out", default="reports"); s.set_defaults(fn=cmd_report)

    s = sub.add_parser("explain", help="SHAP explanation for one held-out record")
    s.add_argument("--models", default="models/ciciomt"); s.add_argument("--record", type=int, default=0)
    s.add_argument("--tier", default="FULL", choices=["FULL", "REDUCED", "MINIMAL"])
    s.add_argument("--top-k", type=int, default=5); s.set_defaults(fn=cmd_explain)

    s = sub.add_parser("demo", help="synthetic data -> train -> all scenarios -> report")
    s.add_argument("--rows", type=int, default=60000); s.add_argument("--duration", type=float, default=20.0)
    s.set_defaults(fn=cmd_demo)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    print(BANNER)
    args.fn(args)


if __name__ == "__main__":
    main()
