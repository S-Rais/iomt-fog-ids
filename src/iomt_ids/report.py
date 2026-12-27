"""Evaluation report: comparison tables, charts and an HTML page (FR7, FR9)."""
from __future__ import annotations

import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

NAVY, ORANGE, GREEN, GOLD, GREY, PURPLE = "#1F4E79", "#C55A11", "#548235", "#BF9000", "#7F7F7F", "#7030A0"
MODE_COLOR = {"tiered": NAVY, "full": ORANGE, "noids": GREY}
TIER_Y = {"FULL": 3, "REDUCED": 2, "MINIMAL": 1, "FAILSAFE": 0}

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 10})


def load_runs(runs_dir: str | Path) -> list[dict]:
    out = []
    for p in sorted(Path(runs_dir).glob("*/summary.json")):
        s = json.loads(p.read_text())
        s["_dir"] = str(p.parent)
        out.append(s)
    return out


def comparison_rows(runs: list[dict]) -> list[dict]:
    rows = []
    for s in runs:
        d, f, r = s.get("detection", {}), s["fast_path"], s["resources"]
        rows.append({
            "scenario": s["meta"]["scenario"], "mode": s["meta"]["mode"],
            "packets": f["packets_in"], "fwd_p95_us": f["fwd_latency_us_p95"],
            "fwd_p99_us": f["fwd_latency_us_p99"], "benign_held": f["benign_packets_held"],
            "critical_held": f["critical_held"],
            "windows": d.get("windows", 0),
            "DR": d.get("binary_detection_rate") if d.get("attack_windows", 1) else "n/a", "FAR": d.get("false_alarm_rate"),
            "mc_acc": d.get("multiclass_accuracy"),
            "lag_p95_ms": d.get("lag_ms_p95"), "deadline_miss": d.get("deadline_miss_rate"),
            "alerts": s["response"]["alerts"], "restricted": s["response"]["restricted"],
            "cpu_mean": r["cpu_mean"] if r["samples"] else "-", "switches": r["tier_switches"],
        })
    return rows


# ------------------------------------------------------------------------------------------
def chart_tiers(bench: dict, out: Path) -> Path:
    tiers = ["FULL", "REDUCED", "MINIMAL"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.0))
    vals = [[bench[t][k] for t in tiers] for k in ("multiclass_accuracy", "detection_rate", "macro_f1")]
    x = np.arange(3)
    for i, (lab, col) in enumerate([("Multiclass acc.", NAVY), ("Detection rate", GREEN), ("Macro-F1", GOLD)]):
        axes[0].bar(x + (i - 1) * 0.26, vals[i], 0.26, label=lab, color=col)
    axes[0].set_xticks(x, tiers); axes[0].set_ylim(0, 1.05); axes[0].set_title("Detection quality (test split)")
    axes[0].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
    lat = [bench[t]["latency_ms_p95"] for t in tiers]
    axes[1].bar(tiers, lat, color=[NAVY, GOLD, GREEN])
    for i, v in enumerate(lat):
        axes[1].text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    axes[1].set_title("p95 latency per window (ms)")
    size = [bench[t]["size_kb"] for t in tiers]
    axes[2].bar(tiers, size, color=[NAVY, GOLD, GREEN]); axes[2].set_yscale("log")
    for i, v in enumerate(size):
        axes[2].text(i, v, f"{v:,.0f} KB", ha="center", va="bottom", fontsize=8)
    axes[2].set_title("Model size on disk (log scale)")
    fig.tight_layout()
    p = out / "tiers.png"; fig.savefig(p, dpi=160); plt.close(fig)
    return p


def chart_confusion(bench: dict, tier: str, out: Path) -> Path:
    cm = np.array(bench[tier]["confusion"]["matrix"], dtype=float)
    labels = bench[tier]["confusion"]["labels"]
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right"); ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if norm[i, j] > .55 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"{tier} tier - row-normalised confusion")
    fig.tight_layout()
    p = out / f"confusion_{tier}.png"; fig.savefig(p, dpi=160); plt.close(fig)
    return p


def chart_shap(ranking: list[dict], out: Path, k: int = 15) -> Path:
    top = ranking[:k][::-1]
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    ax.barh([r["feature"] for r in top], [r["mean_abs_shap"] for r in top], color=NAVY)
    ax.set_xlabel("mean |SHAP| (all classes)"); ax.set_title(f"Top-{k} features -> REDUCED tier")
    fig.tight_layout()
    p = out / "shap_top15.png"; fig.savefig(p, dpi=160); plt.close(fig)
    return p


def chart_mode_compare(rows: list[dict], out: Path) -> Path:
    scen = sorted({r["scenario"] for r in rows if r["mode"] != "noids"})
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0))
    x = np.arange(len(scen))
    for k, (metric, title) in enumerate([("lag_p95_ms", "Detection lag p95 (ms)"),
                                         ("deadline_miss", "Deadline-miss rate"),
                                         ("DR", "Binary detection rate")]):
        for i, mode in enumerate(("tiered", "full")):
            raw = [next((r[metric] for r in rows if r["scenario"] == s and r["mode"] == mode), None) for s in scen]
            # BUG-09: "n/a" (no attack windows) must not reach matplotlib as a category value
            vals = [v if isinstance(v, (int, float)) else 0.0 for v in raw]
            axes[k].bar(x + (i - .5) * .38, vals, .38, label=mode, color=MODE_COLOR[mode])
        axes[k].set_xticks(x, scen); axes[k].set_title(title)
        if metric == "lag_p95_ms":
            axes[k].set_yscale("log")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    p = out / "mode_compare.png"; fig.savefig(p, dpi=160); plt.close(fig)
    return p


def chart_forwarding(runs: list[dict], scenario: str, out: Path) -> Path | None:
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    any_ = False
    for s in runs:
        if s["meta"]["scenario"] != scenario:
            continue
        f = Path(s["_dir"]) / "fwd_latency_us.npy"
        if not f.exists():
            continue
        v = np.sort(np.load(f))
        if not len(v):
            continue
        any_ = True
        ax.plot(v, np.linspace(0, 1, len(v)), label=s["meta"]["mode"], color=MODE_COLOR[s["meta"]["mode"]])
    if not any_:
        plt.close(fig); return None
    ax.set_xscale("log"); ax.set_xlabel("forwarding latency per packet (µs, log)"); ax.set_ylabel("CDF")
    ax.set_title(f"{scenario}: patient-data forwarding latency"); ax.legend(frameon=False)
    fig.tight_layout()
    p = out / f"forwarding_{scenario}.png"; fig.savefig(p, dpi=160); plt.close(fig)
    return p


def chart_timeline(summary: dict, out: Path) -> Path | None:
    tl = summary.get("timeline") or []
    if not tl:
        return None
    t = [x["t"] for x in tl]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 4.2), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    a1.plot(t, [x["cpu"] for x in tl], color=NAVY, label="CPU % (process / effective CPUs)")
    a1b = a1.twinx()
    a1b.plot(t, [max(x["p95_ms"], 0.1) for x in tl], color=ORANGE, label="p95 detection lag (ms)")
    a1b.axhline(summary["meta"]["budget_ms"], color=ORANGE, ls="--", lw=.8, label="latency budget")
    a1b.set_yscale("log"); a1b.set_ylabel("p95 lag ms (log)", color=ORANGE)
    a1.set_ylabel("CPU %", color=NAVY)
    a1.set_title(f"{summary['meta']['scenario']} ({summary['meta']['mode']}): load, latency and tier over time")
    # tier steps
    pts, cur = [(0, TIER_Y["FULL"])], "FULL"
    for sw in summary["resources"]["switch_log"]:
        pts.append((sw["t_rel"], TIER_Y[cur])); cur = sw["to"]; pts.append((sw["t_rel"], TIER_Y[cur]))
    pts.append((t[-1], TIER_Y[cur]))
    a2.plot([p[0] for p in pts], [p[1] for p in pts], color=GREEN, lw=2, drawstyle="steps-post")
    a2.set_yticks(list(TIER_Y.values()), list(TIER_Y.keys())); a2.set_ylim(-.5, 3.5)
    a2.set_xlabel("seconds since start"); a2.set_ylabel("tier")
    lines = a1.get_lines() + a1b.get_lines()
    a1.legend(lines, [ln.get_label() for ln in lines], frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    p = out / f"timeline_{summary['meta']['scenario']}_{summary['meta']['mode']}.png"
    fig.savefig(p, dpi=160); plt.close(fig)
    return p


# ------------------------------------------------------------------------------------------
def _table(rows: list[dict], cols: list[str] | None = None) -> str:
    if not rows:
        return "<p><em>none</em></p>"
    cols = cols or list(rows[0])
    head = "".join(f"<th>{html.escape(c)}</th>" for c in cols)
    def cell(v):
        return "-" if v is None or v == "" else html.escape(str(v))
    body = "".join("<tr>" + "".join(f"<td>{cell(r.get(c))}</td>" for c in cols) + "</tr>" for r in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def build_report(models_root="models", runs_dir="reports/runs", out_dir="reports") -> Path:
    out = Path(out_dir); figs = out / "figures"; figs.mkdir(parents=True, exist_ok=True)
    sections, images = [], {}
    synthetic = False
    synth_sets, real_sets = [], []
    for ms in ("ciciomt", "iomtind"):
        d = Path(models_root) / ms
        if not (d / "benchmark.json").exists():
            continue
        bench = json.loads((d / "benchmark.json").read_text())
        meta = json.loads((d / "metadata.json").read_text())
        synthetic |= bool(meta.get("synthetic"))
        (synth_sets if meta.get("synthetic") else real_sets).append(ms)
        sub = figs / ms; sub.mkdir(exist_ok=True)
        images[f"{ms}_tiers"] = chart_tiers(bench, sub)
        images[f"{ms}_conf"] = chart_confusion(bench, "FULL", sub)
        images[f"{ms}_shap"] = chart_shap(json.loads((d / "feature_ranking.json").read_text()), sub)
        rows = [{"tier": t, "features": bench[t]["features"], "binary_acc": bench[t]["binary_accuracy"],
                 "DR": bench[t]["detection_rate"], "FAR": bench[t]["false_alarm_rate"],
                 "multiclass_acc": bench[t]["multiclass_accuracy"], "macro_F1": bench[t]["macro_f1"],
                 "p50_ms": bench[t]["latency_ms_p50"], "p95_ms": bench[t]["latency_ms_p95"],
                 "size_KB": bench[t]["size_kb"], "envelope_met": bench[t]["envelope"]["met"]}
                for t in ("FULL", "REDUCED", "MINIMAL")]
        fs = bench["FAILSAFE_rules"]
        rows.append({"tier": "FAILSAFE (rules)", "features": fs["rules"], "binary_acc": fs["binary_accuracy"],
                     "DR": fs["detection_rate"], "FAR": fs["false_alarm_rate"]})
        sections.append(f"<h2>Model set: {ms} {'(SYNTHETIC DATA)' if meta.get('synthetic') else ''}</h2>"
                        f"<p>Train/val/test = {meta['split']}. Classes: {', '.join(meta['classes'])}.</p>"
                        + _table(rows)
                        + f"<img class='wide' src='figures/{ms}/tiers.png'>"
                          f"<div class='grid'><img src='figures/{ms}/confusion_FULL.png'>"
                          f"<img src='figures/{ms}/shap_top15.png'></div>")
    runs = load_runs(runs_dir)
    if runs:
        rows = comparison_rows(runs)
        (out / "comparison.json").write_text(json.dumps(rows, indent=2))
        chart_mode_compare(rows, figs)
        imgs = "<img class='wide' src='figures/mode_compare.png'><div class='grid'>"
        for sc in ("S2", "S6"):
            if chart_forwarding(runs, sc, figs):
                imgs += f"<img src='figures/forwarding_{sc}.png'>"
        imgs += "</div>"
        for s in runs:
            if s["meta"]["mode"] == "tiered" and s["meta"]["scenario"] in ("S2", "S6"):
                p = chart_timeline(s, figs)
                if p:
                    imgs += f"<img src='figures/{p.name}' class='wide'>"
        sections.append("<h2>Scenario comparison (tiered = proposed; full, noids = baselines)</h2>"
                        + _table(rows) + imgs)
        alerts = []
        for s in runs:
            f = Path(s["_dir"]) / "alerts.jsonl"
            if f.exists() and s["meta"]["mode"] == "tiered":
                for line in f.read_text().splitlines()[:4]:
                    a = json.loads(line)
                    alerts.append({"scenario": s["meta"]["scenario"], "src": a["src"],
                                   "class": a["attack_class"], "action": a["action"], "tier": a["tier"],
                                   "top_features": ", ".join(f"{x['feature']}" for x in a["top_features"][:3])})
        sections.append("<h2>Sample alerts with SHAP explanations</h2>" + _table(alerts))
    names = {"ciciomt": "CICIoMT2024", "iomtind": "IoMT-IND2026"}
    if synth_sets and real_sets:
        banner = ("<div class='warn'>Data used: <b>" + ", ".join(names[m] for m in real_sets) + "</b> = REAL dataset; "
                  + ", ".join(names[m] for m in synth_sets) + " = SYNTHETIC stand-in (scenarios using it, e.g. S5, "
                  "are pipeline demonstrations only).</div>")
    elif synthetic:
        banner = ("<div class='warn'>Results below were produced on SYNTHETIC stand-in data so the pipeline can run "
                  "without the subscription datasets. Re-run on CICIoMT2024 / IoMT-IND2026 before quoting numbers.</div>")
    else:
        banner = ""
    page = f"""<!doctype html><html><head><meta charset='utf-8'><title>IoMT Fog IDS - Evaluation</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;margin:24px;color:#1a1a1a;max-width:1200px}}
h1{{color:{NAVY}}} h2{{color:{NAVY};border-bottom:2px solid #DEEBF7;padding-bottom:4px;margin-top:32px}}
table{{border-collapse:collapse;font-size:12px;margin:10px 0}} th{{background:{NAVY};color:#fff;padding:5px 8px}}
td{{border:1px solid #d0d7de;padding:4px 8px}} tr:nth-child(even) td{{background:#f4f8fc}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:12px;align-items:start;margin:10px 0}}
.grid img{{width:100%;border:1px solid #eee}} img.wide{{width:100%;border:1px solid #eee;margin:8px 0}}
.warn{{background:#FBE5D6;border:1px solid {ORANGE};padding:10px 14px;border-radius:6px}}</style></head><body>
<h1>Resource-Aware IoMT Fog-Node IDS - Evaluation Report</h1>{banner}{''.join(sections)}</body></html>"""
    p = out / "report.html"
    p.write_text(page, encoding="utf-8")
    return p
