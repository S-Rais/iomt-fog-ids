"""Collect recorded run results into dashboard/data.js for the web dashboard.

Reads reports/runs/*/summary.json + metrics.sqlite and models/<set>/*.json.
Writes dashboard/data.js (window.IDS_DATA = {...}) so dashboard/index.html opens
straight from disk with no server and no internet.

Usage:  python scripts/build_dashboard_data.py [--models ciciomt] [--bin 0.5]
"""
import argparse, json, sqlite3, math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def pct(vals, q):
    if not vals:
        return None
    v = sorted(vals)
    k = (len(v) - 1) * q
    f, c = math.floor(k), math.ceil(k)
    return v[f] if f == c else v[f] + (v[c] - v[f]) * (k - f)


def load_run(d: Path, bin_s: float):
    s = json.loads((d / "summary.json").read_text())
    out = {"summary": s}
    db = d / "metrics.sqlite"
    if not db.exists():
        return out
    c = sqlite3.connect(db)
    det = c.execute("select src,true_label,pred_label,score,tier,path,lag_ms,deadline_met,critical,t_done "
                    "from detections order by t_done").fetchall()
    res = c.execute("select t,cpu,ram_free,p95_ms,queue from resources order by t").fetchall()
    sw = c.execute("select t,from_tier,to_tier,reason,cpu,p95_ms from tier_switches order by t").fetchall()
    times = [r[9] for r in det] + [r[0] for r in res]
    t0 = min(times) if times else 0.0
    dur = float(s.get("meta", {}).get("duration_s") or (max(times) - t0 if times else 0))
    nb = max(1, int(math.ceil(dur / bin_s)) + 1)
    bins = [{"t": round(i * bin_s, 2), "benign": 0, "attack": 0, "detected": 0, "missed": 0, "false_alarm": 0,
             "deadline_miss": 0, "lags": [], "tiers": {}, "src": {}} for i in range(nb)]
    srcs = {}
    for src, tl, pl, sc, tier, path, lag, met, crit, t in det:
        i = min(nb - 1, max(0, int((t - t0) / bin_s)))
        b = bins[i]
        atk = tl != "BENIGN"
        b["attack" if atk else "benign"] += 1
        flag = pl != "BENIGN"
        if atk and flag: b["detected"] += 1
        if atk and not flag: b["missed"] += 1
        if not atk and flag: b["false_alarm"] += 1
        if not met: b["deadline_miss"] += 1
        if lag is not None: b["lags"].append(lag)
        b["tiers"][tier] = b["tiers"].get(tier, 0) + 1
        k = b["src"].setdefault(src, [0, 0])
        k[1 if atk else 0] += 1
        info = srcs.setdefault(src, {"critical": bool(crit), "windows": 0, "attack": 0})
        info["windows"] += 1
        info["attack"] += int(atk)
    for b in bins:
        lags = b.pop("lags")
        b["p95"] = round(pct(lags, 0.95), 2) if lags else None
        b["tier"] = max(b["tiers"], key=b["tiers"].get) if b["tiers"] else None
    out["timeline"] = bins
    out["resources"] = [{"t": round(r[0] - t0, 2), "cpu": round(r[1], 1), "ram_free": round(r[2], 1),
                         "p95": round(r[3], 2) if r[3] is not None else None, "queue": r[4]} for r in res]
    out["switches"] = [{"t": round(r[0] - t0, 2), "from": r[1], "to": r[2], "reason": r[3], "cpu": r[4], "p95": r[5]}
                       for r in sw]
    out["sources"] = srcs
    al = []
    ap = d / "alerts.jsonl"
    if ap.exists():
        for line in ap.read_text().splitlines():
            if line.strip():
                a = json.loads(line)
                a["t"] = round(a.get("t", t0) - t0, 2)
                al.append(a)
    out["alerts"] = al
    step = max(1, len(det) // 400)
    out["events"] = [{"t": round(r[9] - t0, 2), "src": r[0], "truth": r[1], "pred": r[2], "score": round(r[3] or 0, 4),
                      "tier": r[4], "path": r[5], "lag": round(r[6] or 0, 2), "met": bool(r[7])} for r in det[::step]]
    out["duration"] = dur
    out["bin"] = bin_s
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="ciciomt")
    ap.add_argument("--bin", type=float, default=0.5)
    ap.add_argument("--runs", default=str(ROOT / "reports" / "runs"))
    a = ap.parse_args()
    md = ROOT / "models" / a.models
    data = {"model_set": a.models, "models": {}, "runs": {}}
    for f in ["benchmark", "metadata", "feature_ranking", "rules"]:
        p = md / f"{f}.json"
        if p.exists():
            data["models"][f] = json.loads(p.read_text())
    cmp_ = ROOT / "reports" / "comparison.json"
    if cmp_.exists():
        data["comparison"] = json.loads(cmp_.read_text())
    for d in sorted(Path(a.runs).glob("S*_*")):
        if (d / "summary.json").exists():
            data["runs"][d.name] = load_run(d, a.bin)
            print("run", d.name)
    out = ROOT / "dashboard" / "data.js"
    out.parent.mkdir(exist_ok=True)
    out.write_text("window.IDS_DATA = " + json.dumps(data, separators=(",", ":")) + ";\n")
    print(f"wrote {out} ({out.stat().st_size // 1024} KB, {len(data['runs'])} runs)")


if __name__ == "__main__":
    main()
