"""Offline training, tier building and benchmarking (design Fig. 4).

Runs on a workstation. Produces one *model set* (e.g. ``models/ciciomt``) with:
FULL / REDUCED / MINIMAL tier bundles, the training-split preprocessor, FAILSAFE
rules, the SHAP feature ranking, held-out replay records and a benchmark report.
"""
from __future__ import annotations

import json
import logging
import os
import platform
import subprocess
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.tree import DecisionTreeClassifier

from .data.prep import Preprocessor, clean, resample_train, split
from .labels import BENIGN
from .m4_detector import BoosterModel, TreeModel

log = logging.getLogger(__name__)

TIER_SPECS = {
    "FULL": {"n_features": None, "n_estimators": 300, "num_leaves": 63},
    "REDUCED": {"n_features": 15, "n_estimators": 120, "num_leaves": 31},
    "MINIMAL": {"n_features": 8, "max_depth": 6},
}


def _git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "not-a-git-checkout"


def _lgbm(objective, n_estimators, num_leaves, seed, n_classes=None):
    params = dict(n_estimators=n_estimators, num_leaves=num_leaves, learning_rate=0.08,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, min_child_samples=20,
                  random_state=seed, n_jobs=max(1, (os.cpu_count() or 2) - 0), verbose=-1)
    if objective == "multiclass":
        params.update(objective="multiclass", num_class=n_classes)
    else:
        params.update(objective="binary")
    return lgb.LGBMClassifier(**params)


def _eval_kwargs(model, X, y) -> dict:
    """LightGBM >= 4.7 deprecates ``eval_set`` in favour of ``eval_X``/``eval_y``;
    older versions only know ``eval_set`` (BUG-03). Pick whichever this version accepts."""
    import inspect
    params = inspect.signature(model.fit).parameters
    if "eval_X" in params:
        return {"eval_X": X, "eval_y": y}
    return {"eval_set": [(X, y)]}


def _fit_booster_tier(Xtr, ytr_bin, ytr_cls, Xva, yva_bin, yva_cls, classes, spec, seed):
    cls_index = {c: i for i, c in enumerate(classes)}
    early = [lgb.early_stopping(30, verbose=False)]
    b = _lgbm("binary", spec["n_estimators"], spec["num_leaves"], seed)
    b.fit(Xtr, ytr_bin, callbacks=early, **_eval_kwargs(b, Xva, yva_bin))
    m = _lgbm("multiclass", spec["n_estimators"], spec["num_leaves"], seed, len(classes))
    yva_idx = np.vectorize(cls_index.get)(yva_cls)
    m.fit(Xtr, np.vectorize(cls_index.get)(ytr_cls), callbacks=early, **_eval_kwargs(m, Xva, yva_idx))
    return b.booster_, m.booster_


def _fit_tree_tier(Xtr, ytr_bin, ytr_cls, spec, seed):
    b = DecisionTreeClassifier(max_depth=spec["max_depth"], min_samples_leaf=20,
                               class_weight="balanced", random_state=seed).fit(Xtr, ytr_bin)
    m = DecisionTreeClassifier(max_depth=spec["max_depth"], min_samples_leaf=20,
                               class_weight="balanced", random_state=seed).fit(Xtr, ytr_cls)
    return b, m


def feature_importance_from_shap(values, n_features: int) -> np.ndarray:
    """Mean |SHAP| per feature for any SHAP output layout (BUG-01).

    SHAP returns a list per class (old), (rows, features, classes) (>=0.45 for
    multiclass LightGBM) or (rows, features) (binary). The feature axis is found by
    its length instead of being assumed.
    """
    if isinstance(values, list):
        return np.mean([np.abs(np.asarray(v)).mean(axis=0) for v in values], axis=0)
    arr = np.abs(np.asarray(values))
    if arr.ndim == 2:
        return arr.mean(axis=0)
    axes = [i for i, n in enumerate(arr.shape) if n == n_features]
    if not axes:
        raise ValueError(f"No SHAP axis of length {n_features} in shape {arr.shape}")
    f_axis = 1 if 1 in axes else axes[-1]
    return arr.mean(axis=tuple(i for i in range(3) if i != f_axis))


def shap_ranking(booster, X_sample: np.ndarray, features: list[str]) -> list[tuple[str, float]]:
    import shap
    vals = shap.TreeExplainer(booster).shap_values(X_sample)
    imp = feature_importance_from_shap(vals, len(features))
    order = np.argsort(-imp)
    return [(features[i], float(imp[i])) for i in order]


def learn_rules(train_raw: pd.DataFrame, features: list[str], max_fpr: float = 0.01,
                min_tpr: float = 0.3) -> list[dict]:
    """One decision stump per attack class: the feature/threshold with the best
    TPR - FPR against benign windows, subject to FPR <= max_fpr."""
    benign = train_raw[train_raw["label"] == BENIGN]
    rules = []
    for cls in sorted(set(train_raw["label"]) - {BENIGN}):
        pos = train_raw[train_raw["label"] == cls]
        best = None
        for f in features:
            pv, bv = pos[f].to_numpy(), benign[f].to_numpy()
            for q in np.linspace(0.02, 0.98, 25):
                thr = float(np.quantile(pv, q))
                for op in (">", "<"):
                    tpr = float((pv > thr).mean() if op == ">" else (pv < thr).mean())
                    fpr = float((bv > thr).mean() if op == ">" else (bv < thr).mean())
                    if fpr <= max_fpr and tpr >= min_tpr:
                        score = tpr - fpr
                        if best is None or score > best[0]:
                            best = (score, f, op, thr, tpr, fpr)
        if best:
            _, f, op, thr, tpr, fpr = best
            fired = (pos[f] > thr).sum() if op == ">" else (pos[f] < thr).sum()
            fired_b = (benign[f] > thr).sum() if op == ">" else (benign[f] < thr).sum()
            rules.append({"label": cls, "feature": f, "op": op, "threshold": thr,
                          "tpr_train": round(tpr, 4), "fpr_train": round(fpr, 4),
                          "precision": round(float(fired / max(fired + fired_b, 1)), 4)})
    return rules


def _rss_kb() -> float:
    return psutil.Process().memory_info().rss / 1024


def benchmark_tier(model, pre: Preprocessor, test: pd.DataFrame, classes: list[str],
                   threshold: float, n_latency: int = 500, seed: int = 0) -> dict:
    X = pre.transform(test[model.features], model.features)
    y = test["label"].to_numpy()
    # batch predictions through the same gate -> class logic as the gateway
    if isinstance(model, BoosterModel):
        p_attack = model.binary.predict(X)
        cls_probs = np.asarray(model.multi.predict(X))
        cls_pred = np.array(classes)[cls_probs.argmax(axis=1)]
    else:
        p_attack = model.binary.predict_proba(X)[:, list(model.binary.classes_).index(1)]
        cls_pred = model.multi.predict(X).astype(str)
    gate = p_attack >= threshold
    pred = np.where(gate, np.where(cls_pred == BENIGN, "UNKNOWN_ATTACK", cls_pred), BENIGN)
    att_true = y != BENIGN
    tp, fn = int((gate & att_true).sum()), int((~gate & att_true).sum())
    fp, tn = int((gate & ~att_true).sum()), int((~gate & ~att_true).sum())
    # single-window latency via the runtime interface (what the gateway pays per window)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(X), size=min(n_latency, len(X)))
    times = []
    for i in idx:
        x = X[i:i + 1]
        t0 = time.perf_counter()
        if model.predict_binary(x) >= threshold:
            model.predict_class(x)
        times.append((time.perf_counter() - t0) * 1000)
    t0 = time.perf_counter()
    if isinstance(model, BoosterModel):
        model.binary.predict(X)
    else:
        model.binary.predict_proba(X)
    batch_s = time.perf_counter() - t0
    labels_sorted = [c for c in classes if c in set(y) | set(pred)]
    return {
        "features": len(model.features),
        "binary_accuracy": round((tp + tn) / len(y), 4),
        "detection_rate": round(tp / max(tp + fn, 1), 4),
        "false_alarm_rate": round(fp / max(fp + tn, 1), 4),
        "multiclass_accuracy": round(float((pred == y).mean()), 4),
        "macro_f1": round(float(f1_score(y, pred, labels=classes, average="macro", zero_division=0)), 4),
        "per_class_recall": {c: round(float((pred[y == c] == c).mean()), 4) for c in classes if (y == c).any()},
        "latency_ms_p50": round(float(np.percentile(times, 50)), 4),
        "latency_ms_p95": round(float(np.percentile(times, 95)), 4),
        "batch_rows_per_s": int(len(X) / max(batch_s, 1e-9)),
        "confusion": {"labels": labels_sorted,
                      "matrix": confusion_matrix(y, pred, labels=labels_sorted).tolist()},
    }


def benchmark_rules(rules: list[dict], test: pd.DataFrame) -> dict:
    fired = np.zeros(len(test), dtype=bool)
    for r in rules:
        v = test[r["feature"]].to_numpy()
        fired |= (v > r["threshold"]) if r["op"] == ">" else (v < r["threshold"])
    att = test["label"].to_numpy() != BENIGN
    tp, fn = int((fired & att).sum()), int((~fired & att).sum())
    fp, tn = int((fired & ~att).sum()), int((~fired & ~att).sum())
    return {"rules": len(rules), "detection_rate": round(tp / max(tp + fn, 1), 4),
            "false_alarm_rate": round(fp / max(fp + tn, 1), 4),
            "binary_accuracy": round((tp + tn) / len(test), 4)}


def train_model_set(df: pd.DataFrame, features: list[str], classes: list[str], out_dir: str | Path,
                    cfg: dict, dataset: str, synthetic: bool, seed: int = 42,
                    max_rows_per_class: int | None = None) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    df = df[df["label"].isin(classes)]
    df, clean_report = clean(df, features)
    if max_rows_per_class:
        df = (df.groupby("label", group_keys=False)
                .apply(lambda g: g.sample(min(len(g), max_rows_per_class), random_state=seed)))
    train_df, val_df, test_df = split(df, seed)
    log.info("split train=%d val=%d test=%d", len(train_df), len(val_df), len(test_df))
    pre = Preprocessor().fit(train_df[features])                     # train split only
    Xtr = pre.transform(train_df[features], features)
    Xva = pre.transform(val_df[features], features)
    Xr, yr, smote_report = resample_train(Xtr, train_df["label"].to_numpy(), seed)   # train only
    yr_bin = (yr != BENIGN).astype(int)
    yva_cls = val_df["label"].to_numpy()
    yva_bin = (yva_cls != BENIGN).astype(int)
    threshold = float(cfg["detector"]["attack_threshold"])
    envelopes = cfg["tiers"]

    # ---------------- FULL ----------------
    spec = dict(TIER_SPECS["FULL"])
    attempts = {}
    full_b, full_m = _fit_booster_tier(Xr, yr_bin, yr, Xva, yva_bin, yva_cls, classes, spec, seed)
    rng = np.random.default_rng(seed)
    sample = Xva[rng.choice(len(Xva), size=min(2000, len(Xva)), replace=False)]
    ranking = shap_ranking(full_m, sample, features)
    order = [f for f, _ in ranking]
    tier_features = {"FULL": list(features), "REDUCED": order[:TIER_SPECS["REDUCED"]["n_features"]],
                     "MINIMAL": order[:TIER_SPECS["MINIMAL"]["n_features"]]}
    bench: dict = {}
    models = {}
    for tier in ("FULL", "REDUCED", "MINIMAL"):
        spec = dict(TIER_SPECS[tier])
        feats = tier_features[tier]
        cols = [features.index(f) for f in feats]
        for attempt in range(1, 4):
            if tier == "FULL" and attempt == 1:
                b, m = full_b, full_m
            elif tier in ("FULL", "REDUCED"):
                b, m = _fit_booster_tier(Xr[:, cols], yr_bin, yr, Xva[:, cols], yva_bin, yva_cls,
                                         classes, spec, seed)
            else:
                b, m = _fit_tree_tier(Xr[:, cols], yr_bin, yr, spec, seed)
            kind = "booster" if tier != "MINIMAL" else "tree"
            model = (BoosterModel if kind == "booster" else TreeModel)(tier, feats, classes, b, m)
            path = out / f"{tier}.joblib"
            joblib.dump({"tier": tier, "kind": kind, "features": feats, "classes": classes,
                         "binary": b, "multiclass": m, "spec": spec}, path, compress=3)
            size_kb = path.stat().st_size / 1024
            r = benchmark_tier(model, pre, test_df, classes, threshold, seed=seed)
            r["size_kb"] = round(size_kb, 1)
            r["spec"] = spec
            env = envelopes[tier]
            ok = r["latency_ms_p95"] <= env["max_p95_ms"] and size_kb <= env["max_size_kb"]
            r["envelope"] = {**env, "met": bool(ok), "attempt": attempt}
            log.info("%s attempt %d: p95=%.3f ms size=%.0f KB met=%s", tier, attempt,
                     r["latency_ms_p95"], size_kb, ok)
            if ok or attempt == 3:
                break
            # prune and retry (design Fig. 4: "prune / reduce depth / fewer features")
            if kind == "booster":
                spec["n_estimators"] = max(20, spec["n_estimators"] // 2)
                spec["num_leaves"] = max(7, spec["num_leaves"] // 2)
            else:
                spec["max_depth"] = max(2, spec["max_depth"] - 1)
        attempts[tier] = r["envelope"]["attempt"]
        bench[tier] = r
        models[tier] = model
    # RAM cost of loading each bundle (approximate: RSS delta in this process)
    for tier in ("FULL", "REDUCED", "MINIMAL"):
        before = _rss_kb()
        _ = joblib.load(out / f"{tier}.joblib")
        bench[tier]["load_rss_delta_kb"] = round(max(_rss_kb() - before, 0.0), 1)
        del _
    # ---------------- FAILSAFE rules ----------------
    rules = learn_rules(train_df, tier_features["REDUCED"])
    bench["FAILSAFE_rules"] = benchmark_rules(rules, test_df)
    # ---------------- save ----------------
    joblib.dump(pre, out / "preprocessor.joblib")
    (out / "rules.json").write_text(json.dumps(rules, indent=2))
    (out / "feature_ranking.json").write_text(json.dumps(
        [{"feature": f, "mean_abs_shap": round(v, 6)} for f, v in ranking], indent=2))
    (out / "benchmark.json").write_text(json.dumps(bench, indent=2))
    keep = features + ["label", "subclass"]
    test_df[keep].to_pickle(out / "test_records.pkl")
    meta = {"dataset": dataset, "synthetic": synthetic, "seed": seed, "classes": classes,
            "features": features, "tier_features": tier_features, "split": {
                "train": len(train_df), "val": len(val_df), "test": len(test_df)},
            "class_counts_test": test_df["label"].value_counts().to_dict(),
            "clean": clean_report, "smote": smote_report, "envelope_attempts": attempts,
            "attack_threshold": threshold, "trained_s": round(time.time() - t_start, 1),
            "git_rev": _git_rev(), "python": platform.python_version(),
            "lightgbm": lgb.__version__, "machine": platform.machine()}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    return {"meta": meta, "benchmark": bench, "rules": rules}
