"""M4 - Tiered detector (FR3, FR4, FR8).

Design Fig. 14 (DFD level 2):
  4.1 check the latency budget  -> over budget: 4.5 rule-based minimal check (FAILSAFE path)
  4.2 load the model for the active tier
  4.3 binary gate (benign vs attack)
  4.4 multiclass classification, only for flagged windows
  4.6 build one detection record per window
"""
from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np

from .labels import BENIGN, UNKNOWN_ATTACK

TIERS = ["FULL", "REDUCED", "MINIMAL"]
FAILSAFE = "FAILSAFE"
ALL_STATES = TIERS + [FAILSAFE]


class ModelLoadError(RuntimeError):
    """A tier model is missing or unreadable."""


# ---------------------------------------------------------------------------------------
class DetectorModel(ABC):
    """Common interface so tiers can be swapped at run time (design Fig. 6)."""

    def __init__(self, tier: str, features: list[str], classes: list[str]):
        self.tier, self.features, self.classes = tier, list(features), list(classes)

    @abstractmethod
    def predict_binary(self, x: np.ndarray) -> float:
        """Probability that the window is an attack."""

    @abstractmethod
    def predict_class(self, x: np.ndarray) -> tuple[str, np.ndarray]:
        """(attack class, class probabilities)."""


class BoosterModel(DetectorModel):
    """LightGBM boosters (FULL / REDUCED). Raw Booster.predict avoids sklearn overhead."""

    def __init__(self, tier, features, classes, binary_booster, multi_booster):
        super().__init__(tier, features, classes)
        self.binary, self.multi = binary_booster, multi_booster

    def predict_binary(self, x):
        return float(self.binary.predict(x)[0])

    def predict_class(self, x):
        probs = np.asarray(self.multi.predict(x))[0]
        return self.classes[int(np.argmax(probs))], probs


class _FastTree:
    """Single-row inference by walking a fitted sklearn tree's arrays (BUG-02).

    sklearn's predict_proba re-validates its input on every call, which costs more
    than a depth-6 tree itself; this walk does at most ``max_depth`` comparisons.
    """

    __slots__ = ("left", "right", "feature", "threshold", "proba", "classes")

    def __init__(self, est):
        t = est.tree_
        self.left, self.right = t.children_left, t.children_right
        self.feature, self.threshold = t.feature, t.threshold
        v = t.value[:, 0, :]
        self.proba = v / np.maximum(v.sum(axis=1, keepdims=True), 1e-12)
        self.classes = est.classes_

    def predict_row(self, row: np.ndarray) -> np.ndarray:
        node = 0
        left, right, feat, thr = self.left, self.right, self.feature, self.threshold
        while left[node] != -1:
            node = left[node] if row[feat[node]] <= thr[node] else right[node]
        return self.proba[node]


class TreeModel(DetectorModel):
    """Shallow decision trees (MINIMAL)."""

    def __init__(self, tier, features, classes, binary_tree, multi_tree):
        super().__init__(tier, features, classes)
        self.binary, self.multi = binary_tree, multi_tree
        self._fb, self._fm = _FastTree(binary_tree), _FastTree(multi_tree)
        self._attack_col = list(binary_tree.classes_).index(1)

    def predict_binary(self, x):
        return float(self._fb.predict_row(np.asarray(x)[0])[self._attack_col])

    def predict_class(self, x):
        probs = self._fm.predict_row(np.asarray(x)[0])
        return str(self._fm.classes[int(np.argmax(probs))]), probs


class RuleSet:
    """Threshold rules (one decision stump per attack class) used by MINIMAL/FAILSAFE.

    Each rule: {"feature", "op" (">" or "<"), "threshold", "label", "precision"}.
    Rules are checked in descending precision; the first that fires labels the window.
    """

    def __init__(self, rules: list[dict], columns: list[str]):
        self.rules = sorted(rules, key=lambda r: -r.get("precision", 0))
        pos = {c: i for i, c in enumerate(columns)}
        self._compiled = [(pos[r["feature"]], r["op"], float(r["threshold"]), r["label"])
                          for r in self.rules if r["feature"] in pos]

    def check(self, raw_row: np.ndarray) -> tuple[bool, str, str]:
        for i, op, thr, label in self._compiled:
            v = raw_row[i]
            if (op == ">" and v > thr) or (op == "<" and v < thr):
                return True, label, f"{self.rules_text(i, op, thr)}"
        return False, BENIGN, "no rule fired"

    def rules_text(self, i, op, thr):
        for r in self.rules:
            if r["op"] == op and float(r["threshold"]) == thr:
                return f"{r['feature']} {op} {thr:.4g}"
        return f"feature#{i} {op} {thr:.4g}"


# ---------------------------------------------------------------------------------------
@dataclass(slots=True)
class Detection:
    record_id: int
    src: str
    true_label: str
    pred_label: str
    score: float
    tier: str
    path: str               # "ml" or "rules"
    inference_ms: float
    lag_ms: float           # window closed -> detection record built (includes queueing)
    deadline_met: bool
    critical: bool = False
    t_done: float = 0.0
    note: str = ""

    def to_dict(self):
        return asdict(self)


def load_model_set(models_dir: str | Path) -> dict:
    """Load every artefact of one model set (e.g. models/ciciomt)."""
    d = Path(models_dir)
    if not (d / "metadata.json").exists():
        raise ModelLoadError(f"No trained model set in {d}. Run `iomt-ids train` first.")
    try:
        meta = json.loads((d / "metadata.json").read_text())
        pre = joblib.load(d / "preprocessor.joblib")
        rules = json.loads((d / "rules.json").read_text())
        models: dict[str, DetectorModel] = {}
        for tier in TIERS:
            b = joblib.load(d / f"{tier}.joblib")
            cls = BoosterModel if b["kind"] == "booster" else TreeModel
            models[tier] = cls(tier, b["features"], b["classes"], b["binary"], b["multiclass"])
    except FileNotFoundError as exc:
        raise ModelLoadError(f"Model set incomplete in {d}: {exc.filename}") from exc
    return {"meta": meta, "preprocessor": pre, "rules": rules, "models": models}


class TieredDetector:
    def __init__(self, models: dict[str, DetectorModel], rules: RuleSet, extractor,
                 budget_ms: float = 100.0, attack_threshold: float = 0.5, clock=time.perf_counter,
                 enforce_budget: bool = True):
        missing = [t for t in TIERS if t not in models]
        if missing:
            raise ModelLoadError(f"Missing tiers: {missing}")
        self.models, self.rules, self.extractor = models, rules, extractor
        self.budget_ms, self.threshold, self.clock = budget_ms, attack_threshold, clock
        self.enforce_budget = enforce_budget   # False = baseline: always ML, but misses still MEASURED
        self.healthy = True

    def warm_up(self, n: int = 20) -> None:
        """Run a few predictions per tier so first-call costs are paid before traffic (BUG-04)."""
        for model in self.models.values():
            x = self.extractor.extract(0, model.features)
            for _ in range(n):
                model.predict_binary(x)
                model.predict_class(x)

    def health_check(self) -> bool:
        """Probe every tier with record 0; any exception marks the detector unhealthy."""
        try:
            for model in self.models.values():
                x = self.extractor.extract(0, model.features)
                model.predict_binary(x)
            self.healthy = True
        except Exception:  # noqa: BLE001 - any failure means unhealthy
            self.healthy = False
        return self.healthy

    def _rules(self, window, tier, t0, note) -> Detection:
        fired, label, why = self.rules.check(self.extractor.raw(window.record_id))
        t1 = self.clock()
        lag = (t1 - window.t_complete) * 1000
        return Detection(window.record_id, window.src, window.label,
                         label if fired else BENIGN, 1.0 if fired else 0.0, tier, "rules",
                         (t1 - t0) * 1000, lag, lag <= self.budget_ms, window.critical, t1,
                         f"{note}; {why}")

    def detect(self, window, tier: str) -> Detection:
        t0 = self.clock()
        waited_ms = (t0 - window.t_complete) * 1000
        # 4.1 latency budget check
        if tier == FAILSAFE or not self.healthy:
            return self._rules(window, FAILSAFE, t0, "failsafe state")
        if self.enforce_budget and waited_ms > self.budget_ms:
            d = self._rules(window, tier, t0, f"budget exhausted before ML ({waited_ms:.1f} ms)")
            d.deadline_met = False
            return d
        model = self.models[tier]                                    # 4.2
        x = self.extractor.extract(window.record_id, model.features)
        score = model.predict_binary(x)                              # 4.3
        if score >= self.threshold:
            label, _ = model.predict_class(x)                        # 4.4
            if label == BENIGN:      # multiclass disagrees with gate: keep it an attack
                label = UNKNOWN_ATTACK
        else:
            label = BENIGN
        t1 = self.clock()
        lag = (t1 - window.t_complete) * 1000
        return Detection(window.record_id, window.src, window.label, label, score, tier, "ml",
                         (t1 - t0) * 1000, lag, lag <= self.budget_ms, window.critical, t1)  # 4.6
