"""M7 - Explainer (FR10).

Computes SHAP top-k features for each alert in a background thread, so
explanations never add to detection lag. Rate-limited (max_per_second) so a
flood of alerts cannot overload the node; skipped alerts are counted.
"""
from __future__ import annotations

import logging
import queue
import threading
import time

import numpy as np

log = logging.getLogger(__name__)


def shap_row_for_class(values, class_index: int, n_features: int) -> np.ndarray:
    """SHAP contributions of one row toward one class, for any SHAP layout (BUG-01)."""
    if isinstance(values, list):
        return np.asarray(values[class_index])[0]
    arr = np.asarray(values)
    if arr.ndim == 2:                                    # (rows, features): binary model
        return arr[0]
    if arr.shape[1] == n_features:                      # (rows, features, classes)
        return arr[0, :, class_index]
    return arr[class_index, 0, :]                       # (classes, rows, features)


class Explainer:
    def __init__(self, models: dict, extractor, top_k: int = 5, max_per_second: float = 5.0,
                 enabled: bool = True):
        self.models, self.extractor = models, extractor
        self.top_k, self.max_per_second, self.enabled = top_k, max_per_second, enabled
        self._explainers: dict[str, object] = {}
        self._q: queue.Queue = queue.Queue(maxsize=1000)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._tokens, self._last = max_per_second, time.monotonic()
        self.done = 0
        self.skipped = 0

    def _explainer_for(self, tier: str):
        exp = self._explainers.get(tier)
        if exp is None:
            import shap  # heavy import, done lazily in the worker thread
            model = self.models[tier]
            exp = shap.TreeExplainer(model.multi)
            self._explainers[tier] = exp
        return exp

    def explain_now(self, record_id: int, tier: str, attack_class: str) -> list[dict]:
        """Synchronous SHAP explanation (used by the worker and by the CLI)."""
        if tier not in self.models:
            return [{"feature": "rule-based decision", "shap": None}]
        model = self.models[tier]
        x = self.extractor.extract(record_id, model.features)
        values = self._explainer_for(tier).shap_values(x)
        classes = [str(c) for c in model.classes]
        ci = classes.index(attack_class) if attack_class in classes else 0
        contrib = shap_row_for_class(values, ci, len(model.features))
        raw = self.extractor.raw(record_id)
        order = np.argsort(-np.abs(contrib))[: self.top_k]
        pos = {c: i for i, c in enumerate(self.extractor.columns)}
        return [{"feature": model.features[i], "shap": round(float(contrib[i]), 4),
                 "value": round(float(raw[pos[model.features[i]]]), 4)} for i in order]

    # ---- async path -------------------------------------------------------------------
    def submit(self, alert, record_id: int) -> bool:
        if not self.enabled:
            return False
        now = time.monotonic()
        self._tokens = min(self.max_per_second, self._tokens + (now - self._last) * self.max_per_second)
        self._last = now
        if self._tokens < 1:
            self.skipped += 1
            return False
        self._tokens -= 1
        try:
            self._q.put_nowait((alert, record_id))
            return True
        except queue.Full:
            self.skipped += 1
            return False

    def _loop(self):
        while not self._stop.is_set():
            try:
                alert, rid = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            t0 = time.perf_counter()
            try:
                if alert.path == "rules":
                    alert.top_features = [{"feature": "rule-based decision", "shap": None}]
                else:
                    alert.top_features = self.explain_now(rid, alert.tier, alert.attack_class)
                alert.explanation_ms = round((time.perf_counter() - t0) * 1000, 2)
                self.done += 1
            except Exception as exc:  # noqa: BLE001 - an explanation must never crash the node
                log.warning("explanation failed for alert %s: %s", alert.alert_id, exc)

    def warm_up(self) -> float:
        """Import SHAP and build every tier's explainer BEFORE traffic starts (BUG-04).

        Doing this lazily on the first alert held the GIL for ~2 s and stalled the
        detection thread, pushing p95 lag over budget and forcing FAILSAFE.
        """
        if not self.enabled:
            return 0.0
        t0 = time.perf_counter()
        for tier in self.models:
            self._explainer_for(tier)
        return (time.perf_counter() - t0) * 1000

    def start(self):
        if self.enabled:
            self._thread = threading.Thread(target=self._loop, name="M7-explainer", daemon=True)
            self._thread.start()

    def stop(self, drain_s: float = 3.0):
        end = time.monotonic() + drain_s
        while not self._q.empty() and time.monotonic() < end:
            time.sleep(0.05)
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
