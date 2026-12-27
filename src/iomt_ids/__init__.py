"""Resource-aware intrusion detection for IoMT fog nodes.

Modules M1-M8 follow the Week-3 detailed design:

    M1 m1_ingest     traffic ingestion and flow builder
    M2 m2_fastpath   inline fast-path guard (never waits on ML)
    M3 m3_features   feature extractor for the active tier
    M4 m4_detector   tiered detector (FULL / REDUCED / MINIMAL / FAILSAFE)
    M5 m5_monitor    resource monitor and tier selector (hysteresis + dwell)
    M6 m6_response   sustained-evidence response, patient-critical guard
    M7 m7_explainer  SHAP explanations computed off the fast path
    M8 m8_metrics    metrics and evaluation logger (SQLite + JSON)
"""

__version__ = "0.7.0"
