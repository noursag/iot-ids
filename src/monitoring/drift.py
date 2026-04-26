import json
import pathlib
import logging
from collections import deque
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, chisquare

log = logging.getLogger(__name__)


class DriftMonitor:

    def __init__(self, stats_path: pathlib.Path,
                 window_size: int = 500,
                 ks_alpha: float = 0.05,
                 chi2_alpha: float = 0.05):
        self.window_size  = window_size
        self.ks_alpha     = ks_alpha
        self.chi2_alpha   = chi2_alpha
        self.latest_result: dict | None = None
        self._window: deque = deque(maxlen=window_size)

        if not pathlib.Path(stats_path).exists():
            log.warning("train_stats.json not found — drift detection disabled")
            self._ref_stats = None
            return

        with open(stats_path) as f:
            self._ref_stats = json.load(f)

        self._feature_cols = self._ref_stats["feature_cols"]
        self._ref_medians   = np.array(self._ref_stats["medians"])
        self._ref_iqrs      = np.array(self._ref_stats["iqrs"])
        # Reconstruct approximate reference distribution from stored stats
        # (we use medians ± IQR as a proxy; for production, store raw reference
        # quantiles or keep a small reference sample)
        self._ref_class_dist = self._ref_stats["class_distribution"]


    def add(self, X_row: pd.DataFrame) -> None:
     if self._ref_stats is None:
        return

     # Always enforce correct structure
     if not isinstance(X_row, pd.DataFrame):
        X_row = pd.DataFrame([X_row], columns=self._feature_cols)

     # Ensure correct column order
     X_row = X_row[self._feature_cols]

     row = X_row.values.flatten()
     self._window.append(row)
     

    def check(self) -> str | None:
        if self._ref_stats is None or len(self._window) < self.window_size:
            return None

        window_arr = np.array(self._window)
        warnings   = []

        # ── Feature drift (KS test per column) ──────────────────────────
        # We compare each column's current window against a synthetic
        # reference sample built from the stored median / IQR statistics.
        drifted_features = []
        for i, col in enumerate(self._feature_cols):
            current_col = window_arr[:, i]
            ref_col     = self._ref_medians[i] + self._ref_iqrs[i] * np.random.randn(
                self.window_size * 2
            )  # synthetic reference — replace with stored sample in production
            _, pval = ks_2samp(ref_col, current_col)
            if pval < self.ks_alpha:
                drifted_features.append(col)

        if drifted_features:
            msg = f"{len(drifted_features)} features drifted: {drifted_features[:5]}"
            warnings.append(msg)

        self.latest_result = {
            "window_size":       self.window_size,
            "drifted_features":  drifted_features,
            "feature_drift":     len(drifted_features) > 0,
        }

        return " | ".join(warnings) if warnings else None

    def check_prediction_drift(self, recent_predictions: list[str]) -> dict:
        if not recent_predictions or not self._ref_stats:
            return {"drifted": False, "p_value": None}

        current_counts = pd.Series(recent_predictions).value_counts()
        all_classes    = list(self._ref_class_dist.keys())

        current_freq = np.array([current_counts.get(c, 0) for c in all_classes],
                                dtype=float)
        ref_freq     = np.array([self._ref_class_dist.get(c, 1e-9)
                                  for c in all_classes], dtype=float)

        # Normalise reference to sum to 1 then scale to current total
        ref_freq = ref_freq / ref_freq.sum() * current_freq.sum()

        # Avoid zero cells — chi-squared is undefined for them
        mask = ref_freq > 0
        stat, pval = chisquare(current_freq[mask], ref_freq[mask])

        result = {
            "chi2_stat":   round(float(stat), 4),
            "p_value":     round(float(pval), 6),
            "drifted":     pval < self.chi2_alpha,
            "current_mix": current_counts.to_dict(),
        }

        if result["drifted"]:
            log.warning("PREDICTION DRIFT: chi2=%.2f  p=%.4f", stat, pval)

        return result