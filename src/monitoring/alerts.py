

import logging
from collections import deque

log = logging.getLogger(__name__)


class AlertRateMonitor:

    def __init__(self,
                 baseline_rate: float = 0.05,
                 window_size: int = 1000,
                 spike_multiplier: float = 3.0):
        """
        baseline_rate     — expected fraction of alerts (from validation set)
        window_size       — number of recent predictions to track
        spike_multiplier  — trigger warning when rate exceeds
                            baseline_rate * spike_multiplier
        """
        self.baseline_rate    = baseline_rate
        self.window_size      = window_size
        self.spike_multiplier = spike_multiplier
        self._window: deque   = deque(maxlen=window_size)

    def add(self, is_alert: bool) -> None:
        """Record one prediction outcome (True = alert, False = benign)."""
        self._window.append(int(is_alert))

    def current_rate(self) -> float:
        """Return the alert rate in the current window (0.0 – 1.0)."""
        if not self._window:
            return 0.0
        return sum(self._window) / len(self._window)

    def check(self) -> str | None:
        if len(self._window) < 100:
            return None

        rate      = self.current_rate()
        threshold = self.baseline_rate * self.spike_multiplier

        if rate > threshold:
            return (
                f"Alert rate {rate:.1%} exceeds "
                f"{self.spike_multiplier}× baseline "
                f"({self.baseline_rate:.1%}). "
                "Check for active attack or model drift."
            )
        return None

    def summary(self) -> dict:
        return {
            "current_rate":    round(self.current_rate(), 4),
            "baseline_rate":   self.baseline_rate,
            "threshold":       round(self.baseline_rate * self.spike_multiplier, 4),
            "window_filled":   len(self._window),
            "window_capacity": self.window_size,
        }