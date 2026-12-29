"""In-memory counters for the model fallback chain.

These let operators measure how often the routed model fails and how often a
configured fallback rescues the request, via ``GET /stats``. Counters live in
process memory and reset on restart.
"""

from __future__ import annotations

import threading
import time
from collections import Counter
from typing import Dict, List


class FallbackStats:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.started_at = time.time()
        self.requests = 0
        self.served_by_primary = 0
        self.served_by_fallback = 0
        self.failed_all = 0
        self.attempts: Counter = Counter()
        self.failures: Counter = Counter()
        self.served: Counter = Counter()
        self.rescues: Counter = Counter()  # "primary -> fallback"

    def record(self, chain: List[str], failed: List[str], served_by: str | None) -> None:
        """Record one request: the chain tried, the models that failed, and the
        model that served it (None if every candidate failed)."""
        with self._lock:
            self.requests += 1
            for model in failed:
                self.attempts[model] += 1
                self.failures[model] += 1
            if served_by is None:
                self.failed_all += 1
                return
            self.attempts[served_by] += 1
            self.served[served_by] += 1
            if served_by == chain[0]:
                self.served_by_primary += 1
            else:
                self.served_by_fallback += 1
                self.rescues[f"{chain[0]} -> {served_by}"] += 1

    def snapshot(self) -> Dict:
        with self._lock:
            primary_failed = self.served_by_fallback + self.failed_all
            return {
                "uptime_seconds": round(time.time() - self.started_at, 1),
                "requests": self.requests,
                "served_by_primary": self.served_by_primary,
                "served_by_fallback": self.served_by_fallback,
                "failed_all_candidates": self.failed_all,
                # Of the requests whose routed model failed, the share a fallback saved.
                "fallback_rescue_rate": (
                    round(self.served_by_fallback / primary_failed, 4) if primary_failed else None
                ),
                "models": {
                    m: {
                        "attempts": self.attempts[m],
                        "failures": self.failures[m],
                        "served": self.served[m],
                        "failure_rate": round(self.failures[m] / self.attempts[m], 4),
                    }
                    for m in sorted(self.attempts)
                },
                "rescues": dict(self.rescues.most_common()),
            }
