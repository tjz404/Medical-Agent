"""Metrics collection for agent monitoring."""

import threading
import time
from collections import defaultdict
from typing import Dict, List


class MetricsCollector:
    """Lightweight metrics collector for agent performance tracking."""

    def __init__(self):
        self._lock = threading.Lock()
        # agent_name -> {count, total_time, failures}
        self._metrics: Dict[str, Dict] = defaultdict(lambda: {
            "call_count": 0,
            "total_time_ms": 0.0,
            "failure_count": 0,
            "min_time_ms": float('inf'),
            "max_time_ms": 0.0,
        })
        self._recent_calls: List[Dict] = []  # Last 100 calls
        self._max_recent = 100

    def record_call(self, agent_name: str, duration_ms: float, success: bool = True):
        """Record a single agent call."""
        with self._lock:
            m = self._metrics[agent_name]
            m["call_count"] += 1
            m["total_time_ms"] += duration_ms
            if not success:
                m["failure_count"] += 1
            m["min_time_ms"] = min(m["min_time_ms"], duration_ms)
            m["max_time_ms"] = max(m["max_time_ms"], duration_ms)

            # Track recent calls
            self._recent_calls.append({
                "agent": agent_name,
                "duration_ms": duration_ms,
                "success": success,
                "timestamp": time.time(),
            })
            if len(self._recent_calls) > self._max_recent:
                self._recent_calls.pop(0)

    def get_metrics(self) -> Dict:
        """Get all collected metrics."""
        with self._lock:
            result = {}
            for agent, data in self._metrics.items():
                count = data["call_count"]
                avg_time = data["total_time_ms"] / count if count > 0 else 0
                failure_rate = data["failure_count"] / count if count > 0 else 0

                result[agent] = {
                    "call_count": count,
                    "avg_response_time_ms": round(avg_time, 2),
                    "min_response_time_ms": round(data["min_time_ms"], 2) if data["min_time_ms"] != float('inf') else 0,
                    "max_response_time_ms": round(data["max_time_ms"], 2),
                    "failure_count": data["failure_count"],
                    "failure_rate": round(failure_rate, 4),
                }
            return result

    def get_recent_calls(self, limit: int = 10) -> List[Dict]:
        """Get recent agent calls."""
        with self._lock:
            return self._recent_calls[-limit:]

    def reset(self):
        """Reset all metrics (useful for testing)."""
        with self._lock:
            self._metrics.clear()
            self._recent_calls.clear()


# Global instance
_metrics = MetricsCollector()


def record_agent_call(agent_name: str, duration_ms: float, success: bool = True):
    """Record an agent call to global metrics."""
    _metrics.record_call(agent_name, duration_ms, success)


def get_metrics() -> Dict:
    """Get all metrics from global collector."""
    return _metrics.get_metrics()


def get_recent_calls(limit: int = 10) -> List[Dict]:
    """Get recent calls from global collector."""
    return _metrics.get_recent_calls(limit)


def reset_metrics():
    """Reset global metrics."""
    _metrics.reset()
