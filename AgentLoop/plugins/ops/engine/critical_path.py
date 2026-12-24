"""Estimate exposed time from measured consumer waits, not kernel totals."""
import math

from serial_acceptance import require


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


def union_length(intervals, duration):
    end = total = 0
    for start, stop in sorted(intervals):
        require(number(start) and number(stop) and 0 <= start < stop <= duration,
                "interval outside observation window")
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def exposure(signal):
    if "waits" not in signal:
        return None  # Do not turn a missing dependency trace into zero or 100%.
    duration = signal["duration_us"]
    require(number(duration) and duration > 0, "invalid critical window")
    waits, hidden = signal["waits"], signal.get("hidden", [])
    require(isinstance(waits, list) and isinstance(hidden, list), "expected interval lists")
    exposed = union_length(waits + hidden, duration) - union_length(hidden, duration)
    return max(0, min(1, exposed / duration))


def estimate(share, speedup):
    if share is None or speedup is None:
        return None
    require(number(speedup) and speedup > 1, "expected local speedup > 1")
    return 1 / (1 - share + share / speedup) - 1
