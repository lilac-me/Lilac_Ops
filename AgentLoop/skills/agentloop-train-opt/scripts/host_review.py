"""Host evidence for the memory, dispatch and communication reviews."""
import math


COUNTERS = ("allocations", "reuses", "evictions", "drops")


def pool_index(rows):
    pools = {}
    for row in rows:
        if (not isinstance(row.get("pool"), str) or not row["pool"].strip()
                or any(type(row.get(k)) is not int or row[k] < 0
                       for k in ("rank", "start_step", "end_step", *COUNTERS))
                or not 1 <= row["start_step"] <= row["end_step"]):
            raise ValueError("invalid Host pool name, coverage or counter")
        key = (row["rank"], row["pool"], row["start_step"], row["end_step"])
        if key in pools:
            raise ValueError("duplicate Host pool window")
        pools[key] = row
    return pools


def memory_evidence(scan):
    evidence = dict(check="peak reserved, driver samples, offload and prefetch across ranks")
    host = scan.get("host_memory")
    if host:
        for row in host.values():
            if (not all(math.isfinite(row[k]) and row[k] >= 0 for k in ("union_ms", "free_overlap_ms"))
                    or row["free_overlap_ms"] > row["union_ms"]):
                raise ValueError("invalid Host/Free intersection")
        evidence["host_memory"] = host
    pools = scan.get("host_pools")
    if pools:
        pool_index(pools)
        evidence["host_pools"] = pools
    return evidence


def host_checks(memory):
    """Times are intersections. Pool turnover is count-only and has no duration."""
    checks = []
    host = memory.get("host_memory", {})
    for key, skill, check in (
        ("allocation_or_fill", "memory", "trace dynamic shapes, pinned pool reuse, eviction and Host limits"),
        ("optimizer", "free", "compare state bytes, copy events, rank skew and the next collective"),
    ):
        ms = host.get(key, {}).get("free_overlap_ms")
        if ms:
            checks.append(dict(skill="agentloop-train-" + skill, kind=key + "_free",
                               observed_ms=ms, source="memory.host_memory." + key, check=check))
    for i, pool in enumerate(memory.get("host_pools", [])):
        if pool["evictions"] or pool["drops"] or pool["allocations"]:
            checks.append(dict(skill="agentloop-train-memory", kind="pool_turnover", observed_ms=0,
                               source=f"memory.host_pools[{i}]", count_only=True,
                               check="separate warmup from steady misses, replay observed shape and byte demand"))
    return checks


def host_review(a, b, delta, matched):
    result = dict(matched_window=matched, overlap_delta_ms={}, pool_changes=[])
    if not matched:
        return result
    if delta["exposed_ms"] < 0 and delta["free_ms"] > 0:
        result["check_wait_shift"] = True
        result["skills"] = ["agentloop-train-communication", "agentloop-train-free", "agentloop-train-memory"]
    left, right = (d.get("host_memory", {}) for d in (a, b))
    for k in sorted(left.keys() & right.keys()):
        result["overlap_delta_ms"][k] = right[k]["free_overlap_ms"] - left[k]["free_overlap_ms"]
    first, last = (pool_index(d.get("host_pools", [])) for d in (a, b))
    for key in sorted(first.keys() | last.keys()):
        rank, pool, start, end = key
        diff = None
        if key in first and key in last:
            diff = {k: last[key][k] - first[key][k] for k in COUNTERS}
        result["pool_changes"].append(dict(rank=rank, pool=pool, start_step=start, end_step=end, delta=diff))
    return result
