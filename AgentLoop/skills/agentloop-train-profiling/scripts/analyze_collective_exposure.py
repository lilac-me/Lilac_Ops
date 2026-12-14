#!/usr/bin/env python3
"""Report one-rank CANN device gaps and collective overlap with compute."""
import argparse
import bisect
import collections
import csv
import json
import pathlib
import sqlite3
import sys

from native_host_attribution import host_attribution, summarize_hosts


def gap_bucket(length):
    if length < 100_000:
        return "<0.1 ms"
    if length < 1_000_000:
        return "0.1–1 ms"
    return "1–10 ms" if length < 10_000_000 else ">=10 ms"


def native_window(db, steps):
    """Keep DB evidence independent of the adjacent CSV, which can be stale."""
    labels = ("Computing", "Communication", "Communication(Not Overlapped)", "Free")
    totals = dict(db.execute("""SELECT type, SUM(endNs-startNs) FROM OVERLAP_ANALYSIS
                                GROUP BY type"""))
    ids = {r[1] for r in db.execute("PRAGMA table_info(RANK_DEVICE_MAP)")}
    mapping = []
    if {"rankId", "deviceId"} <= ids:
        mapping = db.execute("SELECT DISTINCT rankId,deviceId FROM RANK_DEVICE_MAP LIMIT 2").fetchall()
    rank, device = mapping[0] if len(mapping) == 1 else (None, None)
    bounds = db.execute("""SELECT MIN(t.startNs), MAX(t.endNs) FROM TASK t
                           JOIN COMPUTE_TASK_INFO c ON c.globalTaskId=t.globalTaskId
                           WHERE t.endNs>t.startNs""").fetchone()
    contained = (len(steps) == 1 and bounds[0] is not None
                 and steps[0][1] <= bounds[0] <= bounds[1] <= steps[0][2])
    return dict(rank=rank, device=device, compute_in_step=contained,
                totals_us={key: totals.get(i, 0)/1000 for i, key in enumerate(labels)})


def analyze(db, bin_ms=2000):
    compute = list(db.execute(
        "SELECT startNs, endNs FROM OVERLAP_ANALYSIS WHERE type=0 ORDER BY startNs"
    ))
    ends = [end for _, end in compute]
    groups = collections.defaultdict(lambda: [0, 0, 0])
    connections = collections.defaultdict(list)
    for name, group, ranks, count, dtype, start, end, conn in db.execute("""
        SELECT n.value, g.value, o.rankSize, o.count, d.name, o.startNs, o.endNs, o.connectionId
        FROM COMMUNICATION_OP o
        JOIN STRING_IDS n ON n.id=o.opName
        JOIN STRING_IDS g ON g.id=o.groupName
        LEFT JOIN ENUM_HCCL_DATA_TYPE d ON d.id=o.dataType
        ORDER BY o.startNs, o.connectionId
    """):
        overlap = 0
        i = bisect.bisect_right(ends, start)
        while i < len(compute) and compute[i][0] < end:
            overlap += min(compute[i][1], end) - max(compute[i][0], start)
            i += 1
        key = name.split("__", 1)[0], group, ranks, count, dtype
        stats = groups[key]
        connections[key].append(conn)
        stats[0] += 1
        stats[1] += end - start
        stats[2] += end - start - overlap
    gaps = collections.defaultdict(lambda: [0, 0])
    steps = list(db.execute("SELECT id, startNs, endNs FROM STEP_TIME ORDER BY startNs"))
    free_intervals = list(db.execute(
        "SELECT startNs, endNs FROM OVERLAP_ANALYSIS WHERE type=3 ORDER BY startNs"
    ))
    for start, end in free_intervals:
        length = end - start
        label = gap_bucket(length)
        gaps[label][0] += 1
        gaps[label][1] += length
    launches, tails = gap_launch(db, free_intervals)
    hosts = host_attribution(db, (conn for group in connections.values() for conn in group))
    return {
        "native_window": native_window(db, steps),
        "steps": [dict(id=i, wall_ms=(end-start)/1e6) for i, start, end in steps],
        "free_buckets": {name: dict(calls=n, ms=ns/1e6) for name, (n, ns) in gaps.items()},
        "free_by_step_position": free_by_step(steps, free_intervals, bin_ms * 1_000_000),
        "medium_gap_next_launch": launches.get("0.1–1 ms", {}),
        "gap_next_launch": launches,
        "long_gap_context": tails,
        "collectives": [
            dict(op=op, group=group, ranks=ranks, elements=count, dtype=dtype,
                 calls=n, event_ms=ns/1e6, event_ms_without_compute=exposed/1e6,
                 hosts=summarize_hosts(connections[op, group, ranks, count, dtype], hosts))
            for (op, group, ranks, count, dtype), (n, ns, exposed) in
            sorted(groups.items(), key=lambda item: item[1][2], reverse=True)
        ],
    }


def free_by_step(steps, intervals, bin_ns):
    ends = [end for _, end in intervals]
    result = []
    for step, start, end in steps:
        for lower in range(start, end, bin_ns):
            upper = min(lower + bin_ns, end)
            index = bisect.bisect_right(ends, lower)
            free_ns = 0
            while index < len(intervals) and intervals[index][0] < upper:
                a, b = intervals[index]
                free_ns += min(b, upper) - max(a, lower)
                index += 1
            result.append(dict(step=step, start_ms=(lower-start)/1e6,
                               end_ms=(upper-start)/1e6, free_ms=free_ns/1e6))
    return result


def gap_launch(db, free_intervals):
    """Observe the API start of the next device task. This does not prove causality."""
    endpoints = {end for _, end in free_intervals}
    launches = collections.defaultdict(set)
    for start, conn, launch, name in db.execute("""
        SELECT t.startNs, t.connectionId, a.startNs, n.value FROM TASK t
        LEFT JOIN COMPUTE_TASK_INFO c ON c.globalTaskId=t.globalTaskId
        LEFT JOIN STRING_IDS n ON n.id=c.name
        LEFT JOIN CANN_API a ON a.connectionId=t.connectionId
        WHERE t.endNs > t.startNs AND
              (c.globalTaskId IS NOT NULL OR t.connectionId IN (SELECT connectionId FROM COMMUNICATION_OP))
    """):
        if start in endpoints:
            launches[start].add((conn, launch, name))
    return classify_gaps(free_intervals, launches), long_gap_context(db, free_intervals, launches)


def long_gap_context(db, intervals, launches):
    """Trace the issuing thread during each long gap, separately from the next operator."""
    tails = []
    for start, end in intervals:
        if end - start < 10_000_000:
            continue
        events = launches.get(end, set())
        conn = next(iter(events))[0] if len(events) == 1 else None
        tails.append(dict(start_ns=start, end_ns=end, connection_id=conn))
    links = host_attribution(db, [x["connection_id"] for x in tails])
    searches = collections.defaultdict(list)
    for row in tails:
        anchor = links.get(row["connection_id"], {"status": "unmatched"})
        row["next_host"] = anchor
        if "host_tid" in anchor:
            searches[anchor["host_tid"]].append(((row["start_ns"] + row["end_ns"]) // 2, row))
    if not searches:
        return tails
    points = {tid: [p for p, _ in rows] for tid, rows in searches.items()}
    for tid, start, end, name in db.execute("""
        SELECT p.globalTid, CAST(p.startNs AS INTEGER), CAST(p.endNs AS INTEGER), n.value
        FROM PYTORCH_API p JOIN STRING_IDS n ON n.id=p.name
    """):
        if tid not in searches or not name or name.startswith("ProfilerStep#") or start is None or end is None:
            continue
        lo = bisect.bisect_left(points[tid], start)
        hi = bisect.bisect_left(points[tid], end)
        for _, row in searches[tid][lo:hi]:
            overlap = min(row["end_ns"], end) - max(row["start_ns"], start)
            row.setdefault("midpoint_spans", []).append(dict(name=name, overlap_ms=overlap/1e6,
                                                              start_ns=start, end_ns=end))
    for row in tails:
        row.get("midpoint_spans", []).sort(key=lambda s: s["end_ns"] - s["start_ns"])
    return tails


def classify_gaps(intervals, launches):
    report = {}
    for start, end in intervals:
        size = end - start
        candidates = launches.get(end, set())
        conn, launch, name = next(iter(candidates)) if len(candidates) == 1 else (None, None, None)
        if launch is None or conn is None:
            label = "unmatched_or_ambiguous"
        elif launch < start:
            label = "before_gap"
        elif launch < end:
            label = "inside_gap"
        else:
            label = "at_or_after_gap_end"
        bucket = report.setdefault(gap_bucket(size), {})
        row = bucket.setdefault(label, dict(calls=0, ms=0, before_api_start_ms=0, longest=[]))
        row["calls"] += 1
        row["ms"] += size / 1e6
        if label == "inside_gap":
            row["before_api_start_ms"] += (launch - start) / 1e6
        longest = row["longest"]
        if len(longest) < 5 or size > longest[-1]["duration_ns"]:
            longest.append(dict(start_ns=start, duration_ns=size, connection_id=conn,
                                api_start_ns=launch, next_kernel=name))
            longest.sort(key=lambda x: -x["duration_ns"])
            del longest[5:]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", type=pathlib.Path)
    parser.add_argument("--bin-ms", type=int, default=2000)
    parser.add_argument("--scan-kernels", action="store_true", help="Include ranked shape buckets and kernel families.")
    parser.add_argument("--limit", type=int, default=None, help="Kernel ranks per view when --scan-kernels is used.")
    args = parser.parse_args()
    if args.bin_ms <= 0:
        parser.error("--bin-ms must be positive")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    with sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True) as db:
        report = analyze(db, args.bin_ms)
        if args.scan_kernels:
            skills = pathlib.Path(__file__).resolve().parents[2]
            sys.path.insert(0, str(skills / "agentloop-train-compute" / "scripts"))
            from rank_device_kernels import rank

            report.update(rank(db, args.limit))
        step_csv = args.db.with_name("step_trace_time.csv")
        if step_csv.is_file():
            with step_csv.open(newline="", encoding="utf-8-sig") as source:
                report["native_step_trace_time_us"] = list(csv.DictReader(source))
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
