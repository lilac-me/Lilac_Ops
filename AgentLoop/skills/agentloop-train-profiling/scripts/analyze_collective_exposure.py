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
        label = "<0.1 ms" if length < 100_000 else "0.1–1 ms" if length < 1_000_000 else "1–10 ms" if length < 10_000_000 else ">=10 ms"
        gaps[label][0] += 1
        gaps[label][1] += length
    hosts = host_attribution(db, (conn for group in connections.values() for conn in group))
    return {
        "steps": [dict(id=i, wall_ms=(end-start)/1e6) for i, start, end in steps],
        "free_buckets": {name: dict(calls=n, ms=ns/1e6) for name, (n, ns) in gaps.items()},
        "free_by_step_position": free_by_step(steps, free_intervals, bin_ms * 1_000_000),
        "medium_gap_next_launch": medium_gap_launch(db, free_intervals),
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


def medium_gap_launch(db, free_intervals):
    """Classify 0.1–1 ms gaps using next task endpoints and launch timestamps."""
    endpoints = {end for start, end in free_intervals if 100_000 <= end - start < 1_000_000}
    launches = collections.defaultdict(set)
    for start, launch in db.execute("""
        SELECT t.startNs, a.startNs FROM TASK t
        LEFT JOIN COMPUTE_TASK_INFO c ON c.globalTaskId=t.globalTaskId
        LEFT JOIN CANN_API a ON a.connectionId=t.connectionId
        WHERE t.endNs > t.startNs AND
              (c.globalTaskId IS NOT NULL OR t.connectionId IN (SELECT connectionId FROM COMMUNICATION_OP))
    """):
        if start in endpoints:
            launches[start].add(launch)

    totals = collections.defaultdict(lambda: [0, 0])
    for start, end in free_intervals:
        size = end - start
        if not 100_000 <= size < 1_000_000:
            continue
        candidates = launches[end]
        if len(candidates) != 1 or None in candidates:
            label = "unmatched_or_ambiguous"
        else:
            launch = next(iter(candidates))
            if launch < start:
                label = "before_gap"
            elif launch < end:
                label = "inside_gap"
            else:
                label = "at_or_after_gap_end"
        totals[label][0] += 1
        totals[label][1] += size
    return {key: dict(calls=n, ms=ns/1e6) for key, (n, ns) in totals.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", type=pathlib.Path)
    parser.add_argument("--bin-ms", type=int, default=2000)
    parser.add_argument("--scan-kernels", action="store_true", help="Include ranked shape buckets and kernel families.")
    parser.add_argument("--limit", type=int, default=20, help="Kernel ranks per view when --scan-kernels is used.")
    args = parser.parse_args()
    if args.bin_ms <= 0:
        parser.error("--bin-ms must be positive")
    if args.limit < 1:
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
