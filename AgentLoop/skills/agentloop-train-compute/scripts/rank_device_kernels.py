#!/usr/bin/env python3
"""Rank actual CANN kernel shapes and report Cube PMU and overlap evidence."""
import argparse
import bisect
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "agentloop-train-profiling" / "scripts"))
from native_host_attribution import host_attribution, summarize_hosts


def merge(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def dense_dimensions(inputs, output):
    """Accept a 2-D GEMM only when dimensions and transpose choices agree."""
    if not inputs or not output:
        return None
    try:
        lhs, rhs = [tuple(map(int, v.split(","))) for v in inputs.strip('"').split(";")]
        result = tuple(map(int, output.strip('"').split(",")))
    except ValueError:
        return None
    if any(len(shape) != 2 for shape in (lhs, rhs, result)):
        return None
    m, n = result
    possible_k = {
        a[1] for a in (lhs, lhs[::-1]) for b in (rhs, rhs[::-1])
        if a[0] == m and b[1] == n and a[1] == b[0]
    }
    if len(possible_k) == 1:
        return m, n, possible_k.pop()
    return None


def stream_statistics(records):
    """Sweep distinct active streams, merging nested events on each stream first."""
    streams = defaultdict(list)
    for start, end, _, _, stream in records:
        if not isinstance(stream, int) or not 0 <= stream < 0xffffffff:
            return None  # Missing IDs cannot establish either serial or concurrent execution.
        streams[stream].append((start, end))
    edges = Counter()
    for spans in streams.values():
        for start, end in merge(spans):
            edges[start] += 1
            edges[end] -= 1
    levels = Counter()
    active = last = 0
    for stamp, change in sorted(edges.items()):
        if active:
            levels[active] += stamp - last
        active += change
        last = stamp
    return dict(calls_by_stream={str(k): len(v) for k, v in sorted(streams.items())},
                active_ms={str(k): v / 1e6 for k, v in sorted(levels.items())},
                peak=max(levels), concurrent_ms=sum(v for k, v in levels.items() if k > 1) / 1e6)


def interval_statistics(records, comm, comm_ends, *, streams=False):
    durations = sorted(r[1] - r[0] for r in records)
    union = merge(r[:2] for r in records)
    without_comm = 0
    for start, end in union:
        i = bisect.bisect_right(comm_ends, start)
        overlap = 0
        while i < len(comm) and comm[i][0] < end:
            overlap += min(end, comm[i][1]) - max(start, comm[i][0])
            i += 1
        without_comm += end - start - overlap
    stats = dict(
        calls=len(records), event_ms=sum(durations)/1e6,
        union_ms=sum(end - start for start, end in union)/1e6,
        union_ms_without_communication=without_comm/1e6,
    )
    if streams:
        stats.update(streams=stream_statistics(records), p50_ms=median(durations)/1e6,
                     p95_ms=durations[(95 * len(durations) - 1) // 100]/1e6)
    return stats


def rank(db, limit=None):
    comm = merge(db.execute("SELECT startNs,endNs FROM OVERLAP_ANALYSIS WHERE type=1"))
    comm_ends = [end for _, end in comm]
    groups = defaultdict(list)
    columns = {r[1] for r in db.execute("PRAGMA table_info(TASK)")}
    stream = "t.streamId" if "streamId" in columns else "NULL"
    scope = [f"t.{k}" for k in ("deviceId", "globalPid") if k in columns]
    if scope:
        contexts = db.execute("SELECT DISTINCT " + ",".join(scope) + """
            FROM TASK t JOIN COMPUTE_TASK_INFO c ON t.globalTaskId=c.globalTaskId
            WHERE t.endNs>t.startNs LIMIT 2""").fetchall()
        if len(contexts) > 1:
            raise ValueError("scan a single device and process at a time")
    query = f"""
        WITH mac AS MATERIALIZED (
            SELECT globalTaskId, AVG(value) AS value FROM TASK_PMU_INFO
            WHERE name IN (SELECT id FROM STRING_IDS WHERE value='aic_mac_ratio')
            GROUP BY globalTaskId
        )
        SELECT op.value, ish.value, idt.value, ifm.value, osh.value, odt.value, ofm.value,
               kind.value, c.blockNum, t.startNs, t.endNs, mac.value, t.connectionId, {stream}
        FROM COMPUTE_TASK_INFO c JOIN TASK t ON t.globalTaskId=c.globalTaskId
        JOIN STRING_IDS op ON op.id=c.name
        LEFT JOIN STRING_IDS ish ON ish.id=c.inputShapes
        LEFT JOIN STRING_IDS idt ON idt.id=c.inputDataTypes
        LEFT JOIN STRING_IDS ifm ON ifm.id=c.inputFormats
        LEFT JOIN STRING_IDS osh ON osh.id=c.outputShapes
        LEFT JOIN STRING_IDS odt ON odt.id=c.outputDataTypes
        LEFT JOIN STRING_IDS ofm ON ofm.id=c.outputFormats
        LEFT JOIN STRING_IDS kind ON kind.id=c.taskType
        LEFT JOIN mac ON mac.globalTaskId=c.globalTaskId
        WHERE t.endNs>t.startNs
    """
    for *key, start, end, mac, conn, sid in db.execute(query):
        groups[tuple(key)].append((start, end, mac, conn, sid))
    result = []
    family_records = defaultdict(list)
    row_records = {}
    for (op, shape, dtype, fmt, output, out_dtype, out_fmt, task, blocks), records in groups.items():
        ratios = [m for _, _, m, _, _ in records if isinstance(m, (int, float)) and 0 <= m <= 1]
        row = dict(
            kernel=op, input_shapes=shape, input_dtypes=dtype, input_formats=fmt,
            output_shapes=output, output_dtypes=out_dtype, output_formats=out_fmt,
            task_type=task, block_num=blocks,
            p50_ms=median(end - start for start, end, _, _, _ in records)/1e6,
            aic_mac_ratio_mean=sum(ratios)/len(ratios) if ratios else None,
            aic_mac_ratio_samples=len(ratios),
            **interval_statistics(records, comm, comm_ends),
        )
        if op.lower().startswith("aclnnmatmul"):
            dims = dense_dimensions(shape, output)
            if dims:
                m, n, k = dims
                row["dense_mnk"] = dict(m=m, n=n, k=k)
                row["dense_p50_tflops"] = 2*m*n*k/row["p50_ms"]/1e9
        result.append(row)
        family_records[op].extend(records)
        row_records[id(row)] = records
    result.sort(key=lambda row: row["union_ms_without_communication"], reverse=True)
    family_shapes = defaultdict(list)
    for row in result:
        family_shapes[row["kernel"]].append(row)
    families = [
        dict(kernel=name, shape_buckets=len(family_shapes[name]),
             **interval_statistics(records, comm, comm_ends, streams=True))
        for name, records in family_records.items()
    ]
    families.sort(key=lambda row: row["union_ms_without_communication"], reverse=True)
    report = {
        "scan_coverage": dict(families=len(families), shape_buckets=len(result),
                              truncated=limit is not None and len(result) > limit),
        "hotspots": result[:limit],
        "matmul": [row for row in result if "matmul" in row["kernel"].lower()][:limit],
        "rope": [row for row in result if any(s in row["kernel"].lower() for s in ("rope", "rotary"))][:limit],
        "kernel_families": families[:limit],
    }
    connections = {conn for family in report["kernel_families"]
                   for _, _, _, conn, _ in family_records[family["kernel"]]}
    shape_rows = [row for category in ("hotspots", "matmul", "rope") for row in report[category]]
    connections.update(conn for row in shape_rows for _, _, _, conn, _ in row_records[id(row)])
    hosts = host_attribution(db, connections)
    for family in report["kernel_families"]:
        name = family["kernel"]
        records = family_records[name]
        family["hosts"] = summarize_hosts(
            (r[3] for r in records), hosts, records=records,
            timing=lambda rows: interval_statistics(rows, comm, comm_ends, streams=True),
        )
        family["top_shape_buckets"] = family_shapes[name][:3]
        shape_rows.extend(family["top_shape_buckets"])
    for row in {id(obj): obj for obj in shape_rows}.values():
        row["hosts"] = summarize_hosts((r[3] for r in row_records[id(row)]), hosts)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", type=Path)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    with sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True) as db:
        print(json.dumps(rank(db, args.limit), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
