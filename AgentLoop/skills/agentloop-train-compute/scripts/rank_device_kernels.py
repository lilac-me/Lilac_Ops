#!/usr/bin/env python3
"""Rank actual CANN kernel shapes and report Cube PMU and overlap evidence."""
import argparse
import bisect
from collections import defaultdict
import json
from pathlib import Path
import sqlite3
from statistics import median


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


def rank(db, limit):
    comm = merge(db.execute("SELECT startNs,endNs FROM OVERLAP_ANALYSIS WHERE type=1"))
    comm_ends = [end for _, end in comm]
    groups = defaultdict(list)
    query = """
        WITH mac AS MATERIALIZED (
            SELECT globalTaskId, value FROM TASK_PMU_INFO
            WHERE name IN (SELECT id FROM STRING_IDS WHERE value='aic_mac_ratio')
        )
        SELECT op.value, ish.value, idt.value, ifm.value, osh.value, kind.value, c.blockNum,
               t.startNs, t.endNs, mac.value
        FROM COMPUTE_TASK_INFO c JOIN TASK t ON t.globalTaskId=c.globalTaskId
        JOIN STRING_IDS op ON op.id=c.name
        LEFT JOIN STRING_IDS ish ON ish.id=c.inputShapes
        LEFT JOIN STRING_IDS idt ON idt.id=c.inputDataTypes
        LEFT JOIN STRING_IDS ifm ON ifm.id=c.inputFormats
        LEFT JOIN STRING_IDS osh ON osh.id=c.outputShapes
        LEFT JOIN STRING_IDS kind ON kind.id=c.taskType
        LEFT JOIN mac ON mac.globalTaskId=c.globalTaskId
        WHERE t.endNs>t.startNs
    """
    for *key, start, end, mac in db.execute(query):
        groups[tuple(key)].append((start, end, mac))
    result = []
    for (op, shape, dtype, fmt, output, task, blocks), records in groups.items():
        durations = [end - start for start, end, _ in records]
        union = merge((start, end) for start, end, _ in records)
        without_comm = 0
        for start, end in union:
            i = bisect.bisect_right(comm_ends, start)
            overlap = 0
            while i < len(comm) and comm[i][0] < end:
                overlap += min(end, comm[i][1]) - max(start, comm[i][0])
                i += 1
            without_comm += end - start - overlap
        ratios = [m for _, _, m in records if isinstance(m, (int, float)) and 0 <= m <= 1]
        row = dict(
            kernel=op, input_shapes=shape, input_dtypes=dtype, input_formats=fmt,
            output_shapes=output, task_type=task, block_num=blocks, calls=len(records),
            event_ms=sum(durations)/1e6, p50_ms=median(durations)/1e6,
            union_ms_without_communication=without_comm/1e6,
            aic_mac_ratio_mean=sum(ratios)/len(ratios) if ratios else None,
            aic_mac_ratio_samples=len(ratios),
        )
        if op.lower().startswith("aclnnmatmul"):
            dims = dense_dimensions(shape, output)
            if dims:
                m, n, k = dims
                row["dense_mnk"] = dict(m=m, n=n, k=k)
                row["dense_p50_tflops"] = 2*m*n*k/row["p50_ms"]/1e9
        result.append(row)
    result.sort(key=lambda row: row["union_ms_without_communication"], reverse=True)
    return {
        "hotspots": result[:limit],
        "matmul": [row for row in result if "matmul" in row["kernel"].lower()][:limit],
        "rope": [row for row in result if any(s in row["kernel"].lower() for s in ("rope", "rotary"))][:limit],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", type=Path)
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    with sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True) as db:
        print(json.dumps(rank(db, args.limit), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
