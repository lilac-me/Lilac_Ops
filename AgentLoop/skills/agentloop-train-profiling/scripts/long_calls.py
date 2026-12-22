"""Single-call audit. Keep device work, logical HCCL and scheduler tasks separate."""
from collections import defaultdict

from native_host_attribution import host_attribution

THRESHOLD_NS = 100_000_000


def union_ms(spans):
    last = None
    total = 0
    for a, b in sorted(spans):
        total += b - a if last is None else max(0, b - max(a, last))
        last = b if last is None else max(last, b)
    return total / 1e6


def outside_ms(a, b, spans):
    return (b - a) / 1e6 - union_ms(
        (max(a, left), min(b, right)) for left, right in spans if left < b and a < right)


def scan_long_calls(db, steps, native, buckets):
    """Scan before rankings or --limit. Never infer device duration from a Host span."""
    def columns(table):
        return {row[1] for row in db.execute(f"PRAGMA table_info({table})")}

    events = []
    task_cols = columns("TASK")
    stream = "t.streamId" if "streamId" in task_cols else "NULL"
    comm = list(db.execute("SELECT startNs,endNs FROM OVERLAP_ANALYSIS WHERE type=1"))
    sched_available = {"globalTaskId", "name"} <= columns("COMMUNICATION_SCHEDULE_TASK_INFO")

    def add(kind, name, a, b, conn, key, **details):
        # Threshold on the original interval, not the exposed part or rounded milliseconds.
        matches = [(i, start, end) for i, start, end in steps if start <= a and b <= end]
        step, origin, _ = matches[0] if len(matches) == 1 else (None, None, None)
        events.append(dict(id=f"{kind}/{key}/{a}", kind=kind, name=name, step=step,
                           rank=native["rank"], device=native["device"], start_ns=a, end_ns=b,
                           offset_ms=(a-origin)/1e6 if origin is not None else None,
                           wall_ms=(b-a)/1e6, connection_id=conn, **details))

    # Include AI CPU compute, even when a high-rank family has the same task type.
    kernels = db.execute(f"""
        SELECT t.startNs,t.endNs,t.globalTaskId,t.connectionId,{stream},n.value,
               s.value,d.value,f.value,o.value,k.value
        FROM TASK t JOIN COMPUTE_TASK_INFO i USING(globalTaskId)
        LEFT JOIN STRING_IDS n ON n.id=i.name LEFT JOIN STRING_IDS s ON s.id=i.inputShapes
        LEFT JOIN STRING_IDS d ON d.id=i.inputDataTypes LEFT JOIN STRING_IDS f ON f.id=i.inputFormats
        LEFT JOIN STRING_IDS o ON o.id=i.outputShapes LEFT JOIN STRING_IDS k ON k.id=i.taskType
        WHERE t.endNs-t.startNs>=? ORDER BY t.startNs,t.globalTaskId
    """, (THRESHOLD_NS,)).fetchall()
    hosts = host_attribution(db, (row[3] for row in kernels)) if kernels else {}
    for a, b, task, conn, sid, name, shape, dtype, fmt, output, engine in kernels:
        add("compute", name, a, b, conn, task, task_id=task, stream=sid, engine=engine,
            input_shapes=shape, dtype=dtype, input_formats=fmt, output_shapes=output,
            host=hosts.get(conn, {"status": "unmatched"}), outside_comm_ms=outside_ms(a, b, comm))

    parents = defaultdict(list)
    for bucket in buckets:
        for event in bucket["events"]:
            conn, a = event["connection_id"], event["start_ns"]
            # Native intervals are integer nanoseconds. The exact end is kept in the scan.
            b = event["end_ns"]
            for task in event["scheduler"]:
                parents[task["connection_id"], task["start_ns"], task["stream"]].append(event)
            if b-a >= THRESHOLD_NS:
                add("communication", event["name"], a, b, conn, event["op_id"] or conn,
                    op=bucket["op"], group=bucket["group"], ranks=bucket["ranks"],
                    elements=bucket["elements"], dtype=bucket["dtype"], algorithm=bucket["algorithm"],
                    timing=event["timing"], host_chain=event["host_chain"],
                    exposed_ms=event["exposed_ms"], dispatch_path=event["dispatch_path"])

    # Also report orphans. A slow scheduler can belong to a sub-threshold collective.
    if sched_available:
        compute = list(db.execute("SELECT startNs,endNs FROM OVERLAP_ANALYSIS WHERE type=0"))
        for a, b, task, conn, sid, name in db.execute(f"""
                SELECT t.startNs,t.endNs,t.globalTaskId,t.connectionId,{stream},n.value
                FROM TASK t JOIN COMMUNICATION_SCHEDULE_TASK_INFO s USING(globalTaskId)
                LEFT JOIN STRING_IDS n ON n.id=s.name
                WHERE t.endNs-t.startNs>=? ORDER BY t.startNs,t.globalTaskId""", (THRESHOLD_NS,)):
            links = parents[conn, a, sid]
            parent = None
            if len(links) == 1:
                parent = {k: links[0][k] for k in ("name", "connection_id", "start_ns", "end_ns",
                                                   "wall_ms", "exposed_ms", "timing", "host_chain")}
            add("scheduler", name, a, b, conn, task, stream=sid, task_id=task, parent=parent,
                outside_compute_ms=outside_ms(a, b, compute))

    events.sort(key=lambda x: (x["start_ns"], x["id"]))
    primary = [e for e in events if e["kind"] != "scheduler"]
    return dict(threshold_ns=THRESHOLD_NS, scheduler_available=sched_available, events=events,
                counts={k: sum(e["kind"] == k for e in events)
                        for k in ("compute", "communication", "scheduler")},
                primary_union_ms=union_ms((e["start_ns"], e["end_ns"]) for e in primary),
                primary_sum_ms=sum(e["end_ns"]-e["start_ns"] for e in primary)/1e6,
                scheduler_union_ms=union_ms((e["start_ns"], e["end_ns"]) for e in events
                                            if e["kind"] == "scheduler"))
