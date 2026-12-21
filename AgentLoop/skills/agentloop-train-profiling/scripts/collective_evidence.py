"""Read HCCL elapsed, transit, wait and dispatch evidence per invocation."""
import bisect
from collections import Counter, defaultdict
import json
import math
from statistics import median

from native_host_attribution import host_attribution, summarize_hosts


def native_timings(path):
    """Match a single-step communication.json by full name, timestamp and duration."""
    data = defaultdict(list)
    if path and path.is_file():
        for step in json.loads(path.read_text(encoding="utf-8-sig")).values():
            for section in ("collective", "p2p"):
                for name, item in step.get(section, {}).items():
                    times = item.get("Communication Time Info", {})
                    data[name.split("@")[0]].append(times)
    return data


def breakdown(rows, start, elapsed):
    matches = []
    for times in rows:
        try:
            stamp, duration, transit, wait, sync = (float(times[k]) for k in (
                "Start Timestamp(us)", "Elapse Time(ms)", "Transit Time(ms)",
                "Wait Time(ms)", "Synchronization Time(ms)"))
        except (ValueError, TypeError, KeyError):
            continue
        if (all(math.isfinite(x) and x >= 0 for x in (stamp, duration, transit, wait, sync))
                and abs(stamp - start/1000) <= 1 and abs(duration - elapsed) <= .001):
            matches.append(dict(transit_ms=transit, wait_ms=wait, sync_ms=sync))
    return matches[0] if len(matches) == 1 else None


def dispatch_evidence(db, calls):
    """Join a scheduler to a nested CANN API inside a unique same-thread launch."""
    required = {
        "CANN_API": {"connectionId", "name", "globalTid", "startNs", "endNs"},
        "TASK": {"globalTaskId", "connectionId", "streamId", "taskId", "startNs", "endNs"},
        "COMMUNICATION_SCHEDULE_TASK_INFO": {"globalTaskId", "name", "taskType"},
    }
    if any(not columns <= {col[1] for col in db.execute(f"PRAGMA table_info({table})")}
           for table, columns in required.items()):
        return {}
    sched = defaultdict(list)
    for conn, name, kind, stream, task, stamp, duration in db.execute("""
            SELECT t.connectionId,n.value,k.value,t.streamId,t.taskId,t.startNs,t.endNs-t.startNs
            FROM COMMUNICATION_SCHEDULE_TASK_INFO c JOIN TASK t USING(globalTaskId)
            JOIN STRING_IDS n ON n.id=c.name LEFT JOIN STRING_IDS k ON k.id=c.taskType
            WHERE t.connectionId>=0 AND t.endNs>t.startNs ORDER BY t.startNs"""):
        sched[conn].append(dict(kernel=name, task_type=kind, stream=stream, task=task,
                                connection_id=conn, start_ns=stamp, duration_ms=duration/1e6))
    counts = Counter(c["connection_id"] for c in calls)
    launches = defaultdict(list)
    for conn, tid, start, end in db.execute("""
            SELECT c.connectionId,c.globalTid,c.startNs,c.endNs FROM CANN_API c
            JOIN STRING_IDS n ON n.id=c.name WHERE n.value='launch' AND c.connectionId>=0"""):
        if counts[conn] == 1:
            launches[conn].append((tid, start, end))
    by_thread = defaultdict(list)
    for conn, matches in launches.items():
        if len(matches) == 1:
            tid, start, end = matches[0]
            by_thread[tid].append((start, end, conn))
    owners = defaultdict(set)
    result = {}
    for tid, windows in by_thread.items():
        windows.sort()
        if any(x[1] > y[0] for x, y in zip(windows, windows[1:])):
            continue
        starts = [w[0] for w in windows]
        for start, end, conn in windows:
            result[conn] = dict(host_launch_ms=(end-start)/1e6, tasks=[])
        for start, end, child in db.execute("""
                SELECT startNs,endNs,connectionId FROM CANN_API WHERE globalTid=?
                AND startNs BETWEEN ? AND ?""", (tid, starts[0], windows[-1][1])):
            if child not in sched:
                continue
            a, b, parent = windows[bisect.bisect_right(starts, start)-1]
            if a <= start <= end <= b and child != parent:
                owners[child].add(parent)
    for child, parents in owners.items():
        if len(parents) == 1:
            result[next(iter(parents))]["tasks"].extend(sched[child])
    return result


def task_links(db):
    """Count communication subtasks linked directly to the enclosing launch."""
    columns = {col[1] for col in db.execute("PRAGMA table_info(COMMUNICATION_TASK_INFO)")}
    if not {"globalTaskId", "opId", "name"} <= columns:
        return {}
    tasks = defaultdict(Counter)
    for oid, conn, name, count in db.execute("""
            SELECT c.opId,t.connectionId,n.value,COUNT(DISTINCT t.globalTaskId)
            FROM COMMUNICATION_TASK_INFO c JOIN TASK t USING(globalTaskId)
            JOIN STRING_IDS n ON n.id=c.name GROUP BY c.opId,t.connectionId,n.value"""):
        tasks[oid, conn][name] += count
    return tasks


def summary(events):
    ordered = [e["wall_ms"] for e in events]
    elapsed = sorted(ordered)
    segment = len(ordered) // 4
    drift = median(ordered[-segment:]) - median(ordered[:segment]) if segment else None
    times = [e["timing"] for e in events if e["timing"]]
    kernels = Counter(k for e in events for k in {t["kernel"] for t in e["scheduler"]})
    return dict(p50_ms=median(elapsed), p95_ms=elapsed[math.ceil(.95*len(events))-1],
                max_ms=elapsed[-1], tail_minus_head_ms=drift, timing_matches=len(times),
                scheduler_matches=sum(bool(e["scheduler"]) for e in events),
                scheduler_kernels=dict(kernels),
                dispatch_paths=dict(Counter(e["dispatch_path"] for e in events)),
                **{key: sum(t[key] for t in times) if len(times) == len(events) else None
                   for key in ("wait_ms", "transit_ms", "sync_ms")})


def collectives(db, compute, path=None):
    merged = []
    for a, b in compute:  # ordered by startNs
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    compute = merged
    ends = [end for _, end in compute]
    times = native_timings(path)
    groups = defaultdict(list)
    all_events = []
    columns = {row[1] for row in db.execute("PRAGMA table_info(COMMUNICATION_OP)")}
    op_id = "o.opId" if "opId" in columns else "NULL"
    alg_id = "o.algType" if "algType" in columns else "NULL"
    for name, group, ranks, count, dtype, start, end, conn, oid, alg in db.execute(f"""
        SELECT n.value,g.value,o.rankSize,o.count,d.name,o.startNs,o.endNs,o.connectionId,{op_id},a.value
        FROM COMMUNICATION_OP o JOIN STRING_IDS n ON n.id=o.opName
        JOIN STRING_IDS g ON g.id=o.groupName LEFT JOIN STRING_IDS a ON a.id={alg_id}
        LEFT JOIN ENUM_HCCL_DATA_TYPE d ON d.id=o.dataType ORDER BY o.startNs,{op_id}"""):
        i = bisect.bisect_right(ends, start)
        overlap = 0
        while i < len(compute) and compute[i][0] < end:
            overlap += min(end, compute[i][1]) - max(start, compute[i][0])
            i += 1
        wall = (end - start)/1e6
        event = dict(name=name, op_id=oid, connection_id=conn, start_ns=start, end_ns=end, wall_ms=wall,
                     exposed_ms=(end-start-overlap)/1e6, timing=breakdown(times[name], start, wall))
        groups[name.split("__", 1)[0], group, ranks, count, dtype, alg].append(event)
        all_events.append(event)
    evidence = dispatch_evidence(db, all_events)
    links = task_links(db) if evidence else {}
    hosts = host_attribution(db, (e["connection_id"] for e in all_events))
    result = []
    for (op, group, ranks, count, dtype, alg), events in groups.items():
        for event in events:
            conn = event["connection_id"]
            launch = evidence.get(conn, {})
            host = hosts.get(conn, {})
            direct = dict(links.get((event["op_id"], conn), {})) if launch else {}
            tasks = launch.get("tasks", [])
            path_kind = "unknown"
            if tasks and all(t["task_type"] == "AI_CPU" for t in tasks):
                path_kind = "AI_CPU"
            elif not tasks and {"Memcpy", "Reduce_Inline", "Reduce_TBE"}.intersection(direct):
                path_kind = "direct_payload_link"
            event.update(dispatch_path=path_kind, direct_tasks=direct,
                         host_chain=host.get("host_chain") if host.get("status") == "linked" else None,
                         host_launch_ms=launch.get("host_launch_ms"), scheduler=tasks)
        result.append(dict(op=op, group=group, ranks=ranks, elements=count, dtype=dtype, algorithm=alg,
                           calls=len(events), event_ms=math.fsum(e["wall_ms"] for e in events),
                           event_ms_without_compute=math.fsum(e["exposed_ms"] for e in events),
                           hosts=summarize_hosts((e["connection_id"] for e in events), hosts),
                           events=events, **summary(events)))
    return sorted(result, key=lambda r: -r["event_ms_without_compute"])
