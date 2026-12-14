"""Resolve Ascend DB connection IDs to host anchors and enclosing CPU spans."""
from collections import Counter, defaultdict


def host_attribution(db, connections):
    """Return per-connection evidence without guessing on incomplete links."""
    connections = {value for value in connections if value is not None}
    tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if not {"CONNECTION_IDS", "PYTORCH_API", "STRING_IDS"} <= tables:
        return {}
    anchors = defaultdict(set)
    for conn, tid, start, end, name in db.execute("""
        SELECT m.connectionId,p.globalTid,CAST(p.startNs AS INTEGER),
               CAST(p.endNs AS INTEGER),n.value
        FROM CONNECTION_IDS m JOIN PYTORCH_API p ON p.connectionId=m.id
        JOIN STRING_IDS n ON n.id=p.name
    """):
        if conn in connections and tid is not None and name and start is not None and end is not None and end >= start:
            anchors[conn].add((tid, start, end, name))

    results = {}
    by_thread = defaultdict(list)
    for conn, matches in anchors.items():
        if len(matches) != 1:
            results[conn] = {"status": "ambiguous", "anchor_count": len(matches)}
            continue
        tid, start, end, name = next(iter(matches))
        by_thread[tid].append((start, end, conn, name))

    if not by_thread:
        return results

    spans = defaultdict(list)
    for tid, start, end, name in db.execute("""
        SELECT p.globalTid,CAST(p.startNs AS INTEGER),CAST(p.endNs AS INTEGER),n.value
        FROM PYTORCH_API p JOIN STRING_IDS n ON n.id=p.name
    """):
        if tid in by_thread and name and start is not None and end is not None and end >= start:
            spans[tid].append((start, end, name))

    for tid, thread_anchors in by_thread.items():
        thread_spans = sorted(spans[tid])
        active = []
        cursor = 0
        for start, end, conn, anchor_name in sorted(thread_anchors):
            while cursor < len(thread_spans) and thread_spans[cursor][0] <= start:
                active.append(thread_spans[cursor])
                cursor += 1
            active = [span for span in active if span[1] >= start]
            parents = sorted(
                (span for span in active if span[1] >= end and span[:2] != (start, end)),
                key=lambda span: (span[1] - span[0], -span[0], span[2]),
            )
            chain = list(dict.fromkeys(name for _, _, name in parents))
            semantic = [span for span in parents if not span[2].startswith("ProfilerStep#")]
            innermost = {span[2] for span in semantic if span[:2] == semantic[0][:2]} if semantic else set()
            if len(innermost) > 1:
                results[conn] = {"status": "ambiguous", "host_chain": chain}
                continue
            operator = semantic[0] if semantic else None
            parent = None
            if operator:
                parent = next(
                    (name for a, b, name in semantic[1:]
                     if name != operator[2] and a <= operator[0] and b >= operator[1]),
                    None,
                )
            results[conn] = {
                "status": "linked" if semantic else "anchor_only",
                "anchor": anchor_name,
                "anchor_start_ns": start,
                "host_tid": tid,
                "host_operator": operator[2] if operator else None,
                "host_parent": parent,
                "host_chain": chain,
            }
    return results


def summarize_hosts(connections, attribution, *, records=None, timing=None):
    """Count per-device-event links, preserving sample IDs and parent chains."""
    statuses = Counter()
    groups = {}
    buckets = defaultdict(list)
    for i, conn in enumerate(connections):
        evidence = attribution.get(conn, {"status": "unmatched"})
        status = evidence["status"]
        statuses[status] += 1
        if status != "linked":
            continue
        chain = tuple(evidence["host_chain"])
        key = evidence["host_operator"], evidence["host_parent"], chain
        if records is not None:
            buckets[key].append(records[i])
        if key not in groups:
            groups[key] = {
                "host_operator": key[0],
                "host_parent": key[1],
                "calls": 0,
                "sample_connection_id": conn,
                "sample_host_chain": evidence["host_chain"],
            }
        groups[key]["calls"] += 1
    for key, rows in buckets.items():
        groups[key].update(timing(rows))
        groups[key]["backward_context"] = any(
            "backward" in name.lower() or "autograd::engine::" in name for name in key[2])
    return {
        "statuses": dict(sorted(statuses.items())),
        "groups": sorted(groups.values(), key=lambda row: (-row["calls"], row["host_operator"], row["host_parent"] or "")),
    }
