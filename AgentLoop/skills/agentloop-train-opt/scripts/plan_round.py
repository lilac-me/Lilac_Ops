"""Build a domain queue from one native scan, with explicit handling of every branch."""
import argparse
import json
import math
from pathlib import Path


def dispatch(domains):
    """Priority of investigations. Durations from different views are not additive."""
    items = []
    def add(skill, kind, ms, source, followup):
        if not math.isfinite(ms) or ms < 0:
            raise ValueError(f"invalid exposure for {source}")
        if ms:
            items.append(dict(skill="agentloop-train-" + skill, kind=kind,
                              observed_ms=ms, source=source, check=followup))

    for i, family in enumerate(domains["compute"]):
        shapes = family["top_shapes"]
        hosts = family["hosts"] or {}
        covered = hosts.get("statuses", {}).get("linked", 0)
        if covered != family["calls"]:
            add("profiling", "host_attribution", family["outside_comm_ms"], f"compute[{i}]",
                "resolve missing or ambiguous Host links before a rewrite")
        if any(x.get("task_type") == "AI_CPU" for x in shapes):
            kind = "host_fallback"
        elif any(x.get("dense_mnk") for x in shapes):
            kind = "dense_math"
        else:
            kind = "kernel_family"
        add("compute", kind, family["outside_comm_ms"], f"compute[{i}]",
            "verify dispatch, source language, dependency chain and attainable speed")
    for i, collective in enumerate(domains["communication"]):
        add("communication", "collective", collective["event_ms_without_compute"],
            f"communication[{i}]", "map process group, producer and waiting peers")
    if domains["parallel"]["groups"]:
        add("parallel", "mesh", domains["profiling"]["exposed_ms"], "parallel.groups",
            "compare legal layouts with equal global workload and scaling")
    gaps = domains["free"].get("all_launches") or {"0.1–1 ms": domains["free"]["launch"]}
    for duration, labels in gaps.items():
        for key, bucket in labels.items():
            check = {"inside_gap": "trace CPU submission and remaining queue wait",
                     "before_gap": "check stream events and queue dependencies"}.get(key, "resolve launch association")
            add("free", key, bucket["ms"], f"free.all_launches.{duration}.{key}", check)
    if not any(gaps.values()) and domains["profiling"]["free_ms"]:
        add("free", "unattributed", domains["profiling"]["free_ms"], "profiling.free_ms",
            "segment gaps across ranks before tuning")
    # Coverage and memory are mandatory checks even without timed events.
    return sorted(items, key=lambda x: -x["observed_ms"])


def plan(scan, ledger):
    if scan.get("scan_coverage", {}).get("truncated"):
        raise ValueError("preview only: rescan without --limit")
    rows = scan["native_step_trace_time_us"]
    if len(rows) != 1:
        raise ValueError("provide a scan of one complete optimizer step")
    row = rows[0]
    fields = ("Stage", "Computing", "Communication(Not Overlapped)", "Communication", "Free")
    stage, compute, exposed, comm, free = (float(row[k]) / 1000 for k in fields)
    if (not all(math.isfinite(t) and t >= 0 for t in (stage, compute, exposed, comm, free))
            or stage <= 0 or exposed > comm + .01 or abs(stage - compute - exposed - free) > .1):
        raise ValueError("inconsistent step decomposition")
    families = sorted(scan["kernel_families"], key=lambda x: -x["union_ms_without_communication"])
    comms = sorted(scan["collectives"], key=lambda x: -x["event_ms_without_compute"])
    # No model-specific keyword or minimum percentage filters. The lists can overlap.
    domains = {
        "profiling": dict(stage_ms=stage, compute_ms=compute, exposed_ms=exposed,
                          comm_ms=comm, free_ms=free),
        "compute": [dict(kernel=x["kernel"], calls=x["calls"], shapes=x["shape_buckets"],
                         outside_comm_ms=x["union_ms_without_communication"], hosts=x.get("hosts"),
                         top_shapes=[{k: v for k, v in row.items() if k != "hosts"}
                                     for row in x.get("top_shape_buckets", [])])
                    for x in families],
        "communication": comms,
        "parallel": dict(groups=sorted({(c["group"], c["ranks"]) for c in comms}),
                         check="map to actual mesh, reconcile global tokens and reductions"),
        "free": dict(buckets=scan["free_buckets"], launch=scan["medium_gap_next_launch"],
                     long_gap_context=scan.get("long_gap_context", []),
                     all_launches=scan.get("gap_next_launch", {"0.1–1 ms": scan["medium_gap_next_launch"]})),
        "memory": dict(check="peak reserved, driver samples, offload and prefetch across ranks"),
    }
    state = ledger.get("status", "NEW")
    actions = {
        "NEW": "ESTABLISH_AA",
        "REFERENCE_DRIFT": "RESTORE_ORIGINAL_CONTROL",
        "BASELINE_UNSTABLE": "REPAIR_CONTROL",
        "NOT_VERIFIED": "REPAIR_EVIDENCE",
        "CONTROL_READY": "SCREEN_COMPATIBLE_SET",
        "ACCURACY_FAILED": "ROLLBACK_AND_BISECT",
        "MEMORY_FAILED": "ROLLBACK_AND_REPLAN_MEMORY",
        "SCREEN_ONLY": "RESCAN_AND_REPEAT",
        "TARGET_MISSED": "REPLAN_FROM_BEST_EVIDENCE",
        "NO_E2E_GAIN": "ROLLBACK_AND_TRY_NEXT",
        "BOUNDED_GAIN": "RESCAN_RETAINED",
    }
    if state not in actions:
        raise ValueError("unknown gate status")
    decisions = ledger.get("decisions", {})
    if set(decisions) - set(domains):
        raise ValueError("unknown domain")
    def resolved(d):
        return (isinstance(d, dict) and d.get("state") in ("tested", "deferred", "inapplicable")
                and d.get("reason") and d.get("evidence"))
    pending = [k for k in domains if not resolved(decisions.get(k))]
    if (ledger.get("accepted") is True) != (state == "BOUNDED_GAIN"):
        raise ValueError("inconsistent gate status and accepted flag")
    action = actions[state]
    if ledger.get("budget_exhausted"):
        action = "STOP_WITH_PENDING"
    elif state == "BOUNDED_GAIN" and ledger.get("rescan_complete") is True and not pending:
        action = "NEXT_ROUND" if ledger.get("remaining") is not False else "DONE"
    contrast = ledger.get("contrast")
    if (state == "ACCURACY_FAILED" and contrast and contrast.get("mesh_changed")
            and not ledger.get("budget_exhausted")):
        action = contrast["check"]
    return dict(domains=domains, action=action, pending=pending, decisions=decisions, contrast=contrast,
                worklist=dispatch(domains))


def collective_changes(before, after):
    """Match only exact profiler buckets. Verify group membership with the launcher."""
    def index(rows):
        result = {}
        for row in rows:
            fields = ("op", "group", "ranks", "elements", "dtype", "calls")
            if any(row.get(k) is None for k in fields):
                return None
            hosts = row.get("hosts") or {}
            key = tuple(row[k] for k in fields[:-1])
            if key in result:
                raise ValueError("duplicate collective bucket")
            result[key] = dict(calls=row["calls"], linked=hosts.get("statuses", {}).get("linked", 0),
                               chains=[dict(chain=g["sample_host_chain"], calls=g["calls"])
                                       for g in hosts.get("groups", [])],
                               exposed_ms=row["event_ms_without_compute"])
        return result
    a, b = index(before), index(after)
    if a is None or b is None:
        return dict(complete=False, buckets=[])
    buckets = []
    for key in sorted(set(a) | set(b), key=str):
        op, group, ranks, count, dtype = key
        buckets.append(dict(op=op, group=group, ranks=ranks, elements=count, dtype=dtype,
                            before=a.get(key), after=b.get(key)))
    return dict(complete=True, buckets=buckets)


def compare(before, after):
    """Track changes to the same rank's decomposition separately from training time."""
    a, b = (plan(scan, {})["domains"] for scan in (before, after))
    left, right = (scan["native_step_trace_time_us"][0] for scan in (before, after))
    if left.get("Device_id") != right.get("Device_id"):
        raise ValueError("different profile devices")
    delta = {k: b["profiling"][k] - value for k, value in a["profiling"].items()}
    def families(domain):
        return {f["kernel"]: f for f in domain["compute"]}
    old, new = families(a), families(b)
    rows = []
    for key in sorted(set(old) | set(new)):
        first, last = old.get(key, {}), new.get(key, {})
        rows.append(dict(kernel=key, calls_before=first.get("calls", 0),
                         calls_after=last.get("calls", 0),
                         delta_outside_comm_ms=last.get("outside_comm_ms", 0) - first.get("outside_comm_ms", 0)))
    rows.sort(key=lambda r: -abs(r["delta_outside_comm_ms"]))
    return dict(delta_ms=delta, families=rows,
                collectives=collective_changes(a["communication"], b["communication"]),
                grew=[k for k in ("compute_ms", "exposed_ms", "free_ms") if delta[k] > 0],
                coverage_known=all(scan.get("scan_coverage", {}).get("truncated") is False
                                   for scan in (before, after)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan", type=Path)
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--before", type=Path, help="compare the same rank before this trial")
    args = parser.parse_args()
    scan = json.loads(args.scan.read_text())
    result = plan(scan, json.loads(args.ledger.read_text()) if args.ledger else {})
    if args.before:
        result["comparison"] = compare(json.loads(args.before.read_text()), scan)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
