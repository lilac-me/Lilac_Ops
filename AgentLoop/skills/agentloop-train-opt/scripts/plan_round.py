"""Build a domain queue from one native scan, with explicit handling of every branch."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from host_review import host_checks, host_review, memory_evidence
from candidates import is_allreduce


def dispatch(domains):
    """Priority of investigations. Durations from different views are not additive."""
    items = host_checks(domains["memory"])
    def add(skill, kind, ms, source, followup, **details):
        if not math.isfinite(ms) or ms < 0:
            raise ValueError(f"invalid exposure for {source}")
        if ms:
            items.append(dict(skill="agentloop-train-" + skill, kind=kind,
                              observed_ms=ms, source=source, check=followup, **details))

    for i, family in enumerate(domains["compute"]):
        shapes = family["top_shapes"]
        hosts = family["hosts"] or {}
        covered = hosts.get("statuses", {}).get("linked", 0)
        if covered != family["calls"]:
            add("profiling", "host_attribution", family["outside_comm_ms"], f"compute[{i}]",
                "resolve missing or ambiguous Host links before a rewrite")
        # A skewed duration distribution is a prompt to check independence, not proof
        # of idle cores. Keep the ordinary kernel route even without timing or Host links.
        cpu = any(x.get("task_type") == "AI_CPU" for x in shapes)
        if not cpu and covered == family["calls"] and (family.get("streams") or {}).get("peak") == 1:
            for j, group in enumerate(hosts.get("groups", [])):
                if (group.get("backward_context") and group["calls"] > 1
                        and group.get("p50_ms", 0) > 0 and group.get("p95_ms", 0) >= 2 * group["p50_ms"]
                        and group.get("union_ms_without_communication", 0) > 0):
                    add("compute", "serial_backward", group["union_ms_without_communication"], f"compute[{i}]",
                        "check independent writes, skew, reduction order and memory before a stream sweep",
                        host_group=j)
        if cpu:
            kind = "host_fallback"
        elif any(x.get("dense_mnk") for x in shapes):
            kind = "dense_math"
        else:
            kind = "kernel_family"
        add("compute", kind, family["outside_comm_ms"], f"compute[{i}]",
            "verify dispatch, source language, dependency chain and attainable speed")
    for i, collective in enumerate(domains["communication"]):
        source = f"communication[{i}]"
        if collective.get("event_ms") is not None:
            add("communication", "collective_absolute", collective["event_ms"], source,
                "check per-call tails, ordered layer drift, transit, peer wait and actual dispatch",
                **{k: collective.get(k) for k in ("calls", "p50_ms", "p95_ms", "max_ms",
                                                    "tail_minus_head_ms", "timing_matches", "scheduler_matches")})
        else:
            items.append(dict(skill="agentloop-train-profiling", kind="missing_collective_time",
                              observed_ms=0, source=source, check="rescan absolute communication times"))
        add("communication", "collective", collective["event_ms_without_compute"],
            source, "map process group, producer and waiting peers")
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


def check_window(scan, row):
    steps = scan.get("steps")
    if steps is not None and (len(steps) != 1 or str(steps[0]["id"]) != str(row.get("Step"))):
        raise ValueError("DB and CSV must describe the same single step")
    native = scan.get("native_window")
    if not native:
        return
    if native["device"] is not None and str(native["device"]) != str(row.get("Device_id")):
        raise ValueError("different DB and CSV devices")
    for key in ("Computing", "Communication", "Communication(Not Overlapped)", "Free"):
        if not math.isclose(float(row[key]), native["totals_us"][key], rel_tol=0, abs_tol=1):
            raise ValueError(f"different DB and CSV windows for {key}")


def communication_order(rows):
    """Indexes into domains.communication. Never fold missing times into zero."""
    return {k: sorted((i for i, r in enumerate(rows) if r.get(k) is not None),
                      key=lambda i: -rows[i][k])
            for k in ("event_ms", "event_ms_without_compute", "p95_ms", "max_ms", "tail_minus_head_ms")}


def compute_order(rows):
    """Independent coverage of busy, exposed and backward work, without name filters."""
    def order(metric):
        values = {}
        for i, row in enumerate(rows):
            v = metric(row)
            if v is not None:
                if not math.isfinite(v) or v < 0:
                    raise ValueError("invalid compute duration")
                if v:
                    values[i] = v
        return sorted(values, key=values.get, reverse=True)

    def backward(row):
        # Host groups may overlap. Rank by the largest group, never add their times.
        groups = (row["hosts"] or {}).get("groups", [])
        return max((g.get("union_ms", g.get("union_ms_without_communication", 0))
                    for g in groups if g.get("backward_context")), default=0)

    queues = dict(union_ms=order(lambda x: x["union_ms"] if x["union_ms"] is not None else x["event_ms"]),
                  outside_comm_ms=order(lambda x: x["outside_comm_ms"]),
                  backward_ms=order(backward))
    queues["review"] = list(dict.fromkeys(i for indices in queues.values() for i in indices[:5]))
    return queues


def long_call_queue(audit, families, reviews):
    """Force coverage outside top-k. One diagnosis can cover several named events."""
    events = audit["events"]
    ids = {row["id"] for row in events}
    if (len(ids) != len(events) or audit["threshold_ns"] != 100_000_000
            or Counter(row["kind"] for row in events) != Counter(audit["counts"])):
        raise ValueError("invalid long-call audit")
    lookup = {row["kernel"]: i for i, row in enumerate(families)}
    required = []
    work = []
    seen = set()
    for review in reviews:
        keys = review.get("ids")
        if (not isinstance(keys, list) or not keys or len(set(keys)) != len(keys)
                or set(keys) - ids or seen.intersection(keys)):
            raise ValueError("unknown or duplicate long-call IDs")
        if (review.get("status") not in ("candidate", "explained", "blocked")
                or any(not isinstance(review.get(k), str) or not review[k].strip()
                       for k in ("cause", "evidence", "opportunity", "next_test"))):
            raise ValueError("missing long-call diagnosis, opportunity or next test")
        seen.update(keys)
    for i, event in enumerate(events):
        kind = event["kind"]
        if kind == "compute":
            required.append(lookup[event["name"]])
        if event["id"] in seen:
            continue
        check = {
            "compute": "trace Host and device implementation, dependency, exact rewrite and validation",
            "communication": "separate wait from transit, align peer arrivals, test the producer",
            "scheduler": "link the enclosing collective, inspect overlap, never add scheduler time",
        }[kind]
        skill = "compute" if kind == "compute" else "communication"
        work.append(dict(kind="long_call", observed_ms=event["wall_ms"], event_id=event["id"],
                         source=f"long_calls.events[{i}]", skill="agentloop-train-" + skill,
                         check=check, mandatory=True))
    return list(dict.fromkeys(required)), work


def priority(event):
    if event["kind"] == "compute":
        return "primary"
    parent = event.get("parent") or {}
    op = parent.get("name") or event.get("op") or event["name"]
    if is_allreduce(op):
        return "later"
    return "support" if event["kind"] == "scheduler" else "primary"


def follow_up(audit, reviews):
    """Keep unresolved occurrences after mandatory review. Never sum nested events."""
    by_id = {key: r for r in reviews for key in r["ids"]}
    rows = []
    for e in audit["events"]:
        r = by_id.get(e["id"], {})
        if r.get("status") == "explained":
            continue
        keys = ("rank", "kind", "dtype")
        if e["kind"] == "communication":
            keys += ("op", "group", "ranks", "elements")
        else:
            keys += ("name", "engine", "input_shapes")
        signature = {k: e[k] for k in keys if k in e}
        if "op" not in signature:
            signature["name"] = e["name"]
        rows.append(dict(id=e["id"], priority=priority(e), signature=signature,
                         wall_ms=e["wall_ms"], status=r.get("status", "pending"),
                         next_test=r.get("next_test")))
    return sorted(rows, key=lambda x: ("primary", "support", "later").index(x["priority"]))


def plan(scan, ledger, *, prioritize=True):
    if scan.get("scan_coverage", {}).get("truncated"):
        raise ValueError("preview only: rescan without --limit")
    rows = scan["native_step_trace_time_us"]
    if len(rows) != 1:
        raise ValueError("provide a scan of one complete optimizer step")
    row = rows[0]
    check_window(scan, row)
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
                         event_ms=x.get("event_ms"), union_ms=x.get("union_ms"), streams=x.get("streams"),
                         top_shapes=[{k: v for k, v in row.items() if k != "hosts"}
                                     for row in x.get("top_shape_buckets", [])])
                    for x in families],
        "communication": comms,
        "parallel": dict(groups=sorted({(c["group"], c["ranks"]) for c in comms}),
                         check="map to actual mesh, reconcile global tokens and reductions"),
        "free": dict(buckets=scan["free_buckets"], launch=scan["medium_gap_next_launch"],
                     long_gap_context=scan.get("long_gap_context", []),
                     all_launches=scan.get("gap_next_launch", {"0.1–1 ms": scan["medium_gap_next_launch"]})),
        "memory": memory_evidence(scan),
    }
    order = compute_order(domains["compute"])
    audit = scan.get("long_calls")
    mandatory = []
    if audit is not None:
        required, mandatory = long_call_queue(audit, domains["compute"], ledger.get("long_call_reviews", []))
        order["long_calls"] = required
        order["review"] = list(dict.fromkeys(required + order["review"]))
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
        "DIAGNOSTIC_ONLY": "REPLAN_WITH_RELEASE_BLOCKED",
        "TARGET_MISSED": "REPLAN_FROM_BEST_EVIDENCE",
        "COMPUTE_TARGET_MISSED": "REDUCE_EXPOSED_AND_FREE",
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
        if compute and not order["review"]:
            action = "NEEDS_COMPUTE_SCAN"
        elif order["review"] and decisions["compute"]["state"] != "tested":
            action = "REVIEW_COMPUTE"
        else:
            action = "NEXT_ROUND" if ledger.get("remaining") is not False else "DONE"
    contrast = ledger.get("contrast")
    if (state == "ACCURACY_FAILED" and contrast and contrast.get("mesh_changed")
            and not ledger.get("budget_exhausted")):
        action = contrast["check"]
    if mandatory and action in ("DONE", "NEXT_ROUND"):
        action = "REVIEW_LONG_CALLS"
    result = dict(domains=domains, action=action, pending=pending, decisions=decisions, contrast=contrast,
                  compute_order=order, communication_order=communication_order(comms),
                  worklist=mandatory + dispatch(domains))
    if audit is not None:
        result["long_calls"] = audit
        result["pending_long_calls"] = [item["event_id"] for item in mandatory]
    if prioritize:
        # Keep raw measurement rankings and event order intact for forensic use.
        tiers = {f"communication[{i}]": 3 for i, row in enumerate(comms) if is_allreduce(row.get("op"))}
        if audit is not None:
            follow = follow_up(audit, ledger.get("long_call_reviews", []))
            result["long_call_follow_up"] = follow
            result["pending_long_calls"] = [r["id"] for r in follow if r["status"] == "pending"]
            tiers.update({f"long_calls.events[{i}]": {"primary": 0, "support": 1, "later": 3}[priority(e)]
                          for i, e in enumerate(audit["events"])})
            if action == "DONE" and any(r["priority"] == "primary" and r["status"] == "candidate"
                                        for r in follow):
                result["action"] = "FOLLOW_UP_LONG_CALLS"
        result["worklist"].sort(key=lambda x: tiers.get(x["source"], 2))
    return result


def collective_changes(before, after):
    """Match only exact profiler buckets. Verify group membership with the launcher."""
    def index(rows):
        result = {}
        for row in rows:
            fields = ("op", "group", "ranks", "elements", "dtype", "calls")
            if any(row.get(k) is None for k in fields):
                return None
            hosts = row.get("hosts") or {}
            key = tuple(row[k] for k in fields[:-1]) + (row.get("algorithm"),)
            if key in result:
                raise ValueError("duplicate collective bucket")
            result[key] = dict(calls=row["calls"], linked=hosts.get("statuses", {}).get("linked", 0),
                               chains=[dict(chain=g["sample_host_chain"], calls=g["calls"])
                                       for g in hosts.get("groups", [])],
                               exposed_ms=row["event_ms_without_compute"],
                               **{k: row.get(k) for k in ("event_ms", "p50_ms", "p95_ms", "max_ms",
                                                         "transit_ms", "wait_ms", "sync_ms", "timing_matches",
                                                         "scheduler_matches", "scheduler_kernels", "dispatch_paths")})
        return result
    a, b = index(before), index(after)
    if a is None or b is None:
        return dict(complete=False, buckets=[])
    buckets = []
    for key in sorted(set(a) | set(b), key=str):
        op, group, ranks, count, dtype, algorithm = key
        old, new = a.get(key), b.get(key)
        delta = {}
        if old and new:
            for k in ("calls", "event_ms", "exposed_ms", "p50_ms", "p95_ms", "max_ms",
                      "transit_ms", "wait_ms", "sync_ms"):
                if old[k] is not None and new[k] is not None:
                    delta[k] = new[k] - old[k]
        grew = [k for k in ("event_ms", "p50_ms", "p95_ms", "max_ms") if delta.get(k, 0) > 0]
        buckets.append(dict(op=op, group=group, ranks=ranks, elements=count, dtype=dtype,
                            algorithm=algorithm, before=old, after=new, delta=delta, absolute_grew=grew,
                            review=bool(grew or not old or not new or "event_ms" not in delta
                                        or delta.get("exposed_ms", 0) > 0 or delta.get("calls", 0)
                                        or old["dispatch_paths"] != new["dispatch_paths"])))
    return dict(complete=True, buckets=buckets)


def shape_counts(scan):
    """Compare the full device workload, including rare shapes outside the preview."""
    keys = ("input_shapes", "input_dtypes", "input_formats", "output_shapes",
            "output_dtypes", "output_formats", "task_type", "block_num")
    counts = defaultdict(Counter)
    incomplete = set()
    for row in scan.get("hotspots", []):
        key = tuple(row.get(k) for k in keys)
        if any(v in (None, "", "N/A") for v in key):
            incomplete.add(row["kernel"])
        counts[row["kernel"]][key] += row["calls"]
    return {k: v for k, v in counts.items() if k not in incomplete}


def stream_change(first, last, left_counts, right_counts, complete):
    a, b = first.get("streams"), last.get("streams")
    same_work = bool(complete and left_counts and left_counts == right_counts
                     and sum(left_counts.values()) == first.get("calls") == last.get("calls"))
    result = dict(before=a, after=b, same_work=same_work, overlap_verified=False)
    if not a or not b:
        return result
    result.update(delta_event_ms=last["event_ms"] - first["event_ms"],
                  delta_union_ms=last["union_ms"] - first["union_ms"])
    linked = all((f.get("hosts") or {}).get("statuses", {}).get("linked") == f.get("calls")
                 for f in (first, last))
    result["overlap_verified"] = (same_work and linked and b["peak"] > 1
                                  and b["concurrent_ms"] > a["concurrent_ms"]
                                  and result["delta_union_ms"] < 0)
    return result


def compare(before, after, *, same_optimizer_step=True):
    """Track changes to the same rank's decomposition separately from training time."""
    a, b = (plan(scan, {})["domains"] for scan in (before, after))
    left, right = (scan["native_step_trace_time_us"][0] for scan in (before, after))
    if left.get("Device_id") != right.get("Device_id"):
        raise ValueError("different profile devices")
    windows = [scan.get("native_window", {}) for scan in (before, after)]
    if left.get("Step") != right.get("Step"):
        raise ValueError("different profile steps")
    ranks = [w.get("rank") for w in windows]
    if None not in ranks and ranks[0] != ranks[1]:
        raise ValueError("different profile ranks")
    matched_window = same_optimizer_step and all(scan.get("steps") and w.get("compute_in_step") is True
                         and isinstance(w.get("rank"), int) and w["rank"] >= 0
                         and w.get("device") is not None and w.get("totals_us")
                         for scan, w in zip((before, after), windows))
    delta = {k: b["profiling"][k] - value for k, value in a["profiling"].items()}
    def families(domain):
        return {f["kernel"]: f for f in domain["compute"]}
    old, new = families(a), families(b)
    shapes_a, shapes_b = shape_counts(before), shape_counts(after)
    complete = all(scan.get("scan_coverage", {}).get("truncated") is False for scan in (before, after))
    rows = []
    for key in sorted(set(old) | set(new)):
        first, last = old.get(key, {}), new.get(key, {})
        change = stream_change(first, last, shapes_a.get(key), shapes_b.get(key), complete and matched_window)
        rows.append(dict(kernel=key, calls_before=first.get("calls", 0),
                         calls_after=last.get("calls", 0),
                         concurrency=change,
                         delta_outside_comm_ms=last.get("outside_comm_ms", 0) - first.get("outside_comm_ms", 0)))
    rows.sort(key=lambda r: -abs(r["delta_outside_comm_ms"]))
    result = dict(delta_ms=delta, families=rows,
                  collectives=collective_changes(a["communication"], b["communication"]),
                  grew=[k for k in ("compute_ms", "comm_ms", "exposed_ms", "free_ms") if delta[k] > 0],
                  coverage_known=complete, matched_window=matched_window)
    if "long_calls" in before and "long_calls" in after:
        result["long_calls"] = {
            side: {key: scan["long_calls"][key] for key in ("counts", "primary_union_ms", "scheduler_union_ms")}
            for side, scan in (("before", before), ("after", after))}
    # Preserve the serialized request schema when resuming legacy scans.
    if any("host_memory" in scan or "host_pools" in scan for scan in (before, after)):
        result["host_review"] = host_review(a["memory"], b["memory"], delta, matched_window)
    return result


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
    if "long_calls" not in result:
        result["long_calls_missing"] = "Rescan the native DB. Aggregated rankings cannot certify single calls."
        if result["action"] in ("DONE", "NEXT_ROUND"):
            result["action"] = "NEEDS_NATIVE_SCAN"
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
