"""Keep single-call reviews and proposal targeting consistent in both training loops."""
import json

from candidates import is_allreduce
from plan_round import follow_up, long_call_queue
from training_gate import require


def track_calls(previous, audit, reviews, tag):
    """Compare with the actual parent, not a rejected sibling or another rank."""
    def key(row):
        return json.dumps(row["signature"], sort_keys=True)
    old = {}
    for row in previous.get("watch", []) + previous.get("follow_up", []):
        if row["priority"] == "primary":
            old[key(row)] = row
    current = follow_up(audit, reviews)
    for row in current:
        row["profile"] = tag
        if key(row) in old:
            row["previous_profile"] = old[key(row)]["profile"]
    # Absence can mean a changed shape, timing or load. Keep a reminder per bucket.
    seen = {key(row) for row in follow_up(audit, [])}
    watch = [dict(row, status="not_observed") for k, row in old.items() if k not in seen]
    return dict(follow_up=current, watch=watch)


def bind_calls(proposal, compute_units, rows):
    """Connect actionable diagnoses to proposed experiments or a documented deferral."""
    by_id = {row["id"]: row for row in rows}
    required = {k for k, row in by_id.items()
                if row["priority"] == "primary" and row["status"] == "candidate"}
    covered = set()
    direct = "config" in proposal and "units" not in proposal and not proposal.get("exhausted")
    system = [proposal] if direct else ([] if proposal.get("exhausted") else proposal.get("units", []))
    for unit in system + compute_units:
        ids = unit.get("long_call_ids", [])
        require(isinstance(ids, list) and all(k in by_id for k in ids), "unknown long-call target")
        if ids and all(by_id[k]["priority"] == "later" for k in ids):
            unit["op"] = "AllReduce"
        if not is_allreduce(unit.get("op")) and unit.get("local_checks") is True:
            covered.update(ids)
    for row in proposal.get("deferred_long_calls", []):
        ids = row.get("ids")
        require(isinstance(ids, list) and ids and set(ids) <= required and row.get("reason")
                and row.get("evidence"), "invalid long-call deferral")
        covered.update(ids)
    require(required <= covered, "unassigned primary long-call candidate")


def invalidate(directory, history):
    # Resume only the incomplete analysis. Never charge another measurement.
    invalid = directory / (history[-1] + ".result.json")
    invalid.replace(invalid.with_suffix(".incomplete.json"))


def review_capture(call, directory, history, records, protocol, queue, scan, record, config, parent):
    audit = scan.get("long_calls")
    if audit is None:
        if "families" in scan.get("scan_coverage", {}) and protocol:
            raise ValueError("rescan native DB for single calls >=100 ms")
        return
    tag = record["run_tag"]
    prior = records.get(parent, {})
    reviews = []
    if audit["events"]:
        extra = {}
        if protocol >= 2:
            extra = dict(review_order=queue["pending_long_calls"],
                         previous=prior.get("follow_up", []) + prior.get("watch", []))
        result = call("long_call_review", profile=tag, config=config,
                      optimizer_step=record.get("profiled_optimizer_step"), audit=audit, **extra)
        try:
            require(result.get("profile") == tag, "wrong long-call profile")
            reviews = result.get("reviews")
            require(isinstance(reviews, list), "missing long-call reviews")
            _, todo = long_call_queue(audit, queue["domains"]["compute"], reviews)
            require(not todo, "incomplete long-call review")
        except ValueError:
            invalidate(directory, history)
            raise
    records[tag] = dict(counts=audit["counts"], reviews=reviews)
    if protocol >= 2:
        records[tag].update(track_calls(prior, audit, reviews, tag))
    return records[tag]
