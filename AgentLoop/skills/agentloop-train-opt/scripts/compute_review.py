"""Bind operator investigations to a measured profile and its exact starting config."""
from candidates import choose, is_allreduce
from training_gate import require


def review(call, queue, tag, config, remaining, trials):
    indices = queue["compute_order"]["review"]
    if not indices:
        return dict(profile=tag, units=[], blocked=[], request=None,
                    missing_scan=queue["domains"]["profiling"]["compute_ms"] > 0)
    families = queue["domains"]["compute"]
    extra = {}
    if queue.get("long_call_follow_up"):
        extra["long_call_follow_up"] = [r for r in queue["long_call_follow_up"]
                                       if r["signature"]["kind"] == "compute"]
    result = call("compute", profile=tag, config=config, remaining=remaining,
                  skill="agentloop-train-compute", order=queue["compute_order"],
                  profiling=queue["domains"]["profiling"],
                  families=[dict(index=i, **families[i]) for i in indices], trials=trials, **extra)
    require(result.get("profile") == tag, "wrong compute profile")
    units = result.get("units", [])
    require(isinstance(units, list), "compute units must be a list")
    linked, seen, blocked = set(), set(), []
    for row in result.get("reviews", []):
        i = row.get("index")
        require(type(i) is int and i in indices and i not in seen, "wrong compute index")
        seen.add(i)
        require(row.get("kernel") == families[i]["kernel"], "wrong compute family")
        require(row.get("route") in ("triton", "ascendc", "native", "graph", "unknown")
                and row.get("reason") and row.get("evidence"), "missing compute evidence")
        status = row.get("status")
        require(status in ("candidate", "excluded", "blocked"), "unresolved compute review")
        if status == "candidate":
            require(row["route"] != "unknown" and row.get("unit"), "missing compute route or unit")
            linked.add(row["unit"])
        elif status == "blocked":
            blocked.append(i)
    require(seen == set(indices), "incomplete compute review")
    require(linked == {u["id"] for u in units}, "unmatched compute units")
    for u in units:
        require(u.get("forecast") and u.get("rollback") and choose([u], config, []),
                "compute candidate needs forecast, rollback and passed local checks")
    return dict(profile=tag, units=units, blocked=blocked, missing_scan=False)


def combine(proposal, audit, config, trials):
    """A systems-only stop cannot discard an untried, locally verified operator."""
    units = audit["units"]
    direct = not proposal.get("exhausted") and "units" not in proposal and "config" in proposal
    if direct:
        target = proposal["config"]
        repeated = target == config or any(t["config"] == target for t in trials)
        if not repeated:
            # Do not allow a direct proposal to bypass per-unit dispatch checks.
            require(not any(all(k in target and target[k] == v for k, v in u["changes"].items())
                            for u in units), "submit compute combinations as compatible units")
            if not is_allreduce(proposal.get("op")) or not choose(units, config, trials):
                return proposal, []
    system = [] if proposal.get("exhausted") or direct else proposal.get("units", [])
    selected = choose(system + units, config, trials)
    if selected is None:
        return None, []
    return dict(proposal, units=system + units, config=selected["config"], local_checks=True), selected["units"]


def missing_dispatch(selected, verification):
    """A general dispatch flag does not show that a new path ran instead of its fallback."""
    records = verification.get("compute_dispatch", {})
    def proven(uid):
        row = records.get(uid, {})
        return type(row.get("hits")) is int and row["hits"] > 0 and row.get("evidence")
    return [uid for uid in selected if not proven(uid)]
