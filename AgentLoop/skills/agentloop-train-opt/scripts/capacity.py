"""Early EP/SP capacity search. Derive targets from the run, not an adapter wishlist."""
from math import prod
from training_gate import number, require
from layout import check_recovery

REMEDIES = ["offload", "chunking", "recompute", "prefetch"]


def estimate(record, target, policy):
    """Peak delta for the live (not total allocated) working set, in MiB."""
    mesh = record["mesh"]
    sp, ep = mesh.get("sp", 1), mesh.get("ep", 1)
    room = policy["hbm_limit_mib"] - record["hbm_max_mib"]
    s, e = sp / target["sp"], ep / target["ep"]
    result = dict(target=target, headroom_mib=room, sequence_factor=s, expert_factor=e)
    if s > 1:
        result["sequence_live_ceiling_mib_if_other_costs_fixed"] = room / (s - 1)
    if e > 1:
        result["expert_live_ceiling_mib_if_other_costs_fixed"] = room / (e - 1)
    length = policy.get("sequence_length")
    if length and length % target["sp"] == 0:
        result["local_tokens_per_sequence"] = length // target["sp"]
    # Do not multiply the sharded optimizer and weights by SP, or charge offloaded bytes twice.
    model = record.get("capacity_model", {})
    if record.get("live_sets"):
        phases = []
        for row in record["live_sets"]:
            live = {"fixed":0, "sp":0, "ep":0, "sp_ep":0}
            keys = set()
            for x in row["allocations"]:
                if x.get("device") == "cpu":
                    continue
                # The adapter records each storage once, even when many views alias it.
                require(x["storage"] not in keys and x["scale"] in live, "duplicate or unknown active storage")
                keys.add(x["storage"])
                dims = [*x["shape"], x["itemsize"], x.get("copies", 1)]
                require(all(type(v) is int and v > 0 for v in dims), "invalid live tensor shape")
                live[x["scale"]] += prod(dims)/2**20
            hbm = number(row["hbm_mib"])
            require(sum(live.values()) <= hbm and row["evidence"], "inconsistent live set")
            value = hbm + live["sp"]*(s-1) + live["ep"]*(e-1) + live["sp_ep"]*(s*e-1)
            phases.append(dict(phase=row["phase"], rank=row["rank"], estimated_mib=value,
                               live_mib=live, evidence=row["evidence"]))
        result.update(estimated_mib=max(record["hbm_max_mib"], max(p["estimated_mib"] for p in phases)),
                      phases=phases)
    elif model:
        require(model.get("evidence"), "live set estimate needs evidence")
        seq, exp = (number(model[k]) for k in ("sequence_live_mib", "expert_live_mib"))
        require(seq+exp <= record["hbm_max_mib"], "overlapping memory components")
        result.update(estimated_mib=record["hbm_max_mib"] + seq*(s-1) + exp*(e-1),
                      model_evidence=model["evidence"])
    else:
        result["estimate_kind"] = "break_even_only"
    return result


def ladder(record, policy):
    mesh = record.get("mesh") or {"sp": record.get("mesh_sp", 1)}
    require(isinstance(mesh, dict), "need actual mesh")
    axes = ("ep", "sp")
    locked = policy.get("locked_axes", {})
    require(isinstance(locked, dict) and all(isinstance(v, str) and v.strip() for v in locked.values()),
            "explain explicit axis locks")
    sizes = {a: mesh.get(a, 1) for a in axes}
    world = policy["world_size"]
    require(all(type(v) is int and 1 <= v <= world for v in sizes.values()), "invalid degree")
    def degrees(a):
        if a in locked:
            return [sizes[a]]
        return [v for v in range(1, sizes[a]+1) if world % v == 0]
    plans = [estimate(dict(record, mesh=mesh), dict(ep=e, sp=s), policy)
             for e in degrees("ep") for s in degrees("sp") if (e,s) != (sizes["ep"],sizes["sp"])]
    # Try a predicted fit before riskier reductions. Estimates alone never exclude a layout.
    return sorted(plans, key=lambda r: (r.get("estimated_mib", 0) > policy["hbm_limit_mib"],
                                        r["target"]["ep"], r["target"]["sp"]))


def validate_probe(answer, target, control, config, policy):
    """Smoke tests cannot enter the timed comparison or become a numerical anchor."""
    status = answer.get("status")
    require(status in ("fit", "oom", "over_limit", "incompatible", "rejected", "blocked")
            and answer.get("evidence") and answer.get("target") == target, "invalid capacity probe")
    if status in ("blocked", "incompatible", "rejected"):
        require(answer.get("reason"), "explain blocked target")
        return status
    if status == "oom":
        require(answer.get("phase") and type(answer.get("rank")) is int
                and 0 <= answer["rank"] < policy["world_size"], "missing OOM location")
        return status
    peak = number(answer["hbm_max_mib"])
    require(peak > 0, "missing HBM peak")
    if peak > policy["hbm_limit_mib"]:
        return "over_limit"
    require(status == "fit" and answer.get("updates", 0) >= 2
            and answer.get("ranks") == policy["world_size"]
            and all(answer.get(k) is True for k in ("batch_verified", "local_checks", "first_update_verified"))
            and answer.get("batch_evidence") and answer.get("parallel_evidence"),
            "incomplete capacity or numerical checks")
    mesh = answer["mesh"]
    require(all(mesh.get(k) == v for k,v in target.items())
            and all(mesh.get(k) == v for k,v in control.get("mesh", {}).items()
                    if k in ("ple", "cp", "tp", "pp")), "capacity probe ran wrong layout")
    require(isinstance(answer["config"], dict) and answer["config"] != config, "missing effective config")
    check_recovery(dict(config=answer["config"], reason="capacity screen",
                        coupling_reason="simple anchor, no single-axis attribution"), config, policy)
    return status


def search(call, record, config, policy, can_probe, consume, log):
    """An adapter executes one specified target. It never selects the next degree."""
    for plan in ladder(record, policy):
        target = plan["target"]
        for mode in ("simple", "rescue"):
            if not can_probe():
                return "CAPACITY_BUDGET"
            row = call("capacity_probe", profile=record["run_tag"], config=config,
                       source_mesh=record.get("mesh", {"sp": record.get("mesh_sp")}),
                       target=target, estimate=plan, mode=mode, minimum_updates=2,
                       memory_options=REMEDIES, hbm_limit_mib=policy["hbm_limit_mib"],
                       world_size=policy["world_size"], previous=log[-1] if mode=="rescue" else None)
            status = validate_probe(row, target, record, config, policy)
            log.append(dict(mode=mode, estimate=plan, result=row, status=status))
            if status == "blocked":
                return "CAPACITY_BLOCKED"
            if status == "incompatible":
                break
            consume()
            if status == "rejected":
                break
            if status == "fit":
                return dict(status="trial", profile=record["run_tag"], target=target, config=row["config"],
                            local_checks=True, comparison=dict(kind="combined"),
                            batch_evidence=row["batch_evidence"], memory_evidence=row["evidence"],
                            parallel_evidence=row["parallel_evidence"], reason="simpler measured capacity anchor")
            if all(row.get("memory_checks", {}).get(k) for k in REMEDIES):
                break
            if mode == "rescue":
                return "CAPACITY_BLOCKED"
    return None
