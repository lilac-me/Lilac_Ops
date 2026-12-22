"""Capacity comes before kernel choice. Only the adapter knows legal parallel layouts."""
from training_gate import require


SEARCH = dict(
    baseline="simplest_feasible",
    check_before_adding_axes=["offload", "chunking", "recompute", "prefetch"],
    compare=["exposed_ms", "comm_ms", "compute_ms", "free_ms"],
    objective="mean_complete_step_ms",
    tie_break="prefer_simpler_within_noise",
    protocol="agentloop-train-parallel/references/layout-search.md",
)


def comparison(choice, config):
    """Validate the declared intervention, not inferred or derived mesh dimensions."""
    spec = choice.get("comparison", {})
    require(isinstance(spec, dict), "invalid comparison")
    kind = spec.get("kind")
    require(kind in ("single_axis", "capacity", "combined", "retuned"), "missing layout comparison kind")
    if kind != "single_axis":
        return dict(kind=kind)
    axis = spec.get("axis")
    require(isinstance(axis, str) and axis.strip(), "missing parallel axis")
    derived = spec.get("derived_axes", [])
    require(isinstance(derived, list) and all(isinstance(k, str) and k.strip() for k in derived)
            and len(set(derived)) == len(derived) and axis not in derived, "invalid derived axes")
    require(all(isinstance(spec.get(k), str) and spec[k].strip()
                for k in ("baseline", "offload", "chunking", "hypothesis")),
            "single-axis test needs simple baseline, memory alternatives and hypothesis")
    after = choice["config"]
    changed = sorted(k for k in config.keys() | after.keys()
                     if k not in config or k not in after or config[k] != after[k])
    require(len(changed) == 1, "multiple independent overrides require combined comparison")
    return dict(spec, override=changed[0])


def actual_comparison(spec, before, after):
    """Limit single-axis attribution to verified runtime changes on a named mesh."""
    if spec["kind"] != "single_axis":
        return dict(spec)
    axis = spec["axis"]

    def mesh(record):
        return record.get("mesh") or {"sp": record.get("mesh_sp")}

    a, b = mesh(before), mesh(after)
    require(isinstance(a, dict) and isinstance(b, dict), "mesh must list effective axes")
    changed = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    declared = [axis] + spec.get("derived_axes", [])
    missing = [k for k in declared if a.get(k) is None or b.get(k) is None]
    return dict(spec, mesh_before=a, mesh_after=b, changed_axes=changed, missing_axes=missing,
                axis_observed=axis not in missing and axis in changed,
                extra_axes=[k for k in changed if k != axis and k not in spec.get("derived_axes", [])])


def check_recovery(choice, config, policy):
    """Check explicit overrides. Effective batch and mesh still need runtime evidence."""
    after = choice["config"]
    for key, target in (("sequence_length", "sequence_length"), ("max_seq_len", "sequence_length"),
                        ("global_batch_size", "padded_global_batch_size"), ("gbs", "padded_global_batch_size"),
                        ("padded_global_batch_size", "padded_global_batch_size"),
                        ("world_size", "world_size")):
        if target in policy and key in after:
            require(after[key] == policy[target], "capacity recovery changes frozen " + key)
    axes = ("sp", "ep", "tp", "pp", "cp")
    changed = [key for key in axes if config.get(key, 1) != after.get(key, 1)]
    if len(changed) > 1:
        require(isinstance(choice.get("coupling_reason"), str) and choice["coupling_reason"].strip(),
                "recover one independent axis at a time or explain coupled axes")
    if changed and "padded_global_batch_size" in policy:
        require(isinstance(choice.get("reason"), str) and choice["reason"].strip(),
                "explain memory alternatives and additional partition")


def assess(call, config, failures, trials, remaining, policy, record=None, queue=None, proactive=True, probes=None):
    recovering = record is None
    context = {}
    if not recovering:
        context = dict(profile=record["run_tag"], mesh=record.get("mesh", record.get("mesh_sp")),
                       hbm_max_mib=record["hbm_max_mib"],
                       headroom_mib=policy["hbm_limit_mib"] - record["hbm_max_mib"],
                       reserved_bytes=record["max_peak_reserved_bytes"],
                       domains=queue["domains"])
    pending = smaller_meshes(record, trials, policy["world_size"]) if proactive and not recovering else []
    if probes:
        context["capacity_probes"] = probes
    if pending:
        context["simpler_meshes"] = pending
    choice = call("layout", mode="recover" if recovering else "review", config=config,
                  failures=failures, trials=trials, remaining=remaining,
                  search=SEARCH, hbm_limit_mib=policy["hbm_limit_mib"], **context)
    require(choice.get("memory_evidence") and choice.get("parallel_evidence") and choice.get("reason"),
            "memory and parallel review required")
    if not recovering:
        require(choice.get("profile") == record["run_tag"], "stale layout evidence")
    if (pending and remaining and choice.get("status") == "trial"
            and choice.get("target") not in pending):
        # A different intervention may be reconsidered once the lower-degree frontier is covered.
        context["deferred_trial"] = choice
        choice = dict(choice, status="ready")
    if pending and choice.get("status") == "ready" and remaining:
        choice = resolve_probes(choice, pending)
        if choice.get("status") == "blocked" and choice.get("unresolved"):
            # Don't let a generic ready or FSDP-only answer silently end the search.
            pending = choice["unresolved"]
            context["simpler_meshes"] = pending
            choice = call("layout", mode="simplify", config=config, failures=failures, trials=trials,
                          remaining=remaining, search=SEARCH, hbm_limit_mib=policy["hbm_limit_mib"],
                          **context)
            require(choice.get("profile") == record["run_tag"] and choice.get("reason")
                    and choice.get("memory_evidence") and choice.get("parallel_evidence"),
                    "simplification needs current layout and memory evidence")
            if choice.get("status") == "ready":
                choice = resolve_probes(choice, pending)
    status = choice.get("status")
    require(status in ("ready", "trial", "blocked"), "invalid layout status")
    if status == "ready":
        require(not recovering, "unsafe configuration cannot be ready")
    if status == "trial":
        require(isinstance(choice.get("config"), dict) and choice["config"] != config
                and choice.get("local_checks") is True, "missing validated layout change")
        if recovering:
            check_recovery(choice, config, policy)
        choice["comparison"] = (dict(kind="capacity") if recovering else comparison(choice, config))
        if pending and remaining:
            target = choice.get("target")
            require(target in pending and all(type(v) is int for v in target.values())
                    and isinstance(choice.get("batch_evidence"), str) and choice["batch_evidence"].strip(),
                    "missing smaller mesh target or batch evidence")
            spec = choice["comparison"]
            if spec["kind"] == "single_axis":
                require(list(target) == [spec["axis"]], "wrong simplification axis")
            else:
                require(spec["kind"] in ("combined", "retuned"), "unverified layout intervention")
            check_recovery(dict(choice, coupling_reason=choice["reason"]), config, policy)
    return choice


def smaller_meshes(record, trials, world):
    """Suggest actual degrees, never assume how a trainer spells a config override."""
    mesh = record.get("mesh") or {"sp": record["mesh_sp"]}
    require(isinstance(mesh, dict), "layout review requires a named mesh")
    axes = ("ep", "sp", "cp", "tp", "pp")
    degree = {a: mesh.get(a, record.get("mesh_sp", 1) if a == "sp" else 1) for a in axes}
    require(all(type(n) is int and 1 <= n <= world for n in degree.values()), "invalid mesh degrees")
    done = [t["target_mesh"] for t in trials
            if t.get("base_profile") == record["run_tag"] and t.get("target_mesh")
            and t.get("status") != "NOT_VERIFIED"]
    options = {}
    for axis, n in degree.items():
        # Include the simple endpoint even if an intermediate option failed.
        ds = [i for i in range(n-1, 0, -1) if world % i == 0]
        if ds:
            options[axis] = ds
    probes = []
    def add(target):
        if target not in done and target not in probes:
            probes.append(target)
    for axis, ds in options.items():
        add({axis: ds[0]})
    # Put the simple endpoint and a smaller combined layout before a long divisor sweep.
    if "ep" in options:
        add({"ep": 1})
        if "sp" in options:
            add(dict(ep=1, sp=options["sp"][0]))
    for axis, ds in options.items():
        for value in reversed(ds):
            add({axis: value})
    # Don't let the separate EP-only or SP-only screens prune the simpler combination.
    if "ep" in options and "sp" in options:
        for value in options["sp"]:
            add(dict(ep=1, sp=value))
    if len(options) > 1:
        add(dict.fromkeys(options, 1))
    return probes


def resolve_probes(choice, pending):
    """The adapter owns legality, capacity and config mapping. The loop owns coverage."""
    skips = choice.get("exclusions", [])
    require(isinstance(skips, list), "invalid layout exclusions")
    remaining = list(pending)
    for row in skips:
        require(isinstance(row, dict) and row.get("target") in remaining
                and all(type(v) is int for v in row["target"].values()) and row.get("cause") in
                ("locked", "incompatible", "capacity", "measured")
                and all(isinstance(row.get(k), str) and row[k].strip() for k in ("reason", "evidence")),
                "explain each excluded target with concrete evidence")
        if row["cause"] == "capacity":
            require(all(row.get(k) for k in ("offload", "chunking", "recompute", "prefetch")),
                    "capacity exclusion must cover local memory alternatives")
        remaining.remove(row["target"])
    if not remaining:
        return choice
    for probe in choice.get("probes", []):
        if probe.get("target") in remaining:
            require(all(probe.get(k) for k in ("config", "comparison", "reason", "batch_evidence",
                                                "memory_evidence", "parallel_evidence"))
                    and probe.get("local_checks") is True, "unchecked smaller layout")
            return dict(choice, status="trial", **{k: probe[k] for k in
                        ("config", "comparison", "reason", "batch_evidence", "memory_evidence",
                         "parallel_evidence", "local_checks", "target")})
    return dict(choice, status="blocked", unresolved=remaining,
                next_action="BUILD_SMALLER_LAYOUT_PROBES")
