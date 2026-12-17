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


def assess(call, config, failures, trials, remaining, policy, record=None, queue=None):
    recovering = record is None
    context = {}
    if not recovering:
        context = dict(profile=record["run_tag"], mesh=record.get("mesh", record.get("mesh_sp")),
                       hbm_max_mib=record["hbm_max_mib"],
                       headroom_mib=policy["hbm_limit_mib"] - record["hbm_max_mib"],
                       reserved_bytes=record["max_peak_reserved_bytes"],
                       domains=queue["domains"])
    choice = call("layout", mode="recover" if recovering else "review", config=config,
                  failures=failures, trials=trials, remaining=remaining,
                  search=SEARCH, hbm_limit_mib=policy["hbm_limit_mib"], **context)
    require(choice.get("memory_evidence") and choice.get("parallel_evidence") and choice.get("reason"),
            "memory and parallel review required")
    if not recovering:
        require(choice.get("profile") == record["run_tag"], "stale layout evidence")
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
    return choice
