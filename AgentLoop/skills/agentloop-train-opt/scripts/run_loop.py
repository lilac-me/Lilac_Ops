"""Training control loop. An explicit local adapter owns training and cluster actions."""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

from polling import await_result
import capacity
from layout import assess, actual_comparison
from training_gate import check_env, expected_env
from compute_review import review, combine, missing_dispatch
from plan_round import compare, plan
from call_review import review_capture, bind_calls, invalidate
from candidates import is_allreduce
from training_gate import evaluate, require, check_run, check_policy, config as run_config, window_mfu


def write(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def requested_streams(proposal, ids):
    """Only verify selected units. A rejected unit cannot constrain its peers."""
    selected = [proposal] + [unit for unit in proposal.get("units", [])
                             if unit["id"] in ids]
    result = set()
    for unit in selected:
        kernels = unit.get("stream_kernels", [])
        require(isinstance(kernels, list) and all(isinstance(k, str) and k.strip() for k in kernels),
                "stream_kernels must list exact device kernel names")
        result.update(kernels)
    return sorted(result)


def diagnostic_state(verdict, policy, original, controls, candidates):
    """Never promote a search blocked by historical A0 memory. Keep the raw gate intact."""
    limit = policy["hbm_limit_mib"]
    if (verdict["status"] != "MEMORY_FAILED" or original["hbm_max_mib"] <= limit
            or any(r["hbm_max_mib"] > limit for r in controls + candidates)):
        return verdict
    if any(r["run_tag"] == original["run_tag"] for r in controls + candidates):
        raise ValueError("original tag reused for different evidence")
    for key, status in (("aa", "BASELINE_UNSTABLE"), ("original_controls", "REFERENCE_DRIFT"),
                        ("original_candidates", "ACCURACY_FAILED"), ("ab", "ACCURACY_FAILED")):
        if any(v["failed_steps"] for d in verdict[key] for v in d.values()):
            return dict(verdict, status=status)
    if any(r["max_peak_reserved_bytes"] - original["max_peak_reserved_bytes"] > policy["reserved_delta"]
           for r in controls):
        return verdict
    if candidates:
        require(run_config(controls[0]) != run_config(candidates[0]), "no effective config change")
        if verdict["contrast"]["max_reserved_delta_bytes"] > policy["reserved_delta"]:
            return verdict
    return dict(verdict, status="DIAGNOSTIC_ONLY" if candidates else "CONTROL_READY")


def run(directory, policy, budget, adapter, original=None):
    """Run a bounded search starting from a frozen control. Use one directory per search."""
    require(type(budget) is int and budget >= 2, "budget counts cold starts, including A/A")
    check_policy(policy)
    deadline = policy.get("deadline_unix")
    if deadline is not None:
        require(type(deadline) is int and deadline > 0, "invalid deadline")
        for key in ("cold_start_seconds", "cleanup_seconds"):
            require(type(policy.get(key)) is int and policy[key] > 0, f"invalid {key}")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    frozen = dict(policy=policy, budget=budget)
    if original is not None:
        check_run(original, policy)
        frozen["original"] = original
    lock = directory / "policy.json"
    # Existing directories must replay their exact historical request schema.
    protocol = json.loads(lock.read_text()).get("layout_protocol", 1) if lock.exists() else 3
    proactive = protocol >= 2
    if proactive:
        frozen["layout_protocol"] = protocol
    call_protocol = json.loads(lock.read_text()).get("long_call_protocol", 0) if lock.exists() else 2
    prioritize = call_protocol >= 2
    if call_protocol:
        frozen["long_call_protocol"] = call_protocol
    if lock.exists():
        require(json.loads(lock.read_text()) == frozen, "policy changed on resume")
    else:
        write(lock, frozen)

    def call(action, **data):
        # Stable request IDs allow recovery without submitting a second copy.
        stem = f"{len(history):04d}-{action}"
        req = directory / (stem + ".request.json")
        out = directory / (stem + ".result.json")
        if protocol >= 3 and action == "capacity_probe" and deadline is not None:
            data.update(deadline_unix=deadline, cleanup_seconds=policy["cleanup_seconds"])
        if proactive and action == "measure":
            data["window"] = {k: policy[k] for k in ("steps", "warmup", "end", "world_size")}
            if deadline is not None:
                data["deadline_unix"] = deadline
                data["cleanup_seconds"] = policy["cleanup_seconds"]
        if action == "measure" and policy.get("runtime_defaults"):
            data["expected_env"] = expected_env(policy, data["config"])
        if "sequence_length" in policy:
            data["sequence_length"] = policy["sequence_length"]
        if "padded_global_batch_size" in policy:
            data["padded_global_batch_size"] = policy["padded_global_batch_size"]
        if policy.get("objective") == "window_mfu":
            data["objective"] = "window_mfu"
            data["peak_tflops_per_rank"] = policy["peak_tflops_per_rank"]
            data["flops_counter"] = policy["flops_counter"]
            if action == "layout":
                data["search"] = dict(data["search"], objective="window_mfu")
        if "min_compute_fraction" in policy:
            data.update(min_compute_fraction=policy["min_compute_fraction"], profile_ranks=policy["profile_ranks"])
        request = json.loads(json.dumps(dict(action=action, id=stem, **data), allow_nan=False))
        if req.exists():
            require(json.loads(req.read_text()) == request, "resume request mismatch")
        else:
            write(req, request)
        if not out.exists():
            progress = directory / (stem + ".pending.json")
            response = await_result(adapter, request, progress, write)
            require(isinstance(response, dict), "adapter must return an object")
            write(out, response)
            if progress.exists():
                progress.replace(directory / (stem + ".observed.json"))
        history.append(stem)
        return json.loads(out.read_text())

    def can_start(action="measure"):
        if deadline is None:
            return True
        # Already requested work must be reconciled, even after the deadline.
        if (directory / f"{len(history):04d}-{action}.request.json").exists():
            return True
        return time.time() + policy["cold_start_seconds"] + policy["cleanup_seconds"] <= deadline

    def measure(config, capture, phase="trial", parent=None):
        nonlocal used, original
        require(used < budget, "budget exhausted")
        obj = call("measure", config=config, capture=capture, phase=phase,
                   hbm_limit_mib=policy["hbm_limit_mib"])
        used += 1
        if "oom" in obj:
            failure = obj["oom"]
            check_env(policy, config, failure.get("runtime_env"))
            rank = failure.get("rank")
            require("run" not in obj and type(rank) is int and 0 <= rank < policy["world_size"]
                    and failure.get("phase") and failure.get("evidence"), "invalid OOM evidence")
            failures.append(dict(request=history[-1], config=config, oom=failure))
            return None
        record = obj["run"]
        check_run(record, policy)
        check_env(policy, config, record.get("runtime_env"))
        require(record["run_tag"] not in seen, "run reused")
        seen.add(record["run_tag"])
        if phase == "capacity" and original is None:
            original = record
        if phase == "capacity" and record["hbm_max_mib"] > policy["hbm_limit_mib"]:
            failures.append(dict(request=history[-1], config=config, hbm_max_mib=record["hbm_max_mib"]))
            return None
        if capture:
            require(obj.get("archive_verified") is True, "missing verified native archive")
            scan = obj["scan"]
            queue = plan(scan, {}, prioritize=prioritize)
            # Review every captured run, even when the second control later fails A/A.
            review_capture(call, directory, history, call_reviews, call_protocol,
                           queue, scan, record, config, parent)
            if "min_compute_fraction" in policy:
                from compute_share import assess as share
                share(record, policy)
                native = obj["scan"]["native_window"]
                row = next((s for s in record["native_steps"] if s["rank"] == native["rank"]), None)
                require(row and row["step_trace_time_us"] == obj["scan"]["native_step_trace_time_us"][0],
                        "compute share differs from primary scan")
            for row in obj["scan"].get("host_pools", []):
                require(row.get("run_tag") == record["run_tag"] and row["rank"] < record["world_size"]
                        and row["end_step"] <= record["completed_steps"], "wrong Host pool scope")
        return obj

    def reviewed_plan(obj, state):
        review = call_reviews.get(obj["run"]["run_tag"])
        if not review:
            return plan(obj["scan"], state, prioritize=prioritize)
        queue = plan(obj["scan"], dict(state, long_call_reviews=review["reviews"]), prioritize=prioritize)
        queue["long_call_reviews"] = review["reviews"]
        if prioritize:
            queue.update(long_call_follow_up=review["follow_up"], long_call_watch=review["watch"])
        return queue

    def finish(reason):
        retained = kept if any(t["status"] == "BOUNDED_GAIN" for t in trials) else {}
        result = dict(status=reason, retained=retained, starts=used, history=history,
                      capacity_failures=failures, layouts=layouts, control_config=kept,
                      trials=trials, compute_reviews=audits, original=original["run_tag"] if original else None,
                      control=controls[0]["run_tag"] if controls else None)
        if protocol >= 3:
            result["capacity_probes"] = probes
        if call_reviews:
            result["long_call_reviews"] = call_reviews
        if state:
            result["last_gate"] = state["status"]
            result["release_gate"] = last_gate
            if original["hbm_max_mib"] > policy["hbm_limit_mib"]:
                result["release_blocked"] = "ORIGINAL_HBM"
            result["next_action"] = reviewed_plan(baseline, state)["action"]
        if policy.get("objective") == "window_mfu":
            result["objective"] = "window_mfu"
            if controls:
                result["control_mfu"] = [window_mfu(x, policy) for x in controls]
            result["search_complete"] = reason == "EXHAUSTED"
            if reason != "EXHAUSTED":
                result["unresolved"] = "Search incomplete. Keep the numerical reference and review remaining work."
        if controls and "min_compute_fraction" in policy:
            from compute_share import assess as share
            result["compute_share"] = share(controls[0], policy)
            result["search_best"] = kept
            if not result["compute_share"]["passed"]:
                result.update(retained={}, search_complete=False, release_blocked="COMPUTE_TARGET_MISSED",
                              next_action="REDUCE_EXPOSED_AND_FREE")
                if reason in ("EXHAUSTED", "BOUNDED_GAIN"):
                    result["status"] = "COMPUTE_TARGET_MISSED"
        if diagnostic:
            result["diagnostic_best"] = {k: diagnostic[k] for k in ("run_tag", "config", "mean_complete_step_ms")}
            result["diagnostic_best"]["rescan"] = diagnostic["rescan"]
        if reason == "LAYOUT_BLOCKED" and layouts[tag].get("unresolved"):
            result.update(search_complete=False, next_action="BUILD_SMALLER_LAYOUT_PROBES",
                          unresolved_meshes=layouts[tag]["unresolved"])
            # Re-run only the unanswered review after the adapter is repaired.
            # The preceding measures and their immutable results stay cached.
            last = directory / (history[-1] + ".result.json")
            if json.loads((directory / (history[-1] + ".request.json")).read_text()).get("mode") == "simplify":
                last.replace(last.with_suffix(".incomplete.json"))
        write(directory / "summary.json", result)
        return result

    def check(candidates, evidence=None):
        nonlocal last_gate
        verdict = evaluate(policy, controls, candidates, evidence or {}, original)
        write(directory / f"gate-{used:04d}.json", verdict)
        last_gate = verdict["status"]
        return diagnostic_state(verdict, policy, original, controls, candidates)

    def inspect_compute(queue, tag, config):
        if tag not in audits:
            audit = review(call, queue, tag, config, budget-used, trials)
            if queue["compute_order"]["review"]:
                audit["request"] = history[-1]
            audits[tag] = audit
        return audits[tag]

    probes = []
    simple = None
    def charge():
        nonlocal used
        used += 1

    failures, layouts = [], {}
    audits, call_reviews, last_gate = {}, {}, None
    history, trials, seen = [], [], set()
    kept, used = {}, 0
    state, controls, diagnostic = {}, [], None
    # The first timed control doubles as the capacity probe. Never repeat a known OOM for A/A.
    while len(controls) < 2:
        if used >= budget:
            return finish("BUDGET_EXHAUSTED")
        if not can_start():
            return finish("TIME_BUDGET")
        obj = measure(kept, not controls, phase="capacity")
        if obj is None:
            controls = []
            recovery = assess(call, kept, failures, trials, budget-used, policy)
            if recovery["status"] == "blocked":
                return finish("MEMORY_FAILED")
            kept = recovery["config"]
            require(all(f["config"] != kept for f in failures), "repeating unsafe control")
            continue
        if not controls:
            baseline = obj
            simple = None
            if protocol >= 3:
                # Reserve the second control and a full timed comparison. A probe can never win.
                simple = capacity.search(call, obj["run"], kept, policy,
                                         lambda: used + 2 < budget and can_start("capacity_probe"),
                                         charge, probes)
                if isinstance(simple, str):
                    return finish(simple)
        controls.append(obj["run"])
    state = check([])
    if state["status"] != "CONTROL_READY":
        return finish(state["status"])
    attempted = set()
    diagnostic = None
    source_run = baseline["run"]
    source_scan = baseline["scan"]
    while True:
        queue = reviewed_plan(baseline, state)
        queue["control"] = {k: baseline["run"][k] for k in
                            ("run_tag", "mean_complete_step_ms", "hbm_max_mib", "max_peak_reserved_bytes")}
        if policy.get("objective") == "window_mfu":
            queue["control"]["window_mfu"] = [window_mfu(x, policy) for x in controls]
        if "min_compute_fraction" in policy:
            from compute_share import assess as share
            queue["control"]["compute_share"] = share(controls[0], policy)
        queue["control"]["headroom_to_limit_mib"] = policy["hbm_limit_mib"] - baseline["run"]["hbm_max_mib"]
        if diagnostic:
            queue["diagnostic"] = diagnostic
            if prioritize:
                for key in ("long_call_follow_up", "long_call_watch"):
                    queue[key] = diagnostic.get(key, [])
        tag = diagnostic["run_tag"] if diagnostic else baseline["run"]["run_tag"]
        source = diagnostic["config"] if diagnostic else kept
        if simple is not None:
            layout, simple = simple, None
        elif tag not in layouts:
            layout = assess(call, source, failures, trials, budget-used, policy, source_run, diagnostic or queue,
                            proactive=proactive, probes=probes)
            if layout["status"] == "blocked":
                layouts[tag] = layout
                return finish("LAYOUT_BLOCKED")
            if layout["status"] == "ready":
                layouts[tag] = layout
        else:
            layout = layouts[tag]
        queue["layout"] = layout
        # A layout experiment is isolated. Its new profile, not the old operator list,
        # supplies compute shapes once workload, accuracy and actual dispatch are checked.
        if layout["status"] == "trial":
            if used >= budget:
                return finish("BUDGET_EXHAUSTED")
            proposal, ids = layout, []
            audit = dict(units=[], request=None)
        else:
            audit = inspect_compute(diagnostic or queue, tag, source)
            queue["compute_review"] = audit
            queue["release_gate"] = last_gate
            if audit["missing_scan"]:
                return finish("NEEDS_COMPUTE_SCAN")
            if used >= budget:
                if policy.get("objective") == "window_mfu" or audit["blocked"] or audit["units"]:
                    return finish("BUDGET_EXHAUSTED")
                return finish("BOUNDED_GAIN" if state.get("accepted", False) else "BUDGET_EXHAUSTED")
            if len(attempted) >= budget:
                return finish("PROPOSAL_LIMIT")
            proposal = call("propose", queue=queue, retained=kept, base_config=source,
                            trials=trials, remaining=budget-used)
            follow = queue.get("long_call_follow_up", [])
            if follow:
                try:
                    bind_calls(proposal, audit["units"], follow)
                except ValueError:
                    invalidate(directory, history)
                    raise
            decisions = dict(proposal["decisions"])
            decisions["compute"] = dict(state="tested" if not audit["blocked"] else "deferred",
                                        reason="profile review", evidence=audit["request"] or tag)
            ledger = dict(state, decisions=decisions)
            require(not plan(baseline["scan"], ledger)["pending"], "unresolved domains")
            exhausted = proposal.get("exhausted") is True
            proposal, ids = combine(proposal, audit, source, trials)
            if proposal is None:
                if policy.get("objective") == "window_mfu":
                    review_data = (diagnostic or queue)["domains"]["profiling"]
                    open_costs = {k: review_data[k] for k in ("exposed_ms", "comm_ms", "free_ms")
                                  if review_data[k] > 0}
                    if open_costs:
                        evidence = call("residual", profile=tag, config=source, costs=open_costs,
                                        trials=trials, remaining=budget-used)
                        require(evidence.get("profile") == tag, "stale residual review")
                        for key in open_costs:
                            item = evidence.get("findings", {}).get(key, {})
                            require(item.get("cause") and item.get("evidence") and
                                    item.get("state") in ("tested", "blocked", "actionable"),
                                    "unresolved residual: " + key)
                            if item["state"] == "tested":
                                require(any(t.get("rescan") == item.get("rescan") and t.get("rescan")
                                            for t in trials), "missing measured residual intervention")
                            else:
                                require(item.get("next_test"), "missing next test")
                        if any(evidence["findings"][k]["state"] == "actionable" for k in open_costs):
                            require(evidence.get("units"), "actionable residual requires a candidate")
                            proposal, ids = combine(evidence, audit, source, trials)
                            require(proposal is not None, "no new validated residual candidate")
                        elif any(evidence["findings"][k]["state"] == "blocked" for k in open_costs):
                            return finish("NEEDS_NEW_EVIDENCE")
            if proposal is None:
                if any(r["priority"] == "primary" and r["status"] == "candidate" for r in follow):
                    return finish("NEEDS_NEW_EVIDENCE")
                if exhausted and not audit["blocked"] and state["status"] != "NOT_VERIFIED":
                    return finish("EXHAUSTED")
                return finish("NEEDS_NEW_EVIDENCE")
        stream_kernels = requested_streams(proposal, ids)
        config = proposal["config"]
        key = json.dumps(config, sort_keys=True)
        require(config != kept and key not in attempted, "unchanged or repeated candidate")
        attempted.add(key)
        compute_ids = [u["id"] for u in audit["units"] if u["id"] in ids]
        entry = dict(config=config, parent=kept, base_profile=tag, proposal=history[-1],
                     layout_trial=layout["status"] == "trial", units=ids,
                     compute_request=audit["request"], compute_units=compute_ids)
        if layout.get("target") and entry["layout_trial"]:
            entry["target_mesh"] = layout["target"]
        trials.append(entry)
        if proposal.get("local_checks") is not True:
            entry.update(status="LOCAL_FAILED")
            continue
        if not can_start():
            entry.update(status="DEFERRED")
            return finish("TIME_BUDGET")
        trial = measure(config, True, parent=tag)
        if trial is None:
            state = dict(status="MEMORY_FAILED")
            entry.update(status="MEMORY_FAILED", failure=history[-1])
            layouts.pop(tag, None)
            continue
        candidates = [trial["run"]]
        state = check(candidates)
        # Even a rejected combination has useful evidence for the next split.
        rescan = reviewed_plan(trial, state)
        step = trial["run"].get("profiled_optimizer_step")
        host_scan = "host_memory" in trial["scan"] or "host_pools" in trial["scan"]
        valid_step = type(step) is int and step > 0
        same_step = (valid_step or not host_scan) and baseline["run"].get("profiled_optimizer_step") == step
        rescan["comparison"] = compare(baseline["scan"], trial["scan"], same_optimizer_step=same_step)
        # A faster diagnostic can be the parent without becoming the acceptance baseline.
        if host_scan:
            parent = rescan["comparison"]
            if diagnostic:
                parent = compare(source_scan, trial["scan"], same_optimizer_step=(
                    valid_step and source_run.get("profiled_optimizer_step") == step))
            host_check = dict(parent["host_review"], before=tag, after=trial["run"]["run_tag"],
                              delta_ms=parent["delta_ms"])
            entry["host_review"] = rescan["host_review"] = host_check
            if host_check.get("check_wait_shift"):
                rescan["worklist"].insert(0, dict(
                    skill="agentloop-train-free", kind="check_wait_shift",
                    observed_ms=host_check["delta_ms"]["free_ms"], source="host_review.delta_ms",
                    check="align peer arrival, Host allocation, optimizer and downstream waits",
                    skills=host_check["skills"]))
        entry["communication_review"] = [
            {k: bucket[k] for k in ("op", "group", "ranks", "elements", "dtype", "algorithm",
                                    "absolute_grew", "delta")}
            for bucket in rescan["comparison"]["collectives"]["buckets"] if bucket["review"]]
        if prioritize:
            entry["communication_review"].sort(key=lambda row: is_allreduce(row.get("op")))
        if stream_kernels:
            changes = {row["kernel"]: row["concurrency"] for row in rescan["comparison"]["families"]}
            rescan["stream_checks"] = {k: same_step and changes.get(k, {}).get("overlap_verified", False)
                                       for k in stream_kernels}
            entry["stream_checks"] = rescan["stream_checks"]
        if entry["layout_trial"]:
            entry["layout_comparison"] = actual_comparison(layout["comparison"], source_run, trial["run"])
            entry["layout_comparison"].update(base_profile=tag, control_profile=baseline["run"]["run_tag"])
            if entry.get("target_mesh"):
                mesh = trial["run"].get("mesh") or {"sp": trial["run"].get("mesh_sp")}
                entry["layout_comparison"]["target_matched"] = all(
                    mesh.get(k) == v for k, v in entry["target_mesh"].items())
            rescan["layout_comparison"] = entry["layout_comparison"]
        verification = call("verify", before=baseline["run"]["run_tag"],
                            after=trial["run"]["run_tag"], queue=rescan, config=config,
                            compute_units=compute_ids, compute_request=audit["request"])
        missing = missing_dispatch(compute_ids, verification)
        entry["missing_dispatch"] = missing
        entry.update(rescan=history[-1], status=state["status"])
        if state["status"] == "MEMORY_FAILED":
            layouts.pop(tag, None)
        if state["status"] == "BASELINE_UNSTABLE":
            return finish(state["status"])
        verified = (all(verification.get(k) is True for k in ("dispatch_verified", "profile_rescan"))
                    and all(rescan.get("stream_checks", {}).values()))
        if state["status"] not in ("SCREEN_ONLY", "TARGET_MISSED", "DIAGNOSTIC_ONLY"):
            continue
        contrast = entry.get("layout_comparison", {})
        if entry.get("target_mesh") and (not contrast["target_matched"] or not verification.get("layout_evidence")):
            verified = False
        if contrast.get("kind") == "single_axis" and (
                not contrast["axis_observed"] or contrast["extra_axes"] or contrast["missing_axes"]
                or not isinstance(verification.get("layout_evidence"), str)
                or not verification["layout_evidence"].strip()):
            verified = False
        if compute_ids and run_config(source_run)[0] != run_config(trial["run"])[0]:
            verified = False
            layouts.pop(tag, None)
        if not verified or missing:
            if compute_ids:
                # Revisit the safe source with the failed trial and its verification evidence.
                del audits[tag]
            entry.update(status="NOT_VERIFIED")
            state = dict(status="NOT_VERIFIED")
            continue
        if (policy.get("screen_below_target") is True and state["status"] == "SCREEN_ONLY"
                and "compute_share" in state and not state["compute_share"]["passed"]):
            # Preserve A0 and A. Rescan the fastest verified diagnostic immediately.
            state = dict(state, status="COMPUTE_TARGET_MISSED")
            entry.update(status=state["status"], compute_share=state["compute_share"])
        if state["status"] in ("TARGET_MISSED", "DIAGNOSTIC_ONLY", "COMPUTE_TARGET_MISSED"):
            # Expose the fastest screened profile without changing A, A0 or the retained config.
            ms = trial["run"]["mean_complete_step_ms"]
            if ms < baseline["run"]["mean_complete_step_ms"] and (
                    not diagnostic or ms < diagnostic["mean_complete_step_ms"]):
                source_run = trial["run"]
                source_scan = trial["scan"]
                diagnostic = dict(run_tag=trial["run"]["run_tag"], config=config,
                                  mean_complete_step_ms=ms, rescan=entry["rescan"],
                                  domains=rescan["domains"], worklist=rescan["worklist"],
                                  communication_order=rescan["communication_order"],
                                  compute_order=rescan["compute_order"])
                if "host_review" in rescan:
                    diagnostic["host_review"] = rescan["host_review"]
                for key in ("long_call_follow_up", "long_call_watch", "long_call_reviews", "long_calls"):
                    if prioritize and key in rescan:
                        diagnostic[key] = rescan[key]
            continue
        while len(candidates) < policy["pairs"]:
            if len(controls) == len(candidates):
                if used + 2 > budget:
                    return finish("BUDGET_EXHAUSTED")
                if not can_start():
                    return finish("TIME_BUDGET")
                repeat = measure(kept, False)
                if repeat is None:
                    return finish("MEMORY_FAILED")
                controls.append(repeat["run"])
                state = check(candidates)
                if state["status"] != "SCREEN_ONLY":
                    return finish(state["status"])
            if used >= budget:
                return finish("BUDGET_EXHAUSTED")
            if not can_start():
                return finish("TIME_BUDGET")
            repeat = measure(config, False)
            if repeat is None:
                state = dict(status="MEMORY_FAILED")
                entry.update(status="MEMORY_FAILED", failure=history[-1])
                layouts.pop(tag, None)
                break
            candidates.append(repeat["run"])
            state = check(candidates)
            entry.update(status=state["status"])
            if state["status"] not in ("SCREEN_ONLY", "NOT_VERIFIED"):
                break
        if len(candidates) == policy["pairs"]:
            tags = [r["run_tag"] for r in controls + candidates]
            evidence = call("resources", runs=tags)
            require(evidence.get("runs") == tags, "wrong evidence scope")
            evidence.update(dispatch_verified=verification["dispatch_verified"],
                            profile_rescan=verification["profile_rescan"], local_checks=True)
            state = check(candidates, evidence)
            entry.update(status=state["status"])
            if state["accepted"] or state.get("search_gain"):
                kept, baseline, controls = config, trial, candidates
                diagnostic = None
                source_run = trial["run"]
                source_scan = trial["scan"]
                # Always review the retained layout and operators before stopping.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--continue-from", type=Path,
                        help="diagnostic continuation from a measured profile and original reference")
    parser.add_argument("--original", type=Path, help="frozen numerical reference when starting from another control")
    parser.add_argument("--seq-length", help="global sequence length in tokens or K, fixed across the search")
    parser.add_argument("--adapter", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    def invoke(req):
        if not args.adapter:
            print(json.dumps(dict(status="ACTION_REQUIRED", action=req["action"],
                                  request=str(args.directory / (req["id"] + ".request.json")),
                                  result=str(args.directory / (req["id"] + ".result.json")))))
            raise SystemExit(3)
        # The layout action already uses search for its structured search protocol.
        payload = dict(req, search_id=hashlib.sha256(str(args.directory.resolve()).encode()).hexdigest()[:16])
        payload.setdefault("search", payload["search_id"])  # legacy non-layout adapters
        result = subprocess.run(args.adapter, input=json.dumps(payload), capture_output=True,
                                text=True, check=True)
        return json.loads(result.stdout)

    # Scope adapter request ids to the workspace across separate searches.
    policy = json.loads(args.policy.read_text())
    if args.seq_length is not None:
        from sequence_audit import parse_length
        try:
            length = parse_length(args.seq_length)
        except ValueError as exc:
            parser.error(str(exc))
        if policy.setdefault("sequence_length", length) != length:
            parser.error("--seq-length conflicts with policy.sequence_length")
    if args.continue_from:
        if args.original:
            parser.error("put original in the continuation manifest")
        from continue_search import resume
        result = resume(args.directory.resolve(), policy, args.budget, invoke, args.continue_from)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 2  # Screening cannot authorize a release.
    result = run(args.directory.resolve(), policy, args.budget, invoke,
                 json.loads(args.original.read_text()) if args.original else None)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["retained"] and result["status"] in ("BOUNDED_GAIN", "EXHAUSTED") else 2


if __name__ == "__main__":
    raise SystemExit(main())
