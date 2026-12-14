"""Training control loop. An explicit local adapter owns training and cluster actions."""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

from candidates import choose
from plan_round import compare, plan
from training_gate import evaluate, require, check_run, check_policy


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
    if lock.exists():
        require(json.loads(lock.read_text()) == frozen, "policy changed on resume")
    else:
        write(lock, frozen)

    def call(action, **data):
        # Stable request IDs allow recovery without submitting a second copy.
        stem = f"{len(history):04d}-{action}"
        req = directory / (stem + ".request.json")
        out = directory / (stem + ".result.json")
        request = json.loads(json.dumps(dict(action=action, id=stem, **data), allow_nan=False))
        if req.exists():
            require(json.loads(req.read_text()) == request, "resume request mismatch")
        else:
            write(req, request)
        if not out.exists():
            response = adapter(request)
            require(isinstance(response, dict), "adapter must return an object")
            write(out, response)
        history.append(stem)
        return json.loads(out.read_text())

    def can_start():
        if deadline is None:
            return True
        # Already requested work must be reconciled, even after the deadline.
        if (directory / f"{len(history):04d}-measure.request.json").exists():
            return True
        return time.time() + policy["cold_start_seconds"] + policy["cleanup_seconds"] <= deadline

    def measure(config, capture):
        nonlocal used
        require(used < budget, "budget exhausted")
        obj = call("measure", config=config, capture=capture)
        used += 1
        record = obj["run"]
        check_run(record, policy)
        require(record["run_tag"] not in seen, "run reused")
        seen.add(record["run_tag"])
        if capture:
            require(obj.get("archive_verified") is True, "missing verified native archive")
            plan(obj["scan"], {})
        return obj

    def finish(reason):
        result = dict(status=reason, retained=kept, starts=used, history=history,
                      trials=trials, original=original["run_tag"] if original else None,
                      control=controls[0]["run_tag"] if controls else None)
        if state:
            result["last_gate"] = state["status"]
            result["next_action"] = plan(baseline["scan"], state)["action"]
        write(directory / "summary.json", result)
        return result

    def check(candidates, evidence=None):
        verdict = evaluate(policy, controls, candidates, evidence or {}, original)
        write(directory / f"gate-{used:04d}.json", verdict)
        return verdict

    history, trials, seen = [], [], set()
    kept, used = {}, 0
    state, controls = {}, []
    if not can_start():
        return finish("TIME_BUDGET")
    baseline = measure(kept, True)
    if original is None:
        original = baseline["run"]
    controls.append(baseline["run"])
    if not can_start():
        return finish("TIME_BUDGET")
    controls.append(measure(kept, False)["run"])
    state = check([])
    if state["status"] != "CONTROL_READY":
        return finish(state["status"])
    attempted = set()
    diagnostic = None
    while used < budget:
        if len(attempted) >= budget:
            return finish("PROPOSAL_LIMIT")
        queue = plan(baseline["scan"], state)
        queue["control"] = {k: baseline["run"][k] for k in
                            ("run_tag", "mean_complete_step_ms", "hbm_max_mib", "max_peak_reserved_bytes")}
        queue["control"]["headroom_to_limit_mib"] = policy["hbm_limit_mib"] - baseline["run"]["hbm_max_mib"]
        if diagnostic and state["status"] == "TARGET_MISSED":
            queue["diagnostic"] = diagnostic
        proposal = call("propose", queue=queue, retained=kept, trials=trials, remaining=budget-used)
        ledger = dict(state, decisions=proposal["decisions"])
        require(not plan(baseline["scan"], ledger)["pending"], "unresolved domains")
        if proposal.get("exhausted") is True:
            return finish("EXHAUSTED")
        ids = []
        if "units" in proposal:
            selected = choose(proposal["units"], kept, trials)
            if not selected:
                return finish("NEEDS_NEW_EVIDENCE")
            ids = selected["units"]
            proposal.update(config=selected["config"], local_checks=selected["local_checks"])
        stream_kernels = requested_streams(proposal, ids)
        config = proposal["config"]
        key = json.dumps(config, sort_keys=True)
        require(config != kept and key not in attempted, "unchanged or repeated candidate")
        attempted.add(key)
        entry = dict(config=config, parent=kept, proposal=history[-1], units=ids)
        trials.append(entry)
        if proposal.get("local_checks") is not True:
            entry.update(status="LOCAL_FAILED")
            continue
        if not can_start():
            entry.update(status="DEFERRED")
            return finish("TIME_BUDGET")
        trial = measure(config, True)
        candidates = [trial["run"]]
        state = check(candidates)
        # Even a rejected combination has useful evidence for the next split.
        rescan = plan(trial["scan"], state)
        rescan["comparison"] = compare(baseline["scan"], trial["scan"])
        entry["communication_review"] = [
            {k: bucket[k] for k in ("op", "group", "ranks", "elements", "dtype", "algorithm",
                                    "absolute_grew", "delta")}
            for bucket in rescan["comparison"]["collectives"]["buckets"] if bucket["review"]]
        if stream_kernels:
            same_step = baseline["run"].get("profiled_optimizer_step") == trial["run"].get("profiled_optimizer_step")
            changes = {row["kernel"]: row["concurrency"] for row in rescan["comparison"]["families"]}
            rescan["stream_checks"] = {k: same_step and changes.get(k, {}).get("overlap_verified", False)
                                       for k in stream_kernels}
            entry["stream_checks"] = rescan["stream_checks"]
        verification = call("verify", before=baseline["run"]["run_tag"],
                            after=trial["run"]["run_tag"], queue=rescan, config=config)
        entry.update(rescan=history[-1], status=state["status"])
        if state["status"] == "BASELINE_UNSTABLE":
            return finish(state["status"])
        verified = (all(verification.get(k) is True for k in ("dispatch_verified", "profile_rescan"))
                    and all(rescan.get("stream_checks", {}).values()))
        if state["status"] not in ("SCREEN_ONLY", "TARGET_MISSED"):
            continue
        if not verified:
            entry.update(status="NOT_VERIFIED")
            state = dict(status="NOT_VERIFIED")
            continue
        if state["status"] == "TARGET_MISSED":
            # Expose the fastest screened profile without changing A, A0 or the retained config.
            ms = trial["run"]["mean_complete_step_ms"]
            if ms < baseline["run"]["mean_complete_step_ms"] and (
                    not diagnostic or ms < diagnostic["mean_complete_step_ms"]):
                diagnostic = dict(run_tag=trial["run"]["run_tag"], config=config,
                                  mean_complete_step_ms=ms, rescan=entry["rescan"],
                                  domains=rescan["domains"], worklist=rescan["worklist"],
                                  communication_order=rescan["communication_order"])
            continue
        while len(candidates) < policy["pairs"]:
            if len(controls) == len(candidates):
                if used + 2 > budget:
                    return finish("BUDGET_EXHAUSTED")
                if not can_start():
                    return finish("TIME_BUDGET")
                controls.append(measure(kept, False)["run"])
                state = check(candidates)
                if state["status"] != "SCREEN_ONLY":
                    return finish(state["status"])
            if used >= budget:
                return finish("BUDGET_EXHAUSTED")
            if not can_start():
                return finish("TIME_BUDGET")
            candidates.append(measure(config, False)["run"])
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
            if state["accepted"]:
                kept, baseline, controls = config, trial, candidates
                diagnostic = None
                if proposal.get("stop_on_gain") is True:
                    return finish("BOUNDED_GAIN")
    return finish("BOUNDED_GAIN" if state["accepted"] else "BUDGET_EXHAUSTED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--original", type=Path, help="frozen numerical reference when starting from another control")
    parser.add_argument("--adapter", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    def invoke(req):
        req["search"] = hashlib.sha256(str(args.directory.resolve()).encode()).hexdigest()[:16]
        if not args.adapter:
            print(json.dumps(dict(status="ACTION_REQUIRED", action=req["action"],
                                  request=str(args.directory / (req["id"] + ".request.json")),
                                  result=str(args.directory / (req["id"] + ".result.json")))))
            raise SystemExit(3)
        result = subprocess.run(args.adapter, input=json.dumps(req), capture_output=True,
                                text=True, check=True)
        return json.loads(result.stdout)

    # Scope adapter request ids to the workspace across separate searches.
    result = run(args.directory.resolve(), json.loads(args.policy.read_text()), args.budget, invoke,
                 json.loads(args.original.read_text()) if args.original else None)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["retained"] and result["status"] in ("BOUNDED_GAIN", "EXHAUSTED") else 2


if __name__ == "__main__":
    raise SystemExit(main())
