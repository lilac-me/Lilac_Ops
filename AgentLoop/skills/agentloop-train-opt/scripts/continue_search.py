"""Continue a measured diagnostic without replacing the original accuracy anchor.

A search result is never a release. The paired acceptance loop owns release.
"""
import hashlib
import json
from pathlib import Path

from candidates import choose
from call_review import review_capture, bind_calls, invalidate
from compute_share import assess
from plan_round import plan
from polling import await_result
from training_gate import check_env, check_policy, check_run, drift, require, window_mfu


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def numerical_pair(reference, run, policy):
    """Compare every observed update, including warmup. Never rescale historical timing."""
    n = run["completed_steps"]
    require(n <= len(reference["samples"]) and len(run["samples"]) == n, "missing paired updates")
    for k in ("identity", "world_size", "deterministic", "sequence_length",
              "padded_global_batch_size", "flops_counter", "data_kind"):
        require(reference.get(k) == run.get(k), "different workload: " + k)
    fields = ("step", "batch", "packing", "tokens", "lr", "image_digest", "image_workload",
              "valid_input_tokens", "useful_flops")
    for a, b in zip(reference["samples"], run["samples"]):
        require(all(a.get(k) == b.get(k) for k in fields), "unpaired input or schedule")
    # A numeric contract, including an explicit zero bound, is never relaxed.
    # In diagnostic review mode zero marks changed observations only.
    review = policy.get("loss") == "review"
    params = dict(policy, steps=n)
    if review:
        params["loss"] = [0, 0]
    report = drift(dict(reference, samples=reference["samples"][:n]), run, params)
    if review:
        loss = report["loss"]
        delta = [b["loss"] - a["loss"] for a, b in zip(reference["samples"], run["samples"])]
        loss.update(mode="review", review_steps=loss["failed_steps"], failed_steps=[],
                    first_failure=None, signed_delta=delta, mean_delta=sum(delta)/n,
                    max_abs=max(abs(x) for x in delta), final_delta=delta[-1])
    return report


def profile(record, scan, policy, queue=None):
    check_run(record, policy)
    share = assess(record, policy)
    native = scan["native_window"]
    rows = [r for r in record["native_steps"] if r["rank"] == native["rank"]]
    require(len(rows) == 1 and scan["native_step_trace_time_us"] == [rows[0]["step_trace_time_us"]],
            "unpaired native scan")
    # The action request must include both collective views and the new compute scan.
    if queue is None:
        queue = plan(scan, {})
    require(queue["compute_order"]["review"], "need complete kernel scan")
    ranks = list(share["by_rank"].values())
    gap = sum(r["stage_ms"] - r["compute_ms"] / share["target"] for r in ranks)
    return dict(share=share, mfu=window_mfu(record, policy),
                gap_ms=max(0., gap / len(ranks)),
                worklist=queue["worklist"], communication_order=queue["communication_order"],
                compute_order=queue["compute_order"])


def resume(directory, policy, budget, adapter, manifest):
    """Idempotent screen → re-scan → next measurement, including after a failed attempt."""
    review_only = policy.get("loss") == "review"
    check_policy(dict(policy, loss=[0, 0]) if review_only else policy)
    require(policy.get("objective") == "window_mfu" and policy["steps"] > policy["end"]
            and "min_compute_fraction" in policy and budget > 0, "need profiled MFU continuation")
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    manifest = Path(manifest)
    spec = read(manifest)
    source = {k: manifest.parent / spec[k] for k in ("original", "control", "scan")}
    frozen = dict(spec=spec, policy=policy, sha256={
        k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in source.items()})
    lock = directory / "continuation.json"
    protocol = read(lock).get("long_call_protocol", 0) if lock.exists() else 2
    if protocol:
        frozen["long_call_protocol"] = protocol
    require(not (directory / "policy.json").exists(), "use separate continuation directory")
    if lock.exists():
        require(read(lock) == frozen, "changed continuation inputs")
    else:
        write(lock, frozen)
    original, control, scan = (read(source[k]) for k in ("original", "control", "scan"))
    best, config = control, spec["config"]
    numerical_pair(original, control, policy)
    check_env(policy, config, control["runtime_env"])
    require(control["hbm_max_mib"] <= policy["hbm_limit_mib"], "unsafe starting control")
    history, trials, extra = [], [], []
    call_reviews = {}
    seen = {control["run_tag"], original["run_tag"]}

    def request(action, **fields):
        stem = f"{len(history):04d}-{action}"
        req = dict(id=stem, action=action, **fields)
        path = directory / (stem + ".request.json")
        result = directory / (stem + ".result.json")
        pending = directory / (stem + ".pending.json")
        if path.exists():
            require(read(path) == json.loads(json.dumps(req)), "changed resume request")
        else:
            write(path, req)
        if not result.exists():
            obj = await_result(adapter, req, pending, write)
            write(result, obj)
            if pending.exists():
                pending.replace(directory / (stem + ".observed.json"))
        history.append(stem)
        return read(result)

    def inspect(record, capture, cfg, parent):
        queue = plan(capture, {}, prioritize=protocol >= 2)
        stats = profile(record, capture, policy, queue)
        if protocol:
            review = review_capture(request, directory, history, call_reviews, protocol,
                                    queue, capture, record, cfg, parent)
            if review:
                stats.update(long_call_follow_up=review["follow_up"], long_call_watch=review["watch"],
                             long_call_reviews=review["reviews"],
                             worklist=[w for w in queue["worklist"] if w["kind"] != "long_call"])
        return stats

    current = inspect(control, scan, config, None)
    initial_mfu = current["mfu"]

    def checkpoint(status, action, reason=None):
        # The fastest trial can still miss the share target. Preserve a faster-than-control
        # feasible alternative with its own metrics, without changing replayed requests.
        qualified = [t for t in trials
                     if t.get("status") in ("NO_E2E_GAIN", "SCREEN_ONLY")
                     and t["fraction"] >= policy["min_compute_fraction"]
                     and t["mfu"] > initial_mfu and t["step_ms"] < control["mean_complete_step_ms"]]
        target_candidate = max(qualified, key=lambda t: (t["mfu"], -t["step_ms"]), default=None)
        out = dict(status=status, next_action=action, target_candidate=target_candidate, search_complete=False, accepted=False,
                   original=original["run_tag"], control=control["run_tag"], best=best["run_tag"],
                   config=config, gap_ms=current["gap_ms"], mfu=current["mfu"],
                   compute_share=current["share"], starts=len(trials), trials=trials,
                   history=history, reason=reason)
        if call_reviews:
            out["long_call_reviews"] = call_reviews
        write(directory / "summary.json", out)
        return out

    while len(trials) < budget:
        name = best["run_tag"]
        checkpoint("SCREENING", "DIAGNOSE_RESIDUAL")
        decision = request("diagnose", profile=name, config=config, analysis=current,
                           trials=trials, collected=extra)
        require(decision.get("profile") == name, "stale continuation diagnosis")
        if decision.get("blocked"):
            require(decision.get("evidence") and decision.get("next_test"), "missing blocker evidence")
            # Reopen only this unanswered diagnosis. Completed runs and polls remain cached.
            path = directory / (history[-1] + ".result.json")
            path.replace(path.with_suffix(".blocked.json"))
            return checkpoint("NEEDS_NEW_EVIDENCE", decision["next_test"], decision["blocked"])
        if decision.get("collect"):
            require(decision["collect"] not in [x["collect"] for x in extra], "duplicate evidence request")
            obs = request("collect", profile=name, collect=decision["collect"])
            require(obs.get("profile") == name and obs.get("evidence"), "unpaired evidence")
            extra.append(dict(collect=decision["collect"], observation=obs))
            continue
        if current.get("long_call_follow_up"):
            try:
                bind_calls(decision, [], current["long_call_follow_up"])
            except ValueError:
                invalidate(directory, history)
                raise
        candidate = choose(decision["units"], config, [dict(config=spec["config"])] + trials)
        require(candidate, "need new validated unit or specific blocker")
        cfg = candidate["config"]
        require(decision.get("forecast") and decision.get("rollback"), "missing intervention rationale")
        res = request("measure", config=cfg, units=candidate["units"], parent=name,
                      window={k: policy[k] for k in ("steps", "warmup", "end", "world_size")},
                      sequence_length=policy.get("sequence_length"),
                      padded_global_batch_size=policy.get("padded_global_batch_size"),
                      profile_ranks=policy["profile_ranks"], capture=True)
        entry = dict(config=cfg, units=candidate["units"], parent=name, request=history[-1])
        trials.append(entry)
        if "failure" in res:
            require(res["failure"].get("evidence") and res["failure"].get("phase"), "untraced failure")
            entry.update(status="MEMORY_FAILED" if res["failure"].get("oom") else "RUN_FAILED",
                         failure=res["failure"])
            continue
        run = res["run"]
        require(run["run_tag"] not in seen, "duplicate measurement")
        seen.add(run["run_tag"])
        check_env(policy, cfg, run["runtime_env"])
        require(res.get("archive_verified") is True, "unverified archive")
        stats = inspect(run, res["scan"], cfg, name)
        require(run["profiled_optimizer_step"] == control["profiled_optimizer_step"], "changed profile step")
        paired = numerical_pair(control, run, policy)
        anchor = numerical_pair(original, run, policy)
        write(directory / (entry["request"] + ".audit.json"), dict(control=paired, original=anchor, rescan=stats))
        entry.update(tag=run["run_tag"], mfu=stats["mfu"], fraction=stats["share"]["weighted"],
                     gap_ms=stats["gap_ms"], step_ms=run["mean_complete_step_ms"])
        review = request("verify", before=name, after=run["run_tag"], units=entry["units"],
                         control=paired, original=anchor, analysis=stats)
        # Historical layout differences stay visible. Require a full paired review
        # and the current control loss contract. Never declare historical equivalence.
        if any(v["failed_steps"] for v in paired.values()) or review.get("loss_reviewed") is not True:
            entry.update(status="ACCURACY_FAILED")
        elif review_only and not (review.get("loss_evidence") and review.get("loss_assessment")
                                   and review.get("after") == entry["tag"]):
            entry.update(status="LOSS_REVIEW_REQUIRED")
        elif policy.get("grad_mode") == "no_spike" and review.get("no_spike") is not True:
            entry.update(status="GRAD_REVIEW_REQUIRED")
        elif (run["hbm_max_mib"] > policy["hbm_limit_mib"] or
              run["max_peak_reserved_bytes"] - control["max_peak_reserved_bytes"] > policy["reserved_delta"]):
            entry.update(status="MEMORY_FAILED")
        elif not (review.get("evidence") and review.get("after") == entry["tag"]
                  and all(type(review.get("hits", {}).get(uid)) is int and review["hits"][uid] > 0
                          for uid in entry["units"])):
            entry.update(status="NOT_VERIFIED")
        elif stats["mfu"] <= current["mfu"] or run["mean_complete_step_ms"] >= best["mean_complete_step_ms"]:
            entry.update(status="NO_E2E_GAIN")
        else:
            best, config, current, extra = run, cfg, stats, []
            entry.update(status="SCREEN_ONLY" if stats["share"]["passed"] else "COMPUTE_TARGET_MISSED")
            if stats["share"]["passed"]:
                return checkpoint("SCREEN_ONLY", "CONFIRM_PAIRED_AB")
    return checkpoint("BUDGET_EXHAUSTED", "RESUME_DIAGNOSIS")
