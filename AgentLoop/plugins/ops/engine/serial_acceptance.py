#!/usr/bin/env python3
"""V2/V3 serial acceptance ledger. Orchestrates evidence, not model patching or AISBench.

Single-writer state machine:
  init -> enqueue -> begin -> decide/abort -> (accept | rollback-required)
  rollback-required -> confirm-rollback -> next begin
No CLI exit code is a correctness or performance receipt.
"""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import tempfile
import uuid

ABORT_REASONS = {
    "NOT_INVOKED", "GRAPH_RECAPTURE_FAILED", "CORRECTNESS_FAILED",
    "ENGINE_CRASHED", "OOM", "BENCHMARK_TIMEOUT", "INVALID_EVIDENCE",
    "ADAPTER_FAILED", "INTERRUPTED",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def require(value, reason):
    if not value:
        raise ValueError(reason)

def immutable(path):
    path = Path(path).resolve(strict=True)
    require(path.is_file(), "expected an existing evidence file")
    return {"path": str(path), "sha256": sha(path)}

def check_evidence(ref):
    require(sha(ref["path"]) == ref["sha256"], "evidence file changed: " + ref["path"])
    return load(ref["path"])

def atomic(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
        temp = f.name
    os.replace(temp, path)

def paired_gain(report):
    # Report contains paired positive rates (higher is better), e.g. tokens/s,
    # or reciprocal latency. No raw TTFT-as-rate ambiguity allowed.
    b, c = report["baseline_rates"], report["candidate_rates"]
    require(len(b) >= 3 and len(b) == len(c), "at least 3 paired AISBench measurements required")
    require(all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in b+c),
            "rates must be finite, positive numbers")
    threshold = report.get("threshold", 0)
    require(type(threshold) in (int, float) and math.isfinite(threshold) and threshold >= 0,
            "invalid threshold")
    noise = (max(b)-min(b)) / median(b)
    gain = median(c) / median(b) - 1
    return gain, noise, gain > 0 and gain >= max(threshold, noise)

def pass_guards(report):
    guards = report["guards"]
    require(isinstance(guards, dict) and guards, "explicit nonempty guards required")
    require(all(type(x) is bool for x in guards.values()), "each guard must be boolean")
    return all(guards.values())

def verify_candidate(evidence, candidate_sha, contract_sha, incumbent_sha, *, intermediate=False):
    if "branch" in evidence:
        branch = evidence["branch"]
        for flag in ("cleanup_passed", "resources_passed", "workload_passed", "slo_passed"):
            require(branch.get(flag) is True, f"exploration failed: {flag}")
        if not intermediate:
            require(type(branch.get("index")) is int and branch["index"] >= 2
                    and branch["index"] == branch.get("count") and "stop_reason" not in branch,
                    "intermediate exploration result cannot enter acceptance")
    require(evidence.get("candidate_sha256") == candidate_sha, "candidate digest mismatch")
    require(evidence.get("contract_sha256") == contract_sha, "contract mismatch")
    require(evidence.get("parent_sha256") == incumbent_sha, "stale candidate parent")
    for field in ("original_verifier_passed", "original_benchmark_passed",
                  "runtime_mode_verified", "integration_correctness_passed"):
        require(evidence.get(field) is True, field + " required")
    require(evidence.get("verifier_artifacts") and evidence.get("benchmark_artifacts"),
            "original verification and benchmark artifacts required")

def transition(directory, action, **kwargs):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    state_file = directory / "acceptance_state.json"
    with (directory / ".serial_acceptance.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if action == "init":
            require(not state_file.exists(), "ledger already initialized")
            contract = immutable(kwargs["contract"])
            baseline = immutable(kwargs["baseline"])
            state = {"contract": contract, "initial": baseline, "incumbent": baseline,
                     "queue": [], "active": None, "rollback_required": None,
                     "history": []}
        else:
            require(state_file.exists(), "run init first")
            state = load(state_file)
            check_evidence(state["contract"])
            check_evidence(state["incumbent"])
            if action == "enqueue":
                task = kwargs["task"]
                require(task and task not in [x["task"] for x in state["queue"]] and
                        task not in [x["task"] for x in state["history"]],
                        "duplicate or empty task")
                candidate = immutable(kwargs["candidate"])
                verification = immutable(kwargs["verification"])
                require(candidate["sha256"] != state["incumbent"]["sha256"],
                        "candidate same as incumbent")
                state["queue"].append({"task": task, "candidate": candidate,
                                       "verification": verification, "status": "QUEUED"})
            elif action == "revalidate":
                require(state["active"] is None and state["rollback_required"] is None,
                        "cannot revalidate while integration or rollback is pending")
                task = kwargs["task"]
                rows = [x for x in state["queue"] if x["task"] == task and x["status"] == "QUEUED"]
                require(len(rows) == 1, "only queued candidates can be revalidated")
                item = rows[0]
                candidate = immutable(kwargs["candidate"]) if kwargs.get("candidate") else item["candidate"]
                verification = immutable(kwargs["verification"])
                check_evidence(candidate)
                verify_candidate(check_evidence(verification), candidate["sha256"],
                                 state["contract"]["sha256"], state["incumbent"]["sha256"])
                require(candidate["sha256"] != state["incumbent"]["sha256"], "candidate equals incumbent")
                item.setdefault("previous_validations", []).append(item["verification"])
                item["candidate"] = candidate
                item["verification"] = verification
                item["validated_parent_sha256"] = state["incumbent"]["sha256"]
            elif action == "begin":
                require(state["active"] is None and state["rollback_required"] is None,
                        "finish or confirm rollback before next candidate")
                task = kwargs["task"]
                rows = [x for x in state["queue"] if x["task"] == task and x["status"] == "QUEUED"]
                require(len(rows) == 1, "task is not queued")
                item = rows[0]
                verify_candidate(check_evidence(item["verification"]),
                                 item["candidate"]["sha256"], state["contract"]["sha256"],
                                 state["incumbent"]["sha256"])
                check_evidence(item["candidate"])
                item["status"] = "ACTIVE"
                state["active"] = task
                item["acceptance_id"] = uuid.uuid4().hex
                # External orchestrator alone applies the candidate to isolated service.
            elif action in ("decide", "abort"):
                require(state["active"] is not None and state["rollback_required"] is None,
                        "no active candidate")
                task = state["active"]
                item = next(x for x in state["queue"] if x["task"] == task)
                # A damaged deployment manifest must not block the failure path.
                if action == "decide":
                    check_evidence(item["candidate"])
                    check_evidence(item["verification"])
                report_ref = immutable(kwargs["report"])
                report = check_evidence(report_ref)
                require(report.get("acceptance_id") == item["acceptance_id"],
                        "report must bind current acceptance attempt")
                require(report.get("contract_sha256") == state["contract"]["sha256"],
                        "report contract mismatch")
                require(report.get("baseline_sha256") == state["incumbent"]["sha256"] and
                        report.get("candidate_sha256") == item["candidate"]["sha256"],
                        "report must compare candidate with current incumbent")
                if action == "abort":
                    # Failure may precede deployment or the very first benchmark.
                    require(report.get("task") == task, "abort task mismatch")
                    require(report.get("reason") in ABORT_REASONS, "invalid abort reason")
                    require(isinstance(report.get("evidence"), str) and report["evidence"].strip(),
                            "failure evidence required")
                    gain = noise = None
                    accepted = False
                    decision = "ABORT"
                else:
                    require(report.get("deployed_candidate_sha256") == item["candidate"]["sha256"],
                            "real isolated deployment digest not confirmed")
                    gain, noise, gain_ok = paired_gain(report)
                    guards_ok = pass_guards(report)
                    require(type(report.get("whole_model_correctness_passed")) is bool,
                            "explicit whole-model correctness required")
                    accepted = gain_ok and guards_ok and report["whole_model_correctness_passed"]
                    decision = ("ACCEPT" if accepted else
                                "RETAIN_LOCAL_ROLLBACK" if report.get("local_gain_verified") is True and
                                report["whole_model_correctness_passed"] else "ROLLBACK")
                entry = {"task": task, "acceptance_id": item["acceptance_id"],
                         "decision": decision, "incremental_gain": gain,
                         "baseline_noise": noise, "report": report_ref,
                         "parent": state["incumbent"]["sha256"],
                         "candidate": item["candidate"]["sha256"]}
                if action == "abort":
                    entry["reason"] = report["reason"]
                state["history"].append(entry)
                item["status"] = decision
                state["active"] = None
                if accepted:
                    state["incumbent"] = item["candidate"]
                else:
                    state["rollback_required"] = {
                        "task": task, "acceptance_id": item["acceptance_id"],
                        "rejected_candidate_sha256": item["candidate"]["sha256"],
                        "decision_report_sha256": report_ref["sha256"],
                        "expected_sha256": state["incumbent"]["sha256"]}
            elif action == "confirm-rollback":
                pending = state["rollback_required"]
                require(pending is not None and state["active"] is None,
                        "no rollback pending")
                receipt = immutable(kwargs["receipt"])
                data = check_evidence(receipt)
                require(data.get("task") == pending["task"] and
                        data.get("acceptance_id") == pending["acceptance_id"] and
                        data.get("rejected_candidate_sha256") == pending["rejected_candidate_sha256"] and
                        data.get("decision_report_sha256") == pending["decision_report_sha256"] and
                        data.get("restored_deployment_sha256") == pending["expected_sha256"] and
                        data.get("smoke_correctness_passed") is True,
                        "rollback restoration not confirmed")
                state["history"][-1]["rollback_receipt"] = receipt
                state["rollback_required"] = None
            else:
                raise ValueError("unknown action")
        atomic(state_file, state)
    return state

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ledger", type=Path, required=True)
    sub = p.add_subparsers(dest="action", required=True)
    i = sub.add_parser("init")
    i.add_argument("--contract", required=True)
    i.add_argument("--baseline", required=True)
    e = sub.add_parser("enqueue")
    for flag in ("task", "candidate", "verification"):
        e.add_argument("--" + flag, required=True)
    rv = sub.add_parser("revalidate")
    rv.add_argument("--task", required=True)
    rv.add_argument("--verification", required=True)
    rv.add_argument("--candidate", help="optional rebuilt candidate manifest after rebasing")
    b = sub.add_parser("begin")
    b.add_argument("--task", required=True)
    for action in ("decide", "abort"):
        sub.add_parser(action).add_argument("--report", required=True)
    r = sub.add_parser("confirm-rollback")
    r.add_argument("--receipt", required=True)
    sub.add_parser("status")
    args = vars(p.parse_args())
    action, ledger = args.pop("action"), args.pop("ledger")
    if action == "status":
        state = load(ledger / "acceptance_state.json")
    else:
        state = transition(ledger, action, **args)
    print(json.dumps(state, ensure_ascii=False, indent=2))
if __name__ == "__main__":
    main()
