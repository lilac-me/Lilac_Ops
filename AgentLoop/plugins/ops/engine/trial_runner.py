"""V3 adapter protocol and single-writer integration, using the V2 ledger."""
import json
import math
import os
from pathlib import Path
import subprocess
import uuid

from aisbench_result import read_result
from dispatch_operator_tasks import cleanup_group, group_alive
from serial_acceptance import (ABORT_REASONS, atomic, check_evidence, immutable,
                               load, require, transition, verify_candidate)


class Quarantine(RuntimeError):
    """Stop dispatch. An operator must reconcile the exclusive pool before reuse."""


def invoke(argv, stage, job, slots, timeout):
    """Run one bounded adapter. The wrapper maps slots and enforces isolation."""
    root = Path(job["workspace"]) / (stage + "-" + uuid.uuid4().hex)
    root.mkdir()
    path = root / "job.json"
    atomic(path, dict(job, stage=stage, slots=slots))
    env = dict(os.environ, AGENTLOOP_RESOURCE_SLOT=slots[0] if len(slots) == 1 else "",
               AGENTLOOP_RESOURCE_SLOTS=json.dumps(slots), AGENTLOOP_STAGE=stage)
    with (root / "command.log").open("wb") as log:
        proc = subprocess.Popen([*argv, str(path)], cwd=root, env=env,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            status = proc.wait(timeout=timeout)
            if status or group_alive(proc.pid):
                raise RuntimeError(f"{stage} failed, see {root}")
        finally:
            try:
                safe = cleanup_group(proc)
            except Exception as exc:
                raise Quarantine(f"cleanup failed: {root}") from exc
            if not safe:
                raise Quarantine(f"unsafe process group: {root}")
    return root


def verify_output(root, job):
    candidate = immutable(root / "candidate.json")
    receipt = immutable(root / "verification.json")
    verify_candidate(check_evidence(receipt), candidate["sha256"],
                     job["contract"]["sha256"], job["parent"]["sha256"])
    require(candidate["sha256"] != job["parent"]["sha256"], "unchanged candidate")
    return dict(candidate=candidate, verification=receipt)


def check_probe(probe, job):
    require(probe["acceptance_id"] == job["acceptance_id"] and
            probe["deployed_candidate_sha256"] == job["candidate"]["sha256"],
            "probe deployment mismatch")
    if probe.get("error"):
        return probe["error"] if probe["error"] in ABORT_REASONS else "ADAPTER_FAILED"
    require(type(probe["device_hits"]) is int and probe["device_hits"] >= 0,
            "missing runtime invocation count")
    if not probe["device_hits"]:
        return "NOT_INVOKED"
    if probe["correctness_passed"] is not True:
        return "CORRECTNESS_FAILED"
    require(probe["runtime_evidence"] and probe["correctness_evidence"],
            "missing probe artifacts")
    spec = check_evidence(job["contract"])["aisbench"]
    if "golden" in spec:
        reference = check_evidence(spec["golden"])
        require(isinstance(reference, dict) and reference and all(
            isinstance(tokens, list) and tokens and all(type(t) is int and t >= 0 for t in tokens)
            for tokens in reference.values()), "invalid golden token IDs")
        # Serialize for strict types as Python considers True == 1 and 1 == 1.0.
        if json.dumps(reference, sort_keys=True) != json.dumps(probe["token_ids"], sort_keys=True):
            return "CORRECTNESS_FAILED"
    return None


def comparison(root, job, binding):
    """Read each raw paired AISBench result. Guard limits come from the contract."""
    spec = check_evidence(job["contract"])["aisbench"]
    results = load(root / "pairs.json")
    require(results["acceptance_id"] == job["acceptance_id"], "stale AISBench run")
    require(results["deployed_candidate_sha256"] == job["candidate"]["sha256"],
            "deployment mismatch")
    pairs = results["pairs"]
    require(len(pairs) == spec.get("pairs", 3) >= 3, "incomplete pairs")
    guards = {"workload": True}
    primary = spec.get("primary", "output_token_throughput")
    rates = {"baseline": [], "candidate": []}
    sources, seen = [], set()
    for pair in pairs:
        for side in rates:
            path = (root / pair[side]).resolve(strict=True)
            path.relative_to(root)
            for artifact in (path, path.with_suffix(".csv")):
                artifact.resolve(strict=True).relative_to(root)
                key = (artifact.stat().st_dev, artifact.stat().st_ino)
                require(key not in seen, "reused measurement")
                seen.add(key)
            result = read_result(path, spec["requests"], spec["input_tokens"], spec["output_tokens"])
            sources.extend(result["sources"])
            m = result["metrics"]
            require(primary in ("output_token_throughput", "request_throughput")
                    or primary.endswith("_ms") and primary != "duration_ms", "invalid primary")
            rates[side].append(1 / m[primary] if primary.endswith("_ms") else m[primary])
            if side == "candidate":
                for name, limit in spec["max_latency_ms"].items():
                    require(name.endswith("_ms") and type(limit) in (float, int)
                            and math.isfinite(limit) and limit > 0, "invalid SLO")
                    guards[name] = guards.get(name, True) and m[name] <= limit
    return dict(binding, deployed_candidate_sha256=results["deployed_candidate_sha256"],
                baseline_rates=rates["baseline"], candidate_rates=rates["candidate"],
                guards=guards, sources=sources, threshold=spec.get("threshold", 0),
                whole_model_correctness_passed=results["whole_model_correctness_passed"],
                local_gain_verified=results.get("local_gain_verified", False))


def integrate(ledger, job, call):
    """One full-pool lease spans deployment, probes, paired trials and recovery."""
    task = job["task"]
    for field in ("candidate", "verification", "parent", "contract"):
        check_evidence(job[field])
    state = transition(ledger, "begin", task=task)
    row = next(x for x in state["queue"] if x["task"] == task)
    job = dict(job, acceptance_id=row["acceptance_id"])
    binding = dict(task=task, acceptance_id=job["acceptance_id"],
                   contract_sha256=state["contract"]["sha256"],
                   baseline_sha256=state["incumbent"]["sha256"],
                   candidate_sha256=row["candidate"]["sha256"])
    workspace = Path(job["workspace"])
    reason, evidence = None, None
    try:
        require(row["candidate"] == job["candidate"] and row["verification"] == job["verification"]
                and state["incumbent"] == job["parent"], "queued artifacts changed")
        probe = call("probe", job) / "probe.json"
        evidence = str(probe)
        probe_ref = immutable(probe)
        reason = check_probe(check_evidence(probe_ref), job)
        if not reason:
            root = call("measure", job)
            report = comparison(root, job, binding)
            check_evidence(probe_ref)
            report["probe"] = probe_ref
            path = workspace / "comparison.json"
            atomic(path, report)
            state = transition(ledger, "decide", report=path)
    except Quarantine:
        raise
    except subprocess.TimeoutExpired as exc:
        reason, evidence = "BENCHMARK_TIMEOUT", f"timeout after {exc.timeout}s in {workspace}"
    except (ValueError, KeyError, TypeError, FileNotFoundError, ZeroDivisionError) as exc:
        reason, evidence = "INVALID_EVIDENCE", repr(exc)
    except Exception as exc:
        reason, evidence = "ADAPTER_FAILED", repr(exc)
    if reason:
        path = workspace / "abort.json"
        atomic(path, dict(binding, reason=reason, evidence=evidence))
        state = transition(ledger, "abort", report=path)
    if state["rollback_required"]:
        root = call("rollback", dict(job, rollback=state["rollback_required"]))
        state = transition(ledger, "confirm-rollback", receipt=root / "rollback.json")
    return state
