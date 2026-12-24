"""V4 deployment, readiness, device checks, paired benchmarks and rollback.

Only trusted site configuration supplies executable commands. Manifests and
planner responses are data. A persistent service must live in a site supervisor.
"""
from pathlib import Path
import sys
import time
import uuid

from aisbench_adapter import command, measure
from serial_acceptance import atomic, check_evidence, immutable, load, require
from trial_runner import check_probe


def activate(config, job, side, tag):
    ref = job["parent" if side == "baseline" else "candidate"]
    check_evidence(ref)
    check_evidence(job["contract"])
    mode = job.get("deployment", "restart")
    if side == "baseline" or job["stage"] in ("rollback", "restore", "calibrate", "final"):
        mode = "restart"
    root = Path.cwd()
    context = dict(manifest=ref, contract=job["contract"], side=side, mode=mode,
                   slots=job["slots"], acceptance_id=job["acceptance_id"],
                   activation_id=uuid.uuid4().hex, stage=job["stage"], tag=tag)
    for index, argv in enumerate(config["switch"][mode]):
        command(argv, root / f"{tag}-switch-{index}", context)
    # Each command writes in a fresh directory. Exit status alone proves nothing.
    for attempt in range(config.get("ready_attempts", 1)):
        folder = root / f"{tag}-inspect-{attempt}"
        command(config["inspect"], folder, context)
        receipt = immutable(folder / "probe.json")
        probe = check_evidence(receipt)
        require(probe["activation_id"] == context["activation_id"], "stale activation")
        require(type(probe.get("ready", True)) is bool, "invalid readiness response")
        if probe.get("ready", True):
            break
        time.sleep(config.get("ready_interval", 1))
    else:
        raise RuntimeError("service did not become ready")
    require(probe["acceptance_id"] == context["acceptance_id"] and
            probe["deployed_candidate_sha256"] == ref["sha256"], "wrong live deployment")
    check_evidence(ref)
    reason = check_probe(probe, dict(job, candidate=ref))
    if mode == "recapture" and probe.get("replay_verified") is not True:
        reason = reason or "GRAPH_RECAPTURE_FAILED"
    if reason:
        if job["stage"] == "probe":
            atomic(root / "probe.json", dict(probe, error=reason))
            return context, receipt
        raise ValueError(reason)
    if job["stage"] == "probe":
        atomic(root / "probe.json", probe)
    return context, receipt


def run(config, job):
    stage = job["stage"]
    if stage == "probe":
        activate(config, job, "candidate", stage)
    elif stage in ("measure", "calibrate", "final"):
        measure(config, job, lambda side, tag: activate(config, job, side, tag))
    elif stage in ("rollback", "restore"):
        _, receipt = activate(config, job, "baseline", stage)
        atomic(Path("rollback.json"), dict(job.get("rollback", {}), probe=receipt,
               restored_deployment_sha256=job["parent"]["sha256"], smoke_correctness_passed=True))
    else:
        raise ValueError("unsupported stage")


if __name__ == "__main__":
    config = check_evidence({"path": sys.argv[1], "sha256": sys.argv[2]})
    run(config, load(sys.argv[3]))
