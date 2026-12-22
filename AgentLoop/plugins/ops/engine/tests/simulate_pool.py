"""Offline V3 demonstration. All data, workers, deployments and slots are synthetic."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serial_acceptance import atomic, check_evidence, immutable, load, sha, transition


def measurement(name, faster):
    duration = 800 if faster else 1000
    totals = {"Total Requests": 2, "Success Requests": 2, "Failed Requests": 0,
              "Total Input Tokens": 20, "Total Generated Tokens": 8,
              "Output Token Throughput": 8000 / duration,
              "Request Throughput": 2000 / duration, "Benchmark Duration": duration}
    atomic(Path(name), {key: {"total": value} for key, value in totals.items()})
    with Path(name).with_suffix(".csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["Performance Parameters", "Stage", "Average", "P99", "N"])
        for metric in ("TTFT", "TPOT", "ITL", "E2EL"):
            writer.writerow([metric, "total", 10, 12, 2])


def adapter(job):
    stage = job["stage"]
    mode = job.get("simulation", "gain")
    assert job["slots"] == json.loads(os.environ["AGENTLOOP_RESOURCE_SLOTS"])
    assert ("propose" == stage or "compile" == stage) == (not job["slots"])
    if stage in ("propose", "compile"):
        time.sleep(0.04)
        atomic(Path(stage + ".json"), {"synthetic": True, "task": job["task"]})
    elif stage in ("verify", "explore"):
        if mode == "missing":
            return
        if mode == "barrier":
            # Make overlap observable without depending on interpreter startup speed.
            barrier = Path(job["workspace"]).parent
            (barrier / (job["task"] + ".ready")).touch()
            deadline = time.monotonic() + 5
            while len(list(barrier.glob("*.ready"))) < 2:
                if time.monotonic() > deadline:
                    raise TimeoutError("no second slot")
                time.sleep(0.02)
        time.sleep(0.10)
        parent = job["parent"]["sha256"]
        path = Path("candidate.json")
        manifest = {"synthetic": True, "task": job["task"], "parent": parent}
        extra = {}
        if stage == "explore":
            data = job["branch"]
            previous = check_evidence(data["input"])
            index = data["index"]
            manifest["changes"] = previous.get("changes", []) + [data["change"]]
            branch = {k: data[k] for k in ("id", "index", "count", "input_sha256")}
            branch.update(rate=7 if index == 1 else 10, resources_passed=True,
                          workload_passed=True, cleanup_passed=True, slo_passed=True)
            if index > 1:
                last = check_evidence(data["previous_verification"])
                assert last["candidate_sha256"] == data["input_sha256"]
            if mode == "stop":
                branch["stop_reason"] = "No additional HBM available"
            if mode == "replay":
                branch["input_sha256"] = "wrong"
            if mode == "dirty":
                branch["cleanup_passed"] = False
            if mode == "unsafe":
                branch["resources_passed"] = False
            if job["changes_execution_shape"] and mode != "no_shape":
                atomic(Path("shape.json"), {"synthetic": True, "step": index})
                branch["shape_evidence"] = immutable("shape.json")
            extra["branch"] = branch
        atomic(path, manifest)
        atomic(Path("verification.json"), dict(
            parent_sha256="wrong" if mode == "bad_parent" else parent,
            contract_sha256=job["contract"]["sha256"], candidate_sha256=sha(path),
            original_verifier_passed=True, original_benchmark_passed=True,
            integration_correctness_passed=mode != "step_drift", runtime_mode_verified=True, **extra,
            verifier_artifacts=["synthetic"], benchmark_artifacts=["synthetic"]))
    elif stage == "rollback":
        if mode == "bad_rollback":
            raise SystemExit(1)
        atomic(Path("rollback.json"), dict(job["rollback"],
               restored_deployment_sha256=job["parent"]["sha256"],
               smoke_correctness_passed=True))
    else:
        binding = dict(acceptance_id=job["acceptance_id"],
                       deployed_candidate_sha256=job["candidate"]["sha256"])
        if stage == "probe":
            atomic(Path("probe.json"), dict(binding, device_hits=int(mode != "miss"),
                   correctness_passed=mode != "drift", runtime_evidence="synthetic",
                   correctness_evidence="synthetic"))
        elif stage == "measure":
            if mode == "timeout":
                time.sleep(30)
            pairs = []
            for i in range(3):
                pair = {"baseline": f"b{i}.json", "candidate": f"c{i}.json"}
                measurement(pair["baseline"], False)
                measurement(pair["candidate"], mode not in ("flat", "bad_rollback"))
                pairs.append(pair)
            if mode == "duplicate":
                pairs[1] = pairs[0]
            baseline = "not-incumbent" if mode == "wrong_baseline" else job["parent"]["sha256"]
            atomic(Path("pairs.json"), dict(binding, pairs=pairs, baseline_sha256=baseline,
                                             whole_model_correctness_passed=True))
        else:
            raise ValueError(stage)


def prepare(root, domains, slots=2):
    root = root.resolve()
    root.mkdir(exist_ok=True)
    base, contract = root / "baseline.json", root / "contract.json"
    atomic(base, {"synthetic": True})
    atomic(contract, {"synthetic": True, "aisbench": {
        "requests": 2, "input_tokens": 20, "output_tokens": 8, "max_latency_ms": {"ttft_p99_ms": 25}}})
    transition(root / "ledger", "init", contract=contract, baseline=base)
    command = [sys.executable, str(Path(__file__).resolve()), "--adapter"]
    stages = ("propose", "compile", "verify", "explore", "probe", "measure", "rollback")
    config = dict(initial_workers=6, max_workers=12, max_llm_concurrency=8,
                  max_compile_concurrency=2, timeout_seconds=10, backlog_limit=4,
                  lock_dir=str(root / "leases"), slots=[f"sim{i}" for i in range(slots)],
                  commands={d: {s: command for s in stages} for d in domains})
    plan = dict(contract_sha256=sha(contract), parent_sha256=sha(base), tasks=[])
    for i, domain in enumerate(domains):
        request = root / f"request{i}.json"
        data = {"synthetic": True}
        if domain == "kernel":
            data["route"] = {"action": "generate_fused", "plugin": "triton-op-generator"}
        atomic(request, data)
        plan["tasks"].append(dict(task=f"task_{i:03}", target=f"synthetic-{i}",
                                  request=str(request), domain=domain, changes_execution_shape=False))
    return config, plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--adapter", type=Path)
    group.add_argument("--demo", type=Path)
    args = parser.parse_args()
    if args.adapter:
        adapter(load(args.adapter))
    else:
        from adaptive_pool import run
        root = args.demo.resolve()
        root.mkdir(parents=True, exist_ok=False)
        cfg, plan = prepare(root, ["kernel"] * 4 + ["graph", "host", "memory", "communication"])
        plan["tasks"][2]["simulation"] = "flat"
        atomic(root / "config.json", cfg)
        atomic(root / "plan.json", plan)
        result = run(cfg, plan, root / "wave", root / "ledger")
        print("SYNTHETIC ONLY", json.dumps(result, indent=2))
        raise SystemExit(0 if result["status"] == "COMPLETE" else 1)
