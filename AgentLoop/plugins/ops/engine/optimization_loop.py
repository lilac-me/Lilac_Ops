#!/usr/bin/env python3
"""Bounded, evidence-driven vLLM-Ascend experiments using the V3 single writer."""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys
import uuid

from adaptive_pool import positive, reserve, run_reserved, validate, validate_config
from experience_store import recent, remember
from feedback_analyzer import analyze, metrics, write_report
from opportunity_planner import check_binding, plan
from profile_ingest import ingest
from roadmap import Progress
from serial_acceptance import (atomic, check_evidence, immutable, load, paired_gain,
                               pass_guards, require)
from trial_runner import Quarantine, comparison, invoke


def prepare(config, state):
    cfg = deepcopy(config)
    opts = cfg["v4"]
    validate_config(cfg, state)
    for key in ("contract", "initial", "incumbent"):
        check_evidence(state[key])
    require(positive(opts["max_waves"]) and positive(opts["wave_size"]), "bound wave count and size")
    require({"max_trials", "max_wall_seconds"}.intersection(cfg.get("convergence", {})),
            "configure a persistent search limit")
    runtime = immutable(opts["runtime"])
    site = check_evidence(runtime)
    switches = site["switch"]
    require("restart" in switches and set(switches) <= {"restart", "hot", "recapture"},
            "invalid deployment strategies")
    require(all(isinstance(commands, list) and commands for commands in switches.values()),
            "missing deployment commands")
    require(positive(site.get("ready_attempts", 1)) and site["common_glob"],
            "check readiness and AISBench paths")
    args = [site["aisbench"], site["inspect"], opts["observe"]]
    if "advisor" in opts:
        args.append(opts["advisor"])
    args.extend(command for steps in switches.values() for command in steps)
    adapter = [sys.executable, str(Path(__file__).with_name("runtime_adapter.py").resolve()),
               runtime["path"], runtime["sha256"]]
    for stages in cfg["commands"].values():
        require("propose" in stages and ("verify" in stages or "explore" in stages),
                "missing worker adapters")
        stages.update(probe=adapter, measure=adapter, rollback=adapter)
        args.extend(stages.values())
    require(all(isinstance(argv, list) and argv and all(isinstance(x, str) and x for x in argv)
                for argv in args), "configure non-empty argv arrays")
    for recipe in opts.get("recipes", []):
        require(recipe["domain"] in cfg["commands"], "recipe needs a configured worker")
        check_evidence(recipe["request"])
    if "experience_dir" in opts:
        recent(opts)
    return cfg, adapter, switches


def restore(cfg, adapter, root, state, version):
    ref = state[version]
    job = dict(workspace=str(root), parent=ref, contract=state["contract"],
               acceptance_id=uuid.uuid4().hex)
    out = invoke(adapter, "restore", job, cfg["slots"], cfg["timeout_seconds"])
    receipt = load(out / "rollback.json")
    require(receipt["restored_deployment_sha256"] == ref["sha256"] and
            receipt["smoke_correctness_passed"] is True, "unconfirmed restoration")
    return dict(status="RESTORED", deployment=ref, receipt=immutable(out / "rollback.json"))


def paired_check(cfg, adapter, root, state, stage, floor=0):
    """A/A and final comparison do not write to the promotion ledger."""
    current = state["incumbent"]
    baseline = current if stage == "calibrate" else state["initial"]
    job = dict(workspace=str(root), parent=baseline, candidate=current,
               contract=state["contract"], acceptance_id=uuid.uuid4().hex,
               deployment="restart", noise_floor=floor)
    binding = dict(acceptance_id=job["acceptance_id"], baseline_sha256=baseline["sha256"],
                   candidate_sha256=current["sha256"], contract_sha256=state["contract"]["sha256"])
    try:
        out = invoke(adapter, stage, job, cfg["slots"], cfg["timeout_seconds"])
        report = comparison(out, job, binding)
        gain, noise, passed = paired_gain(report)
        require(report["whole_model_correctness_passed"] is True, "whole model failed")
        path = root / (stage + ".json")
        atomic(path, report)
        result = dict(report=immutable(path), metrics=metrics(report), gain=gain,
                      noise=noise, passed=passed and pass_guards(report))
        if stage == "calibrate":
            result["drift"] = result.pop("gain")
            samples = report["baseline_rates"] + report["candidate_rates"]
            result["floor"] = max(samples) / min(samples) - 1
            spec = check_evidence(state["contract"])["aisbench"]
            require(all(sample["metrics"][name] <= limit for sample in report["samples"]
                        for name, limit in spec["max_latency_ms"].items()), "A/A baseline violates SLO")
            result["passed"] = True
    except Quarantine:
        # A process may still own the device. Do not start a competing deployment.
        raise
    except Exception:
        restore(cfg, adapter, root, state, "incumbent")
        raise
    # The last activation always leaves the current incumbent live and verified.
    return result


def observe(cfg, folder, state, spent):
    opts = cfg["v4"]
    job = dict(workspace=str(folder), observation_id=uuid.uuid4().hex,
               parent=state["incumbent"], contract=state["contract"],
               feedback=spent["feedback"][-50:], domains=list(cfg["commands"]),
               history=recent(opts) if "experience_dir" in opts else [])
    out = invoke(opts["observe"], "observe", job, cfg["slots"], cfg["timeout_seconds"])
    ref = immutable(out / "observation.json")
    data = check_evidence(ref)
    check_binding(data, job)
    require(isinstance(data["signals"], dict) and check_evidence(data["evidence"]),
            "expected signals and fresh measurement evidence")
    if data.get("profiles"):
        ingest(data, opts, folder, cfg["timeout_seconds"])
        atomic(folder / "analyzed.json", data)
        ref = immutable(folder / "analyzed.json")
    suggestions = []
    if "advisor" in opts:
        job.update(observation=ref, allowed_domains=opts.get("discover", []))
        out = invoke(opts["advisor"], "advisor", job, [], cfg["timeout_seconds"])
        advice = load(out / "advice.json")
        check_binding(advice, job)
        suggestions = advice["opportunities"]
        require(isinstance(suggestions, list), "invalid advice")
    check_evidence(ref)
    check_evidence(data["evidence"])
    return data, suggestions


def execute(cfg, adapter, switches, root, ledger, state):
    opts = cfg["v4"]
    path = ledger / "v4_progress.json"
    spent = load(path) if path.exists() else dict(feedback=[], costs={}, waves=0,
                contract=state["contract"], initial=state["initial"])
    require(all(spent[k] == state[k] for k in ("contract", "initial")), "wrong search ledger")
    progress = Progress(cfg, ledger, state)

    def limit():
        return (progress.stop_reason() or ("TRIAL_LIMIT" if progress.at_capacity() else None)
                or ("WAVE_LIMIT" if spent["waves"] >= opts["max_waves"] else None))

    if limit():
        return dict(status=limit(), incumbent=state["incumbent"], waves=[], progress=progress.summary())
    # Include calibration, profiling and advisory work in the wall clock.
    atomic(progress.path, progress.data)
    calibration = paired_check(cfg, adapter, root, state, "calibrate")
    floor = calibration["floor"]
    summary = dict(calibration=calibration, initial=state["initial"], waves=[])
    while not limit():
        spent["waves"] += 1
        atomic(path, spent)
        folder = root / f'wave-{spent["waves"]:04d}'
        folder.mkdir()
        evidence, advice = observe(cfg, folder, state, spent)
        wave, details = plan(cfg, state, ledger, opts, evidence, advice, spent, switches, floor)
        atomic(folder / "opportunities.json", details)
        if not wave["tasks"]:
            status = "EXHAUSTED"
            break
        if progress.stop_reason():
            status = progress.stop_reason()
            break
        jobs = validate(cfg, wave, state)
        result = run_reserved(cfg, wave, folder, ledger, state, jobs)
        state = load(ledger / "acceptance_state.json")
        validate_config(cfg, state)
        progress = Progress(cfg, ledger, state)
        feedback = analyze(folder, wave["tasks"], result, state)
        atomic(folder / "feedback.json", feedback)
        costs = Counter(spent["costs"])
        for row in feedback:
            costs[row["lane"]] += row["slot_seconds"]
        spent["costs"] = dict(costs)
        spent["feedback"].extend(feedback)
        atomic(path, spent)
        if "experience_dir" in opts:
            remember(opts, feedback)
        summary["waves"].append(dict(folder=str(folder), status=result["status"], feedback=feedback))
        if result["status"] not in ("COMPLETE", "REPROFILE_REQUIRED", "REVIEW_REQUIRED"):
            status = result["status"]
            break
    else:
        status = limit()
    summary.update(status=status, incumbent=state["incumbent"], slot_seconds=spent["costs"],
                   progress=progress.summary())
    if state["incumbent"] != state["initial"]:
        atomic(root / "summary.json", dict(summary, status="FINAL_PENDING"))
        final = paired_check(cfg, adapter, root, state, "final", floor)
        summary["final"] = final
        if not final["passed"]:
            summary.update(status="FINAL_REVIEW_REQUIRED", stop_reason=status)
    return summary


def run(config, root, ledger, dry_run=False, restore_version=None):
    root, ledger = Path(root).resolve(), Path(ledger).resolve()
    state = load(ledger / "acceptance_state.json")
    cfg, adapter, switches = prepare(config, state)
    if dry_run:
        return dict(status="CONFIG_ONLY", domains=list(cfg["commands"]),
                    modes=list(switches), incumbent=state["incumbent"])
    root.mkdir(parents=True, exist_ok=False)
    with reserve(cfg, root, ledger):
        try:
            require(load(ledger / "acceptance_state.json") == state, "ledger changed")
            if restore_version:
                require(restore_version in ("initial", "incumbent"), "unknown restore target")
                result = restore(cfg, adapter, root, state, restore_version)
            else:
                result = execute(cfg, adapter, switches, root, ledger, state)
            atomic(root / "summary.json", result)
            if not restore_version:
                write_report(root, load(ledger / "acceptance_state.json"), result)
            return result
        except BaseException as exc:
            atomic(root / "failure.json", dict(status="QUARANTINED", error=repr(exc)))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "run", "ledger"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--restore", choices=("initial", "incumbent"))
    args = parser.parse_args()
    summary = run(load(args.config), args.run, args.ledger, args.dry_run, args.restore)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    raise SystemExit(2 if summary["status"] in ("FAILED", "FINAL_REVIEW_REQUIRED") else 0)
