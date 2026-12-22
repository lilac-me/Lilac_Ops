#!/usr/bin/env python3
"""Analyze a single copied vLLM-Ascend rank profile, no training dependencies."""
import argparse
from collections import defaultdict
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

from profile_contract import check_profile
from operator_routing import route_plan, generation_prompt

ROOT = Path(__file__).resolve().parents[3]
ANALYZER = ROOT / "skills/ops-skills/triton/profile-bottleneck-analyzer/scripts/parse_profile.py"


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def scheduler_phases(evidence, profile, rank, kernel_table):
    if evidence is None:
        return None
    try:
        record = json.loads(evidence.read_bytes())
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(record, dict) or "scheduler_ranges" not in record:
        return None
    if record.get("ep_rank") != rank or record.get("source_rank") != profile.name:
        raise ValueError("scheduler index belongs to a different rank or profile")
    expected_hash = record.get("kernel_details_sha256")
    if expected_hash and hashlib.sha256(Path(kernel_table).read_bytes()).hexdigest() != expected_hash:
        raise ValueError("kernel table differs from the scheduler index")
    labels = defaultdict(set)
    for marker in record["scheduler_ranges"]:
        info = marker["scheduler"]
        if info["rank"] != rank:
            raise ValueError("scheduler marker rank mismatch")
        enclosing = marker["enclosing_host_steps"]
        phase = info["phase"] if len(enclosing) == 1 and not info.get("dummy_run") and not info.get("is_profile") else "ambiguous"
        for name in enclosing:
            match = re.fullmatch(r"ProfilerStep#(\d+)", name)
            if not match:
                raise ValueError(f"unrecognized profiler step {name!r}")
            labels[int(match[1])].add(phase)
    return {phase: sorted(step for step, observed in labels.items() if observed == {phase})
            for phase in ("prefill", "decode", "mixed")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", required=True, help="one rank's extracted local profile")
    p.add_argument("--phase", choices=["prefill", "decode", "mixed", "unknown", "auto"], default="unknown")
    p.add_argument("--phase-evidence", help="scheduler index containing source_rank, ep_rank and scheduler_ranges, or a caller-provided evidence file")
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--model-root", required=True)
    p.add_argument("--source-map", help="JSON kernel name -> mapping")
    p.add_argument("--analyzer-config")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if args.rank < 0:
        p.error("rank must be nonnegative")
    if args.phase != "unknown" and not args.phase_evidence:
        p.error("phase requires actual scheduler/worker evidence; otherwise use unknown")
    evidence = Path(args.phase_evidence).resolve(strict=True) if args.phase_evidence else None
    if evidence and not evidence.is_file():
        p.error("phase evidence must be a file")
    model = Path(args.model_root).resolve(strict=True)
    if not model.is_dir():
        p.error("model-root must be a directory")
    profile = Path(args.profile).resolve(strict=True)
    contract = check_profile(profile)
    out = Path(args.out).resolve()
    phases = scheduler_phases(evidence, profile, args.rank, contract["kernel_details"]) if args.phase != "unknown" else None
    if args.phase == "auto":
        if not phases or not any(phases.values()):
            p.error("automatic phase analysis requires unambiguous scheduler-joined device steps")
        out.mkdir(parents=True, exist_ok=False)
        for phase, steps in phases.items():
            if steps:
                analyze(args, phase, steps, out / phase, evidence, profile, model, contract)
        write(out / "phase_steps.json", phases)
        return
    steps = phases[args.phase] if phases is not None else None
    if steps == []:
        p.error(f"no unambiguous {args.phase} steps in the scheduler evidence")
    analyze(args, args.phase, steps, out, evidence, profile, model, contract)


def analyze(args, phase, steps, out, evidence, profile, model, contract):
    out.mkdir(parents=True, exist_ok=False)
    write(out / "profile_contract.json", contract)
    command = [sys.executable, str(ANALYZER), str(profile), "-o", str(out)]
    if steps is not None:
        command += ["--step-ids", *map(str, steps)]
    if args.analyzer_config:
        command += ["--config", args.analyzer_config]
    subprocess.run(command, check=True)
    candidates = json.loads((out / "candidates.json").read_text())
    if not candidates["steady_steps"]:
        raise ValueError("no usable worker iteration IDs; adapt profiler export first")
    opportunities = json.loads((out / "opportunities.json").read_text())
    mapping = json.loads(Path(args.source_map).read_text()) if args.source_map else {}
    sources = {}
    for name, entry in mapping.items():
        if entry.get("source"):
            path = (model / entry["source"]).resolve()
            rel = str(path.relative_to(model))
            if path.is_file():
                sources[rel] = {"snapshot": str(path)}
    routes = route_plan(opportunities, candidates["candidates"], mapping, sources, model)
    # Training's MatMul MFU default is not appropriate for small-M decode.
    # Keep MFU as diagnostic evidence; do not assume compute-bound without roofline.
    for i, route in enumerate(routes):
        if route["objective"] == "matmul_mfu" and phase != "prefill":
            route["objective"] = "matmul_latency_or_mfu"
            route["note"] = "Select latency/bandwidth or MFU from actual shape and arithmetic intensity; no fixed MFU target."
        route["phase"] = phase
        route["rank"] = args.rank
        if route.get("plugin") and route["action"] != "resolve_implementation":
            task = out / "requests" / f"task_{i:03d}"
            task.mkdir(parents=True)
            write(task / "request.json", {"route": route, "model_root": str(model),
                   "source_map": mapping, "profile_dir": str(profile),
                   "output_dir": str(task), "phase_evidence": str(evidence) if evidence else None,
                   "scheduler_steps": steps, "shape_histograms": str(out / "shape_histograms.json") if steps is not None else None})
            (task / "prompt.txt").write_text(generation_prompt(route, workload="infer") +
                "\nFor dynamic shapes, use the measured shape frequencies for this workload and scheduler phase. "
                "Report the validated shapes and dispatch conditions so the serving run can count candidate and fallback calls. "
                "For parallel producer streams, use their measured overlap and the time their consumer becomes ready.\n" +
                "\nThis is inference: preserve real serving shape, request semantics, KV cache, graph mode, quantization and state. Do not apply changes automatically.\n")
            route["request"] = str(task / "request.json")
    write(out / "operator_routes.json", routes)
    write(out / "analysis_manifest.json", {"status": "ANALYZED_NOT_OPTIMIZED",
          "phase": phase, "phase_evidence": str(evidence) if evidence else None,
          "phase_verified_by_tool": steps is not None, "scheduler_steps": steps,
          "phase_evidence_sha256": hashlib.sha256(evidence.read_bytes()).hexdigest() if steps is not None else None,
          "rank": args.rank, "profile": str(profile),
          "model_root": str(model), "route_count": len(routes)})
    print(out / "analysis_manifest.json")


if __name__ == "__main__":
    main()
