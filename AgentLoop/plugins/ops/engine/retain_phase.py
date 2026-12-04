"""Record a measured inference optimization point and its next phase baseline."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import tempfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def passed_measurement(row):
    before, after = row["baseline"], row["candidate"]
    if len(before) < 3 or len(before) != len(after):
        raise ValueError("expected at least three paired measurements")
    if not all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in before + after):
        raise ValueError("phase rates must be finite and positive")
    threshold = row["threshold"]
    if type(threshold) not in (int, float) or not math.isfinite(threshold) or threshold < 0:
        raise ValueError("invalid phase gain threshold")
    noise = (max(before) - min(before)) / median(before)
    gain = median(after) / median(before) - 1
    return gain > 0 and gain >= max(threshold, noise)


def record(directory, contract, baseline, candidate, measurement):
    phase = measurement["stage"]
    if phase not in ("prefill", "decode", "mixed"):
        raise ValueError("expected a scheduler phase")
    rates = [measurement["stage_measurement"]]
    if measurement.get("stage_latency_improvement") is not None:
        rates.append(measurement["stage_latency_improvement"])
    results = [passed_measurement(row) for row in rates]
    guards = measurement["stage_guards"]
    if not guards or any(type(g.get("passed")) is not bool for g in guards.values()):
        raise ValueError("phase guards must have explicit outcomes")
    passed = any(results) and all(g["passed"] for g in guards.values())
    if measurement["stage_performance_passed"] is not passed:
        raise ValueError("phase decision disagrees with measured rates and guards")
    # These receipts describe performance points. Numeric failures discovered
    # by the caller must be resolved before using a candidate as an incumbent.
    if measurement.get("correctness_failed") is True:
        passed = False
    evidence = digest(json.dumps(measurement, sort_keys=True, allow_nan=False).encode())
    for value in (baseline, candidate, contract):
        if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("expected an immutable SHA256")
    if baseline == candidate:
        raise ValueError("candidate and incumbent must differ")
    row = dict(phase=phase, contract_sha256=contract, baseline_sha256=baseline,
               candidate_sha256=candidate, measurement_sha256=evidence,
               decision="ADOPT_PHASE_POINT" if passed else "KEEP_INCUMBENT",
               next_baseline_sha256=candidate if passed else baseline)
    whole = measurement.get("whole_model")
    if whole:
        row["measured_rollout_gain"] = whole["gain_fraction"]
        row["rollout_guards_passed"] = all(g["passed"] for g in whole["latency_guards"].values())
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{phase}.json"
    with (directory / f"{phase}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        history = json.loads(path.read_bytes()) if path.exists() else []
        if row in history:
            return row
        if history and (history[-1]["contract_sha256"] != contract or
                        history[-1]["next_baseline_sha256"] != baseline):
            raise ValueError("comparison uses a different workload contract or a stale phase baseline")
        with tempfile.NamedTemporaryFile(dir=directory, mode="w", delete=False) as stream:
            json.dump(history + [row], stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(stream.name, path)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True, help="frozen environment and workload contract")
    parser.add_argument("--baseline-manifest", type=Path, required=True)
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--measurement", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(record(args.ledger, digest(args.contract.read_bytes()),
                            digest(args.baseline_manifest.read_bytes()), digest(args.candidate_manifest.read_bytes()),
                            json.loads(args.measurement.read_bytes())), indent=2))
