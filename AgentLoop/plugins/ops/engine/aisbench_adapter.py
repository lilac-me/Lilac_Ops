"""Execute a site's actual AISBench command and preserve independent raw runs."""
import os
from pathlib import Path
import subprocess

from aisbench_result import read_result
from serial_acceptance import atomic, check_evidence, require


def command(argv, directory, context):
    # Keep the entire subprocess tree inside trial_runner.invoke's process group.
    require(isinstance(argv, list) and argv and all(isinstance(x, str) and x for x in argv),
            "expected a non-empty argv")
    directory.mkdir()
    path = directory / "input.json"
    atomic(path, context)
    env = dict(os.environ, AGENTLOOP_INPUT=str(path), AGENTLOOP_OUTPUT=str(directory))
    with (directory / "log").open("wb") as log:
        subprocess.run(argv, cwd=directory, env=env, stdout=log, stderr=subprocess.STDOUT,
                       check=True)


def measure(config, job, activate):
    spec = check_evidence(job["contract"])["aisbench"]
    pairs, probes = [], []
    count = spec.get("pairs", 3)
    require(type(count) is int and count >= 3, "at least three pairs")
    root = Path.cwd()
    for i in range(count):
        pair = {}
        # Alternate AB/BA to reduce time-order bias. Finish on the candidate.
        order = ("baseline", "candidate") if i % 2 == 0 else ("candidate", "baseline")
        for side in order:
            tag = f"{side}-{i}"
            context, probe = activate(side, tag)
            probes.append(probe)
            out = root / (tag + "-bench")
            command(config["aisbench"], out, context)
            paths = list(out.glob(config["common_glob"]))
            require(len(paths) == 1, f"expected one AISBench JSON in {out}")
            path = paths[0]
            require(path.suffix == ".json" and path.name != "input.json", "bad AISBench file")
            for item in (path, path.with_suffix(".csv")):
                item.resolve(strict=True).relative_to(out)
            read_result(path, spec["requests"], spec["input_tokens"], spec["output_tokens"])
            pair[side] = str(path.relative_to(root))
        pairs.append(pair)
    if count % 2 == 0:
        _, probe = activate("candidate", "restore-candidate")
        probes.append(probe)
    verified = check_evidence(job["verification"]) if "verification" in job else {}
    atomic(root / "pairs.json", dict(acceptance_id=job["acceptance_id"],
           local_gain_verified=verified.get("local_gain_verified") is True,
           deployed_candidate_sha256=job["candidate"]["sha256"],
           baseline_sha256=job["parent"]["sha256"], pairs=pairs, probes=probes,
           whole_model_correctness_passed=True))
