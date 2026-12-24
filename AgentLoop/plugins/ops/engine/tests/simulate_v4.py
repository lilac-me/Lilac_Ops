"""SYNTHETIC ONLY. Exercise the production V4 orchestration without NPU or LLM."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serial_acceptance import atomic, check_evidence, immutable, load
from simulate_pool import measurement, prepare


def setup(root, mode="normal"):
    cfg, seed = prepare(root, ["graph", "kernel"])
    cfg.update(timeout_seconds=60, convergence={"max_trials": 5})
    prefix = [sys.executable, str(Path(__file__).resolve()), "--fixture", str(root), "--mode", mode]
    site = root / "runtime.json"
    switch = prefix + ["--action", "switch"]
    atomic(site, dict(switch={"restart": [switch], "recapture": [switch], "hot": [switch]},
                      inspect=prefix + ["--action", "inspect"],
                      aisbench=prefix + ["--action", "bench"], common_glob="perf.json"))
    recipe = dict(domain="graph", signal="fallback", target="decode.graph",
                  hypothesis="cover the missing graph bucket", change="graph",
                  request=immutable(seed["tasks"][0]["request"]))
    path = Path(seed["tasks"][1]["request"])
    request = load(path)
    request["route"].update(name="Norm", phase="decode")
    atomic(path, request)
    cfg["v4"] = dict(runtime=str(site), observe=prefix + ["--action", "observe"],
                     max_waves=4, wave_size=2, recipes=[recipe],
                     experience_dir=str(root / "experience"),
                     context=dict(model="toy", topology="sim", software="test", workload="two"))
    atomic(root / "config.json", cfg)
    return cfg


def fixture(root, mode, action, path):
    live = root / "live.json"
    job = load(path or os.environ["AGENTLOOP_INPUT"])
    if action == "observe":
        assert job["parent"] == load(live)
        data = dict(parent_sha256=job["parent"]["sha256"], observation_id=job["observation_id"],
                    contract_sha256=job["contract"]["sha256"])
        signal = dict(duration_us=100, waits=[[0, 30], [10, 45]], hidden=[[0, 20]])
        atomic(Path("trace.json"), dict(synthetic=True, **data))
        if mode == "stale":
            data["parent_sha256"] = "old"
        if job["feedback"]:
            assert job["history"]
        if "task" in check_evidence(job["parent"]):
            data.update(signals={"decode.Norm": signal}, routes=[immutable(root / "request1.json")])
        else:
            data.update(signals={"fallback": signal})
        atomic(Path("observation.json"), dict(data, evidence=immutable("trace.json")))
    elif action == "advisor":
        assert not job["slots"]
        obs = check_evidence(job["observation"])
        assert obs["parent_sha256"] == job["parent"]["sha256"]
        plan = {k: obs[k] for k in ("parent_sha256", "contract_sha256", "observation_id")}
        atomic(Path("advice.json"), dict(plan, opportunities=[dict(
            hypothesis="a new graph bucket", target="decode.new", change="graph",
            domain="graph", signal="fallback", request=immutable(root / "request0.json"))]))
    elif action == "switch":
        if mode == "dirty" and job["stage"] == "rollback":
            raise RuntimeError("restoration unavailable")
        atomic(live, job["manifest"])
    elif action == "inspect":
        assert job["manifest"] == load(live)
        missed = mode in ("miss", "dirty") and job["stage"] == "probe"
        atomic(Path("probe.json"), dict(activation_id=job["activation_id"],
               acceptance_id=job["acceptance_id"], deployed_candidate_sha256=load(live)["sha256"],
               device_hits=int(not missed), replay_verified=True, correctness_passed=True,
               runtime_evidence="synthetic", correctness_evidence="synthetic"))
    elif action == "bench":
        assert job["manifest"] == load(live)
        if mode == "invalid" and job["stage"] == "measure":
            raise RuntimeError("measurement unavailable")
        # Only the first change helps. Both sides in the next wave include it.
        faster = "task" in check_evidence(load(live))
        if mode == "regress" and job["stage"] == "final":
            faster = False
        measurement("perf.json", faster)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", type=Path)
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--mode")
    parser.add_argument("--action")
    parser.add_argument("job", nargs="?")
    args = parser.parse_args()
    if args.demo:
        from optimization_loop import run
        root = args.demo.resolve()
        root.mkdir(parents=True, exist_ok=False)
        report = run(setup(root), root / "run", root / "ledger")
        print("SYNTHETIC ONLY", json.dumps(report, indent=2))
    else:
        fixture(args.fixture, args.mode, args.action, args.job)
