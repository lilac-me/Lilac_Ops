#!/usr/bin/env python3
"""Exercise the real joint launcher using only synthetic fixtures in a new directory."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "skills/agentloop-train-opt/tests"))
sys.path.insert(0, str(ROOT / "plugins/ops/engine/tests"))
from test_loop import LoopTest
from simulate_pool import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new directory for synthetic artifacts")
    parser.add_argument("--training-fixture", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    # Reuse the training fixture (including its real gate checks) and V3's mock workers.
    training = LoopTest()
    training.setUp()
    try:
        if args.training_fixture:
            print(json.dumps(training.adapter(json.load(sys.stdin))))
            return
        out = args.out
        if out:
            out = out.resolve()
            out.mkdir(parents=True, exist_ok=False)
        else:
            out = Path(tempfile.mkdtemp(prefix="agentloop-synthetic-"))
        print(f"SYNTHETIC ONLY / 仅演示流程，无实机收益。输出目录 {out}", flush=True)
        (out / "SYNTHETIC_ONLY.txt").write_text("Offline demonstration only. No NPU measurements.\n")
        config, plan = prepare(out, ["kernel", "graph"], slots=1)
        plan["tasks"][1]["simulation"] = "flat"
        for key, data in [("policy", training.policy), ("config", config), ("plan", plan)]:
            (out / f"{key}.json").write_text(json.dumps(data), encoding="utf-8")
        cmd = [sys.executable, ROOT / "agentloop.py", "both", out / "runs",
               "--policy", out / "policy.json", "--budget", "8", "--config", out / "config.json",
               "--plan", out / "plan.json", "--ledger", out / "ledger"]
        subprocess.run([*cmd, "--dry-run"], check=True)
        subprocess.run([*cmd, "--adapter", sys.executable, Path(__file__).resolve(),
                        "--training-fixture"], check=True)
    finally:
        training.doCleanups()


if __name__ == "__main__":
    main()
