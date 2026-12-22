#!/usr/bin/env python3
"""Run AgentLoop training, inference V3, or both with independent evidence."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / "skills/agentloop-train-opt/scripts/run_loop.py"
INFER = ROOT / "plugins/ops/engine/adaptive_pool.py"


def execute(command):
    """Leave stderr and adapter diagnostics visible. Keep full results in the native run."""
    proc = subprocess.run(command, stdout=subprocess.PIPE, text=True)
    try:
        result = json.loads(proc.stdout)
    except json.JSONDecodeError:
        sys.stderr.write(proc.stdout)
        raise SystemExit(proc.returncode or 1)
    return proc.returncode, result


def both(argv):
    parser = argparse.ArgumentParser(prog="agentloop.py both", description=__doc__)
    parser.add_argument("workspace", type=Path, help="dedicated parent of train/ and infer/")
    parser.add_argument("--policy", required=True, type=Path, help="training gate policy")
    parser.add_argument("--budget", required=True, type=int, help="training cold starts including A/A")
    parser.add_argument("--config", required=True, type=Path, help="inference worker configuration")
    parser.add_argument("--plan", required=True, type=Path, help="reviewed V3 task plan")
    parser.add_argument("--ledger", required=True, type=Path, help="initialized V3 acceptance ledger")
    parser.add_argument("--dry-run", action="store_true", help="validate inputs without launching either workload")
    parser.add_argument("--adapter", nargs=argparse.REMAINDER, help="training adapter argv, must come last")
    args = parser.parse_args(argv)
    root = args.workspace.resolve()
    train_dir, infer_dir = root / "train", root / "infer"
    if train_dir.is_symlink() or infer_dir.is_symlink() or infer_dir.exists():
        parser.error("use a dedicated workspace with a fresh infer/ directory")
    ledger = args.ledger.resolve()
    if any(ledger == d or d in ledger.parents or ledger in d.parents for d in (train_dir, infer_dir)):
        parser.error("keep the inference ledger separate from the run directories")
    if args.budget < 2:
        parser.error("training budget must cover at least two control measurements")

    sys.path.insert(0, str(TRAIN.parent))
    from training_gate import check_policy
    check_policy(json.loads(args.policy.read_text(encoding="utf-8")))

    train = [sys.executable, TRAIN, train_dir, "--policy", args.policy, "--budget", str(args.budget)]
    if args.adapter:
        train += ["--adapter", *args.adapter]
    infer = [sys.executable, INFER, "--run", infer_dir, "--ledger", ledger,
             "--config", args.config, "--plan", args.plan]
    # Validate V3 before spending training resources. The pool rechecks the ledger at launch.
    code, plan = execute([*infer, "--dry-run"])
    if code or plan.get("status") != "PLAN_ONLY":
        print(json.dumps(plan, ensure_ascii=False))
        return code or 1
    if args.dry_run:
        print(json.dumps({"status": "PLAN_ONLY", "train": {"directory": str(train_dir),
                          "budget": args.budget}, "infer": {"directory": str(infer_dir), **plan}},
                         ensure_ascii=False, indent=2))
        return 0

    code, training = execute(train)
    summary = {"train": {"status": training["status"], "exit_code": code, "directory": str(train_dir)},
               "infer": {"status": "NOT_STARTED", "directory": str(infer_dir)}}
    if "trials" in training:
        summary["train"]["trials"] = [t["status"] for t in training["trials"]]
        summary["train"]["retained"] = bool(training.get("retained"))
    if code == 3:
        summary["train"].update(training)  # Preserve the adapter request and result paths.
    # A completed search without a gain is independent of inference. A pending or
    # blocked search must release its resources before the second workflow starts.
    if code == 0 or (code == 2 and training["status"] == "EXHAUSTED"):
        infer_code, inference = execute(infer)
        summary["infer"].update(status=inference["status"], exit_code=infer_code,
                                tasks=inference.get("tasks", {}))
        code = infer_code or code
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    (root / "summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "infer", "both"])
    parser.add_argument("args", nargs=argparse.REMAINDER, help="use <mode> --help for workflow options")
    args = parser.parse_args()
    if args.mode == "both":
        return both(args.args)
    # Preserve native signals, stdout, working directory and continuation codes.
    script = TRAIN if args.mode == "train" else INFER
    os.execv(sys.executable, [sys.executable, str(script), *args.args])


if __name__ == "__main__":
    raise SystemExit(main())
