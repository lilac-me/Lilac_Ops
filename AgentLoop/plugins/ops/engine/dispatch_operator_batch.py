#!/usr/bin/env python3
"""Dispatch reviewed Top-K operator tasks to independent CANNBot sessions.

Workers run concurrently in separate task directories. They MUST be given
exclusive resource slots by the operator; the wrapper is responsible for
mapping AGENTLOOP_RESOURCE_SLOT to real devices. No model patches are applied.
CLI completion is NOT acceptance.
"""
import argparse
import concurrent.futures
import json
from pathlib import Path
import re
import threading
import queue
from dispatch_operator_tasks import dispatch, read

TASK_RE = re.compile(r"task_[0-9]+\Z")


def run_batch(run, config, tasks, max_workers, slots):
    if not tasks or len(set(tasks)) != len(tasks) or not all(TASK_RE.fullmatch(t) for t in tasks):
        raise ValueError("use distinct, reviewed task_NNN identifiers")
    if max_workers < 1 or len(slots) < max_workers or len(set(slots)) != len(slots):
        raise ValueError("provide distinct exclusive --slot values for every concurrent worker")
    if any(not s or "/" in s or "\\" in s for s in slots):
        raise ValueError("invalid resource slot")
    # A queue of exclusive slots. No other run can share a slot unless the
    # deployment wrapper/resource manager enforces cross-run exclusivity.
    available = queue.Queue()
    quarantine = threading.Event()
    for slot in slots[:max_workers]:
        available.put(slot)

    def execute(task):
        # Never hang on queue.get when all slots have been quarantined.
        slot = None
        while slot is None:
            if quarantine.is_set():
                return {"task": task, "status": "SKIPPED_RESOURCE_QUARANTINE",
                        "acceptance": "NOT_VERIFIED"}
            try:
                slot = available.get(timeout=0.1)
            except queue.Empty:
                continue
        if quarantine.is_set():
            available.put(slot)
            return {"task": task, "status": "SKIPPED_RESOURCE_QUARANTINE",
                    "acceptance": "NOT_VERIFIED"}
        safe = False
        try:
            result, attempt = dispatch(
                run, task, config, "requests", selection_scope="task",
                extra_env={"AGENTLOOP_RESOURCE_SLOT": slot})
            safe = result.get("slot_safe_to_release") is True
            return {"task": task, "slot": slot, "result": result,
                    "manifest": str(attempt / "dispatch.json")}
        except BaseException:
            # If dispatch itself crashes, descendant liveness is unknown:
            # fail closed and stop allocating any further slots.
            quarantine.set()
            raise
        finally:
            if safe:
                available.put(slot)
            else:
                quarantine.set()
                # Leave the slot unavailable and stop launching queued jobs.

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(execute, task): task for task in tasks}
        results = []
        for future in concurrent.futures.as_completed(futures):
            try:
                results.append(future.result())
            except Exception as exc:
                results.append({"task": futures[future], "status": "DISPATCH_ERROR",
                                "error": str(exc), "acceptance": "NOT_VERIFIED"})
    return sorted(results, key=lambda row: tasks.index(row["task"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="existing profile analysis run with requests/task_*/")
    parser.add_argument("--config", required=True, help="actual CANNBot CLI configuration")
    parser.add_argument("--task", action="append", required=True, help="reviewed task_NNN; repeat")
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--slot", action="append", required=True,
                        help="exclusive NPU resource slot known to the wrapper; repeat")
    args = parser.parse_args()
    run = Path(args.run).resolve(strict=True)
    results = run_batch(run, read(args.config), args.task, args.max_workers, args.slot)
    out = run / "batch_dispatch_v2.json"
    out.write_text(json.dumps({"status": "CANDIDATES_UNVERIFIED", "tasks": results},
                              ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(out)
    return 0 if all(row.get("result", {}).get("status") == "CLI_COMPLETED_UNVERIFIED"
                    for row in results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
