#!/usr/bin/env python3
"""Dispatch a reviewed operator task to its configured CANNBot Agent CLI.

This is execution orchestration only. CLI exit zero is not precision/performance
acceptance, and the runner never applies patches to the model.
"""
import argparse
import errno
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
import uuid

PLUGINS = {"triton-op-generator", "tilelang2ascendc-ops-generator"}
ACTIONS = {"optimize_existing", "generate_fused", "generate_replacement"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dispatch(run, task_name, config, task_root, selection_scope="run", extra_env=None):
    if not re.fullmatch(r"task_[0-9]+", task_name):
        raise ValueError("select an explicit reviewed task_NNN")
    run = Path(run).resolve(strict=True)
    if task_root == "generation_requests":
        # Training must match the one generation task selected by model_hotspot.
        state = read(run / "state.json")
        selected = state.get("selected_operator") or {}
        if (state.get("status") != "READY" or selected.get("kind") != "generation"
                or selected.get("task") != task_name or selection_scope != "run"):
            raise ValueError("only the selected generation task of this READY training run can be dispatched")
    elif task_root != "requests":
        raise ValueError("unknown request directory")
    base = (run / task_root).resolve(strict=True)
    base.relative_to(run)
    task = (base / task_name).resolve(strict=True)
    task.relative_to(base)
    request_path = task / "request.json"
    prompt_path = task / "prompt.txt"
    request = read(request_path)
    route = request["route"]
    plugin = route.get("plugin")
    if plugin not in PLUGINS or route.get("action") not in ACTIONS:
        raise ValueError("task is not routable to a CANNBot operator plugin")
    if Path(request["output_dir"]).resolve() != task:
        raise ValueError("request output_dir does not match selected task")
    model = Path(request["model_root"]).resolve(strict=True)
    if not model.is_dir():
        raise ValueError("model_root must exist")
    commands = config.get("commands", {})
    argv = commands.get(plugin)
    if not isinstance(argv, list) or not argv or not all(isinstance(a, str) and a for a in argv):
        raise ValueError(f"configure the actual installed Agent CLI for {plugin}")
    if not any("{request}" in a or "{prompt}" in a or "{prompt_file}" in a for a in argv):
        raise ValueError("command must receive request or prompt")
    timeout = config.get("timeout_seconds", 7200)
    if type(timeout) is not int or timeout <= 0:
        raise ValueError("timeout_seconds must be positive integer")
    # Freeze the chosen optimization unit for this analysis run. Exclusive create
    # also rejects concurrent attempts to select different candidates.
    if selection_scope not in ("run", "task"):
        raise ValueError("selection_scope must be run or task")
    selection = run / ("selected_operator.json" if selection_scope == "run"
                       else f"selected_operator_{task_name}.json")
    record = {"task": task_name, "plugin": plugin, "name": route.get("name")}
    try:
        with selection.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, ensure_ascii=False)
    except FileExistsError:
        if read(selection) != record:
            raise ValueError("one operator per run; create a fresh baseline and analysis for the next candidate")
    prompt = prompt_path.read_text(encoding="utf-8")
    replacements = {"{request}": str(request_path), "{prompt}": prompt,
                    "{prompt_file}": str(prompt_path), "{plugin}": plugin,
                    "{output_dir}": str(task), "{model_root}": str(model)}
    # Single-pass placeholder substitution: never expand placeholders embedded
    # in the prompt or source paths themselves.
    pattern = re.compile("|".join(re.escape(k) for k in replacements))
    command = [pattern.sub(lambda m: replacements[m.group(0)], a) for a in argv]
    attempt = task / ("dispatch_" + uuid.uuid4().hex[:12])
    attempt.mkdir()
    env = dict(os.environ, AGENTLOOP_CANNBOT_PLUGIN=plugin,
               AGENTLOOP_OPERATOR_REQUEST=str(request_path),
               AGENTLOOP_OPERATOR_OUTPUT_DIR=str(task))
    if extra_env:
        env.update(extra_env)
    result = {"plugin": plugin, "action": route["action"], "request": str(request_path),
              "status": "CLI_FAILED", "acceptance": "NOT_VERIFIED"}
    start = time.monotonic()
    result["slot_safe_to_release"] = True
    proc = None
    try:
        with (attempt / "command.log").open("w", encoding="utf-8") as log:
            proc = subprocess.Popen(command, cwd=task, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = proc.wait(timeout=timeout)
                result["exit_code"] = code
                if code == 0:
                    result["status"] = "CLI_COMPLETED_UNVERIFIED"
                    if group_alive(proc.pid):
                        result["status"] = "CLI_INCOMPLETE_DESCENDANTS"
                        result["error"] = "CLI leader exited while child processes remained; cleaned before slot reuse"
            except subprocess.TimeoutExpired:
                result["status"] = "CLI_TIMEOUT"
                result["error"] = f"Agent CLI exceeded {timeout}s"
            finally:
                # IMPORTANT: leader exit != descendant exit. The device slot
                # cannot be reused merely because proc.wait() returned.
                clean = cleanup_group(proc)
                result["slot_safe_to_release"] = clean
                if not clean:
                    result["status"] = "UNSAFE_PROCESS_REMAINS"
                    result["acceptance"] = "NOT_VERIFIED"
                    result["error"] = "process group survived cleanup; quarantine NPU slot"
    except Exception as exc:
        result["error"] = str(exc)
        result["status"] = "CLI_FAILED"
        if proc is not None:
            # Any unexpected cleanup error must fail closed, including after
            # the leader has exited. Do not trust the pre-cleanup default.
            try:
                result["slot_safe_to_release"] = cleanup_group(proc)
            except Exception:
                result["slot_safe_to_release"] = False
            if not result["slot_safe_to_release"]:
                result["status"] = "UNSAFE_PROCESS_REMAINS"
    finally:
        result["elapsed_seconds"] = round(time.monotonic() - start, 3)
        (attempt / "dispatch.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result, attempt



def group_alive(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def cleanup_group(proc, grace_seconds=5.0):
    """Reap the leader AND verify its process group is gone before slot reuse.

    Descendants that call setsid()/escape the group require external cgroup/job
    isolation. If still alive after SIGKILL, caller MUST quarantine the slot.
    """
    pgid = proc.pid   # Popen(start_new_session=True) makes pid == pgid
    if group_alive(pgid):
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + grace_seconds
    while group_alive(pgid) and time.monotonic() < deadline:
        try:
            proc.wait(timeout=0.05)
        except subprocess.TimeoutExpired:
            pass
        time.sleep(0.05)
    if group_alive(pgid):
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + grace_seconds
    while group_alive(pgid) and time.monotonic() < deadline:
        try:
            proc.wait(timeout=0.05)
        except subprocess.TimeoutExpired:
            pass
        time.sleep(0.05)
    try:
        proc.wait(timeout=0.2)
    except subprocess.TimeoutExpired:
        pass
    return not group_alive(pgid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--config", required=True, help="actual installed Agent CLI argv per plugin")
    parser.add_argument("--task", required=True, action="append",
                        help="single reviewed task_NNN")
    args = parser.parse_args()
    # Resolve by the producer's directory, never by model or operator names.
    roots = [name for name in ("generation_requests", "requests")
             if (Path(args.run) / name).is_dir()]
    if len(roots) != 1:
        parser.error("expected a single training or inference request directory; use separate runs")
    task_root = roots[0]
    config = read(args.config)
    if len(args.task) != 1:
        parser.error("one operator task per run; use one --task")
    success = True
    for task in args.task:
        result, attempt = dispatch(args.run, task, config, task_root)
        print(attempt / "dispatch.json", flush=True)
        success = success and result["status"] == "CLI_COMPLETED_UNVERIFIED"
    return 0 if success else 2


if __name__ == "__main__":
    raise SystemExit(main())
