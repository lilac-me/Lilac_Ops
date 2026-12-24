#!/usr/bin/env python3
"""Run a bounded wave of reviewed V3 inference tasks on an exclusive pool."""
import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
import fcntl
import json
import math
from pathlib import Path
import re
import time

from dispatch_operator_tasks import ACTIONS, PLUGINS
from roadmap import Progress, fingerprint, limits
from serial_acceptance import atomic, check_evidence, immutable, load, require, transition
from trial_runner import Quarantine, integrate, invoke, verify_exploration, verify_output


IDENTIFIER = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*")


def full_pool(job):
    return job["domain"] != "kernel" or "exploration" in job


def positive(n):
    return type(n) is int and n > 0


def validate_config(config, state):
    require(not state["active"] and not state["rollback_required"], "recover ledger first")
    check_evidence(state["incumbent"])
    spec = check_evidence(state["contract"])["aisbench"]
    if "golden" in spec:
        require(check_evidence(spec["golden"]), "empty golden set")
    require(all(positive(spec[k]) for k in ("requests", "input_tokens", "output_tokens"))
            and positive(spec.get("pairs", 3)) and spec.get("pairs", 3) >= 3
            and isinstance(spec["max_latency_ms"], dict), "invalid AISBench contract")
    metrics = {"ttft", "e2el"}
    if spec["output_tokens"] > spec["requests"]:
        metrics.update({"tpot", "itl"})
    latencies = {f"{k}_{stat}_ms" for k in metrics for stat in ("average", "p99")}
    require(spec.get("primary", "output_token_throughput") in
            latencies | {"output_token_throughput", "request_throughput"}, "invalid primary")
    for key, limit in spec["max_latency_ms"].items():
        require(key in latencies and type(limit) in (int, float)
                and math.isfinite(limit) and limit > 0, "invalid SLO")
    threshold = spec.get("threshold", 0)
    require(type(threshold) in (float, int) and math.isfinite(threshold)
            and threshold >= 0, "invalid threshold")
    for name in ("initial_workers", "max_workers", "max_llm_concurrency",
                 "max_compile_concurrency", "timeout_seconds", "backlog_limit"):
        require(positive(config[name]), f"invalid {name}")
    require(config["initial_workers"] <= config["max_workers"], "initial exceeds max")
    limits(config)
    require(config.get("proposal_order", "roadmap") in ("roadmap", "adaptive", "listed"),
            "invalid proposal_order")
    slots = config["slots"]
    require(isinstance(slots, list) and slots and len(slots) == len(set(slots))
            and all(IDENTIFIER.fullmatch(x) for x in slots), "expected distinct slots")
    require(Path(config["lock_dir"]).is_absolute(), "shared lock_dir must be absolute")


def validate(config, plan, state):
    validate_config(config, state)
    require(plan["parent_sha256"] == state["incumbent"]["sha256"] and
            plan["contract_sha256"] == state["contract"]["sha256"], "stale plan")
    require(isinstance(plan["tasks"], list) and plan["tasks"], "empty plan")
    ids = {x["task"] for x in state["queue"]}
    targets = set()
    jobs = []
    for item in plan["tasks"]:
        require(not set(item).intersection({"propose", "compile", "verification", "candidate",
                                            "acceptance_id", "rollback", "workspace", "branch", "trail"}),
                "reserved task field")
        name, domain, target = item["task"], item["domain"], item["target"]
        require(IDENTIFIER.fullmatch(name) and name not in ids, "duplicate or invalid task")
        require(isinstance(target, str) and target.strip() and target not in targets,
                "duplicate or missing optimization target")
        ids.add(name)
        targets.add(target)
        require(IDENTIFIER.fullmatch(domain) and domain in config["commands"],
                "domain needs an explicitly configured adapter")
        if "exploration" in item:
            spec_branch = item["exploration"]
            require(isinstance(spec_branch, dict) and isinstance(spec_branch.get("hypothesis"), str)
                    and spec_branch["hypothesis"].strip(), "missing exploration hypothesis")
            steps = spec_branch.get("steps")
            require(isinstance(steps, list) and len(steps) >= 2
                    and all(isinstance(step, str) and step.strip() for step in steps),
                    "exploration needs at least two changes")
        argv = config["commands"][domain]
        verify_stage = "explore" if "exploration" in item else "verify"
        require(verify_stage in argv, f"configure {verify_stage} for {domain}")
        for stage in ("propose", verify_stage, "probe", "measure", "rollback", "compile"):
            if stage == "compile" and stage not in argv:
                continue
            args = argv[stage]
            require(isinstance(args, list) and args and all(isinstance(x, str) and x for x in args),
                    f"invalid {stage} adapter")
        require(Path(item["request"]).is_absolute(), "use absolute request paths")
        if domain == "parallel":
            require(item["changes_execution_shape"], "parallel changes require reprofiling")
        ref = immutable(item["request"])
        require(ref["sha256"] == item.get("request_sha256", ref["sha256"]), "request changed")
        request = check_evidence(ref)
        require(isinstance(request, dict) and request, "missing reviewed request")
        route = request.get("route")
        if isinstance(route, dict) and route.get("plugin") in PLUGINS:
            require(domain == "kernel", "route operator requests through kernel verification")
        if domain == "kernel":
            require(isinstance(route, dict), "missing operator route")
            require(route.get("plugin") in PLUGINS and route.get("action") in ACTIONS,
                    "kernel task needs a routable CANNBot request")
        require(type(item["changes_execution_shape"]) is bool, "declare shape invalidation")
        estimate = item.get("verify_seconds", 60)
        require(type(estimate) in (int, float) and math.isfinite(estimate) and estimate > 0,
                "invalid verification estimate")
        require(positive(item.get("priority", 1)), "invalid priority")
        job = dict(item, request=ref, contract=state["contract"],
                   proposal_parent=state["incumbent"], parent=state["incumbent"],
                   experiment_key=fingerprint(item, request))
        if "revisit_evidence" in item:
            require(Path(item["revisit_evidence"]).is_absolute(), "use absolute evidence paths")
            ref = immutable(item["revisit_evidence"])
            require(ref["sha256"] == item.get("revisit_sha256", ref["sha256"]), "revisit changed")
            evidence = check_evidence(ref)
            require(isinstance(evidence, dict) and evidence, "missing revisit evidence")
            job["revisit_evidence"] = ref
        jobs.append(job)
    return jobs


@contextmanager
def reserve(config, root, ledger):
    """Fence overlapping local runs. A crashed controller leaves a durable marker."""
    folder = Path(config["lock_dir"])
    folder.mkdir(parents=True, exist_ok=True)
    paths = [ledger / ".adaptive"] + [folder / ("slot-" + s) for s in sorted(config["slots"])]
    with ExitStack() as stack:
        for path in paths:
            handle = stack.enter_context(Path(str(path) + ".lock").open("a"))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        markers = [Path(str(path) + ".busy") for path in paths]
        for marker in markers:
            require(not marker.exists(), f"unreconciled lease: {marker}")
        for marker in markers:
            marker.write_text(str(root))
        yield
        # Only a clean exit releases the fence. Never unlink the flock inodes.
        for marker in markers:
            marker.unlink()


class Pool:
    def __init__(self, config, jobs, root, ledger, state):
        self.cfg, self.root, self.ledger, self.state = config, root, ledger, state
        self.progress = Progress(config, ledger, state)
        self.order = config.get("proposal_order", "roadmap")
        self.slots = config["slots"]
        self.limit = min(config["max_workers"], config["max_llm_concurrency"])
        self.width = min(self.limit, config["initial_workers"])
        self.todo = list(jobs)
        self.compiles, self.ready, self.verified = [], [], []
        self.running, self.results = {}, {}
        self.history = {job["domain"]: deque(maxlen=6) for job in jobs}
        self.peak = Counter()
        self.stop = None
        self.started = time.monotonic()

    def event(self, action, **fields):
        row = dict(action=action, seconds=round(time.monotonic() - self.started, 4), **fields)
        with (self.root / "events.jsonl").open("a") as out:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")

    def call(self, stage, job, slots):
        if stage != "rollback":
            for key in ("request", "contract", "parent", "propose", "compile", "revisit_evidence"):
                if key in job:
                    check_evidence(job[key])
        argv = self.cfg["commands"][job["domain"]][stage]
        return invoke(argv, stage, job, slots, self.cfg["timeout_seconds"])

    def launch(self, stage, job, slots):
        if stage == "verify" and "exploration" in job:
            future = self.executor.submit(verify_exploration, job,
                                          lambda j: self.call("explore", j, slots))
        elif stage == "integrate":
            future = self.executor.submit(integrate, self.ledger, job,
                                          lambda s, j: self.call(s, j, slots))
        else:
            future = self.executor.submit(self.call, stage, job, slots)
        self.running[future] = (stage, job, slots)
        count = sum(s == stage for s, _, _ in self.running.values())
        self.peak[stage] = max(self.peak[stage], count)
        self.event("start", task=job["task"], domain=job["domain"], stage=stage, slots=slots, width=self.width,
                   parent=job["parent"]["sha256"])

    def select(self):
        if self.order == "listed":
            return self.todo.pop(0)
        # Balance profile priority, smoothed recent success and in-flight work.
        loads = Counter(j["domain"] for _, j, _ in self.running.values())
        loads.update(j["domain"] for j in self.ready + self.compiles + self.verified)

        def score(job):
            key = job["domain"]
            outcomes = self.history[key]
            adaptive = job.get("priority", 1) * (1 + sum(outcomes)) / (
                (2 + len(outcomes)) * (1 + loads[key]))
            if self.order == "adaptive":
                return adaptive
            return self.progress.rank(job, adaptive)

        job = max(self.todo, key=score)
        self.todo.remove(job)
        return job

    def verification_order(self, job):
        # Subtracting the same current time from every estimate does not affect order.
        review = self.order == "roadmap" and self.progress.needs_review(job)
        return review, job["ready_at"] + job.get("verify_seconds", 60)

    def prune(self, queue):
        keep = []
        for job in queue:
            reason = self.progress.blocked(job)
            if reason:
                self.results[job["task"]] = reason
                self.event("skip", task=job["task"], reason=reason, domain=job["domain"])
            else:
                keep.append(job)
        queue[:] = keep

    def schedule(self):
        counts = Counter(stage for stage, _, _ in self.running.values())
        limit = self.progress.stop_reason()
        if limit:
            # Never abandon an active deployment, decision or rollback.
            if not counts["integrate"]:
                self.stop = limit
                self.event("stop", reason=limit)
            return
        for queue in (self.todo, self.compiles, self.ready, self.verified):
            self.prune(queue)
        occupied = {s for _, _, slots in self.running.values() for s in slots}
        free = [s for s in self.slots if s not in occupied]
        # A waiting integration drains device work. CPU work can still overlap.
        if self.verified and not occupied:
            job = self.verified.pop(0)
            if job["parent"] != self.state["incumbent"]:
                self.event("stale", task=job["task"])
                self.start_verify(job, free)
            else:
                self.launch("integrate", job, self.slots)
        elif not self.verified and not counts["integrate"]:
            while free and self.ready:
                job = min(self.ready, key=self.verification_order)
                if full_pool(job) and occupied:
                    break
                self.ready.remove(job)
                used = self.start_verify(job, free)
                occupied.update(used)
                free = [s for s in free if s not in occupied]
        while self.compiles and counts["compile"] < self.cfg["max_compile_concurrency"]:
            self.launch("compile", self.compiles.pop(0), [])
            counts["compile"] += 1
        backlog = len(self.ready) + len(self.verified) + len(self.compiles)
        if backlog >= self.cfg["backlog_limit"]:
            return
        while self.todo and counts["propose"] < self.width:
            if self.progress.deadline_reached():
                if not self.running:
                    self.stop = "WALL_CLOCK_LIMIT"
                break
            if self.progress.at_capacity():
                for pending in self.todo:
                    self.results[pending["task"]] = "TRIAL_LIMIT"
                self.todo.clear()
                self.event("stop_proposals", reason="TRIAL_LIMIT")
                break
            job = self.select()
            self.progress.started()
            folder = self.root / "tasks" / job["task"]
            folder.mkdir(parents=True)
            job.update(workspace=str(folder), parent=self.state["incumbent"],
                       proposal_parent=self.state["incumbent"])
            self.launch("propose", job, [])
            counts["propose"] += 1

    def start_verify(self, job, free):
        slots = self.slots if full_pool(job) else free[:1]
        job["parent"] = self.state["incumbent"]
        self.launch("verify", job, slots)
        return slots

    def complete(self, future):
        stage, job, slots = self.running.pop(future)
        name = job["task"]
        self.event("finish", task=name, stage=stage, slots=slots)
        try:
            output = future.result()
            if self.stop:
                self.results[name] = self.stop
                return
            if stage == "integrate":
                self.state = output
                entry = output["history"][-1]
                decision = entry["decision"]
                self.results[name] = decision
                self.history[job["domain"]].append(decision == "ACCEPT")
                self.progress.record(job, decision, self.state)
                self.event("decision", task=name, decision=decision, reason=entry.get("reason"),
                           progress=self.progress.summary())
                if decision == "ACCEPT" and job["changes_execution_shape"]:
                    self.stop = "REPROFILE_REQUIRED"
            elif stage == "verify":
                refs = output if "exploration" in job else verify_output(output, job)
                if "trail" in refs:
                    self.event("explored", task=name, trail=refs["trail"])
                if "stop_reason" in refs:
                    self.progress.record(job, "STOPPED", self.state)
                    self.results[name] = "STOPPED"
                    self.event("stopped", task=name, reason=refs["stop_reason"])
                    return
                action = "revalidate" if "verification" in job else "enqueue"
                self.state = transition(self.ledger, action, task=name,
                                        **{k: refs[k]["path"] for k in ("candidate", "verification")})
                job.update(refs)
                self.event(action, task=name)
                if action == "revalidate":
                    self.verified.insert(0, job)
                else:
                    self.verified.append(job)
            else:
                artifact = immutable(output / (stage + ".json"))
                require(check_evidence(artifact), "empty adapter output")
                job[stage] = artifact
                if stage == "propose" and "compile" in self.cfg["commands"][job["domain"]]:
                    self.compiles.append(job)
                else:
                    job["ready_at"] = time.monotonic()
                    self.ready.append(job)
        except Exception as exc:
            self.results[name] = "FAILED"
            self.history[job["domain"]].append(False)
            self.event("failure", task=name, stage=stage, error=repr(exc))
            if stage == "integrate" or isinstance(exc, Quarantine):
                raise Quarantine(f"reconcile {name} before resuming: {exc}") from exc
            self.progress.record(job, "FAILED", self.state)

    def adapt(self, idle_tick=False):
        before = self.width
        backlog = len(self.ready) + len(self.verified) + len(self.compiles)
        busy = sum(len(slots) for _, _, slots in self.running.values())
        if not idle_tick and backlog >= self.cfg["backlog_limit"]:
            self.width = max(1, self.width // 2)
        elif self.todo and busy < len(self.slots) and not backlog:
            self.width = min(self.limit, self.width + 1)
        if before != self.width:
            self.event("resize", before=before, width=self.width, backlog=backlog)

    def run(self):
        n = self.limit + self.cfg["max_compile_concurrency"] + len(self.slots)
        with ThreadPoolExecutor(max_workers=n) as self.executor:
            self.schedule()
            while self.running:
                done, _ = wait(self.running, timeout=5, return_when=FIRST_COMPLETED)
                for future in done:
                    self.complete(future)
                if not self.stop:
                    self.adapt(idle_tick=not done)
                    self.schedule()
        for job in self.todo + self.compiles + self.ready + self.verified:
            self.results[job["task"]] = self.stop or "UNSCHEDULED"
        outcomes = set(self.results.values())
        status = "COMPLETE"
        if outcomes & {"DUPLICATE", "DOMAIN_SUSPENDED"}:
            status = "REVIEW_REQUIRED"
        if "TRIAL_LIMIT" in outcomes:
            status = "TRIAL_LIMIT"
        if outcomes & {"FAILED", "ABORT"}:
            status = "FAILED"
        return {"status": self.stop or status, "progress": self.progress.summary(),
                "tasks": self.results, "peak": dict(self.peak),
                "incumbent": self.state["incumbent"], "seconds": time.monotonic() - self.started}


def run_reserved(config, plan, root, ledger, state, jobs):
    """Execute under a caller-held reserve(), including between-wave fencing in V4."""
    require(load(ledger / "acceptance_state.json") == state, "ledger changed before launch")
    atomic(root / "plan.json", plan)
    try:
        result = Pool(config, jobs, root, ledger, state).run()
    except BaseException as exc:
        atomic(root / "result.json", {"status": "QUARANTINED", "error": repr(exc)})
        raise
    atomic(root / "result.json", result)
    return result


def run(config, plan, root, ledger, dry_run=False):
    root, ledger = Path(root).resolve(), Path(ledger).resolve()
    state = load(ledger / "acceptance_state.json")
    jobs = validate(config, plan, state)
    if dry_run:
        progress = Progress(config, ledger, state)
        return {"status": "PLAN_ONLY", "progress": progress.summary(),
                "stop": progress.stop_reason() or ("TRIAL_LIMIT" if progress.at_capacity() else None),
                "blocked": {j["task"]: reason for j in jobs if (reason := progress.blocked(j))},
                "tasks": [j["task"] for j in jobs],
                "max_sessions": min(config["max_workers"], config["max_llm_concurrency"])}
    root.mkdir(parents=True, exist_ok=False)
    with reserve(config, root, ledger):
        return run_reserved(config, plan, root, ledger, state, jobs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("config", "plan", "run", "ledger"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    a = parser.parse_args()
    result = run(load(a.config), load(a.plan), a.run, a.ledger, a.dry_run)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["status"] in ("COMPLETE", "PLAN_ONLY") else 2)
