"""Search guidance scoped to one V3 acceptance ledger, independent of promotion."""
import hashlib
import json
import time

from serial_acceptance import atomic, load, require

# Defaults break ties only. A measured bottleneck can move ahead via priority.
ROADMAP = ("parallel", "host", "graph", "kernel", "communication", "pd", "pooling", "spec_decode")
ALIASES = {"scheduler": "host", "multi_stream": "communication",
           "memory": "pooling", "pd_disaggregation": "pd"}
DEFAULTS = {"review_after": 3, "suspend_after": 5, "stop_after": 20}


def direction(job):
    return ALIASES.get(job["domain"], job["domain"])


def limits(config):
    settings = config.get("convergence", {})
    require(isinstance(settings, dict), "convergence must be an object")
    require(set(settings) <= set(DEFAULTS) | {"max_trials", "max_wall_seconds"},
            "unknown convergence setting")
    values = dict(DEFAULTS, **settings)
    require(all(type(v) is int and v > 0 for v in values.values()), "invalid convergence limit")
    require(values["review_after"] <= values["suspend_after"], "review must precede suspension")
    return values


def fingerprint(job, request):
    # Ignore location-only changes introduced by infer_profile_analyze.py.
    payload = {k: v for k, v in request.items() if k != "output_dir"}
    parts = [job["domain"], job["target"], payload, job.get("exploration")]
    return hashlib.sha256(json.dumps(parts, sort_keys=True, allow_nan=False).encode()).hexdigest()


class Progress:
    """Only the controller holding the V3 reservation writes this file."""

    def __init__(self, config, ledger, state):
        self.limits = limits(config)
        self.path = ledger / "search_progress.json"
        self.data = load(self.path) if self.path.exists() else {
            "contract": state["contract"]["sha256"], "initial": state["initial"]["sha256"],
            "started": time.time(), "trials": 0, "without_accept": 0,
        }
        require(self.data["contract"] == state["contract"]["sha256"]
                and self.data["initial"] == state["initial"]["sha256"], "search ledger mismatch")
        self.sync(state)

    def sync(self, state):
        parent = state["incumbent"]["sha256"]
        if parent != self.data.get("parent"):
            self.data.update(parent=parent, misses={}, seen=[], revisits={}, without_accept=0)

    def deadline_reached(self):
        seconds = self.limits.get("max_wall_seconds")
        return seconds is not None and time.time() - self.data["started"] >= seconds

    def stop_reason(self):
        if self.deadline_reached():
            return "WALL_CLOCK_LIMIT"
        if self.data["without_accept"] >= self.limits["stop_after"]:
            return "NO_PROGRESS"
        return None

    def at_capacity(self):
        return self.data["trials"] >= self.limits.get("max_trials", float("inf"))

    def fresh(self, job):
        evidence = job.get("revisit_evidence")
        return evidence and evidence["sha256"] not in self.data["revisits"].get(direction(job), [])

    def blocked(self, job):
        key = direction(job)
        if self.fresh(job):
            return None
        if job["experiment_key"] in self.data["seen"]:
            return "DUPLICATE"
        if self.data["misses"].get(key, 0) >= self.limits["suspend_after"]:
            return "DOMAIN_SUSPENDED"
        return None

    def started(self):
        self.data["trials"] += 1
        atomic(self.path, self.data)

    def record(self, job, outcome, state):
        self.sync(state)
        key = direction(job)
        if outcome != "ACCEPT":
            self.data["without_accept"] += 1
        # Broken tools count toward the global limit but do not disprove a hypothesis.
        if outcome in ("ROLLBACK", "RETAIN_LOCAL_ROLLBACK", "STOPPED"):
            misses = self.data["misses"]
            misses[key] = misses.get(key, 0) + 1
            self.data["seen"].append(job["experiment_key"])
            if "revisit_evidence" in job:
                self.data["revisits"].setdefault(key, []).append(job["revisit_evidence"]["sha256"])
        atomic(self.path, self.data)

    def needs_review(self, job):
        return (self.data["misses"].get(direction(job), 0) >= self.limits["review_after"]
                and not self.fresh(job))

    def rank(self, job, adaptive_score):
        key = direction(job)
        index = ROADMAP.index(key) if key in ROADMAP else len(ROADMAP)
        return (not self.needs_review(job), adaptive_score, key not in self.data["misses"], -index)

    def summary(self):
        misses = self.data["misses"]
        return dict(trials=self.data["trials"], without_accept=self.data["without_accept"],
                    review=[k for k, n in misses.items() if n >= self.limits["review_after"]],
                    suspended=[k for k, n in misses.items() if n >= self.limits["suspend_after"]],
                    untried=[k for k in ROADMAP if k not in misses])
