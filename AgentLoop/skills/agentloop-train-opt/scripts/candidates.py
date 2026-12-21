"""Combine tested domain proposals without embedding model names or knob catalogues."""
from itertools import combinations
import json
import math


def is_allreduce(op):
    """Use the logical operation, never message dtype or size, to set priority."""
    name = str(op).split("__", 1)[0].lower().replace("_", "")
    for prefix in ("hcom", "hccl", "nccl"):
        if name.startswith(prefix):
            name = name[len(prefix):]
            break
    return name in ("allreduce", "allreduceaicpukernel")


def choose(items, retained, trials):
    """Each unit carries its own dependency closure. Only combine explicit opt-ins."""
    def key(config):
        return json.dumps(config, sort_keys=True, allow_nan=False)

    tried = {key(t["config"]) for t in trials}
    ready, ids = [], set()
    for unit in items:
        name = unit["id"]
        if not name or name in ids:
            raise ValueError("duplicate or missing candidate id")
        ids.add(name)
        if (unit.get("local_checks") is not True or not unit.get("evidence")
                or unit.get("path") not in ("CRITICAL", "PARTIAL")):
            continue
        cost = unit["exposed_ms"]
        if type(cost) not in (float, int) or not math.isfinite(cost) or cost < 0:
            raise ValueError("invalid exposure")
        if not isinstance(unit["changes"], dict) or not unit["changes"]:
            raise ValueError("expected atomic changes")
        ready.append(unit)
    ready.sort(key=lambda u: (is_allreduce(u.get("op")), u["path"] != "CRITICAL",
                              -u["exposed_ms"], u["id"]))

    def compatible(a, b):
        return (is_allreduce(a.get("op")) == is_allreduce(b.get("op"))
                and a["id"] in b.get("compatible", []) and b["id"] in a.get("compatible", [])
                and all(k not in b["changes"] or b["changes"][k] == v
                        for k, v in a["changes"].items()))

    # A failed set is split before trying new, unrelated combinations.
    groups = []
    if trials and trials[-1].get("status") in ("ACCURACY_FAILED", "MEMORY_FAILED", "NO_E2E_GAIN",
                                                "RUN_FAILED", "NOT_VERIFIED", "LOSS_REVIEW_REQUIRED", "GRAD_REVIEW_REQUIRED"):
        last = trials[-1].get("units", [])
        bad = [u for u in ready if u["id"] in last]
        if len(bad) > 1:
            mid = len(bad)//2
            groups.extend((bad[:mid], bad[mid:]))
    for i, first in enumerate(ready):
        group = [first]
        for other in ready[i+1:]:
            if all(compatible(other, old) for old in group):
                group.append(other)
        groups.append(group)
    groups.extend([u] for u in ready)
    # Even a split or compatible set must not spend the first trial on AllReduce.
    groups.sort(key=lambda group: is_allreduce(group[0].get("op")))
    for group in groups:
        if not all(compatible(a, b) for a, b in combinations(group, 2)):
            continue
        config = dict(retained)
        for u in group:
            config.update(u["changes"])
        if config != retained and key(config) not in tried:
            return dict(config=config, units=[u["id"] for u in group], local_checks=True)
    return None
