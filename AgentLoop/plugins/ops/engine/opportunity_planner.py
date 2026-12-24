"""Compile live signals and optional agent proposals into a bounded V3 wave."""
from collections import Counter
from pathlib import Path
import uuid

from adaptive_pool import positive, validate
from critical_path import estimate, exposure, number
from deployment_strategy import strategy
from roadmap import Progress, ROADMAP, direction
from serial_acceptance import check_evidence, require


WEIGHTS = {"standard": 70, "combination": 20, "open": 10}
SHAPE_DOMAINS = {"parallel", "graph", "pd", "pd_disaggregation", "pooling", "memory", "spec_decode"}


def check_binding(document, job):
    require(document["observation_id"] == job["observation_id"] and
            document["parent_sha256"] == job["parent"]["sha256"] and
            document["contract_sha256"] == job["contract"]["sha256"], "stale observation")


def recipes(options, observation, advice):
    for recipe in options.get("recipes", []):
        if recipe["signal"] in observation["signals"]:
            yield recipe
    # Only import explicitly selected routes, never every profiler row by default.
    for ref in observation.get("routes", []):
        request = check_evidence(ref)
        route = request["route"]
        require(route["phase"] in ("prefill", "decode", "mixed"), "unbound kernel phase")
        target = f'{route["phase"]}.{route["name"]}'
        yield dict(signal=target, target=target, request=ref, domain="kernel", change="code",
                   hypothesis="reduce full invocation cost of " + target)
    for proposed in advice:
        require(proposed["domain"] in options.get("discover", []), "unapproved advisor domain")
        yield dict(proposed, lane="open")


def plan(config, state, ledger, options, observation, advice, spent, supported, noise):
    result = dict(parent_sha256=state["incumbent"]["sha256"],
                  contract_sha256=state["contract"]["sha256"], tasks=[])
    weights = options.get("weights", WEIGHTS)
    require(set(weights) == set(WEIGHTS) and all(positive(n) for n in weights.values()),
            "invalid exploration weights")
    progress = Progress(config, ledger, state)
    winners = {x["target"] for x in spent["feedback"] if x["decision"] == "ACCEPT"}
    tried = {x["target"] for x in spent["feedback"]
             if x.get("parent") == result["parent_sha256"] and
             x["decision"] in ("ROLLBACK", "RETAIN_LOCAL_ROLLBACK", "ABORT")}
    costs = Counter(spent["costs"])
    candidates, details = [], []
    signals = observation["signals"]
    for recipe in recipes(options, observation, advice):
        domain, target = recipe["domain"], recipe["target"]
        signal = signals[recipe["signal"]]
        require(isinstance(signal, dict) and signal and isinstance(target, str) and target.strip(),
                "missing observation or target")
        lane = recipe.get("lane", "combination" if "exploration" in recipe else "standard")
        require(lane in weights and isinstance(recipe["hypothesis"], str)
                and recipe["hypothesis"].strip(), "invalid lane or hypothesis")
        ref = recipe["request"]
        check_evidence(ref)
        require(Path(ref["path"]).is_absolute(), "absolute request path required")
        cost = recipe.get("verify_seconds", 60)
        require(number(cost) and cost > 0, "invalid cost")
        share = exposure(signal)
        gain = estimate(share, recipe.get("speedup"))
        priority = recipe.get("priority", 1)
        require(positive(priority), "invalid priority")
        # Unknown exposure remains eligible. Estimates only order the queue.
        value = gain if gain is not None else share
        ratios = [r.get("kernel_ratio") for r in signal.get("ranks", [])]
        # Kernel totals are only a tie breaker when there is no dependency evidence.
        hint = max((r for r in ratios if number(r) and 0 <= r <= 1), default=0)
        score = priority * (1 + hint if value is None else 1 + 100 * value) / cost
        change = recipe.get("change", "unknown")
        require(type(recipe.get("changes_execution_shape", False)) is bool, "invalid shape flag")
        shape = (domain in SHAPE_DOMAINS or change in ("topology", "layout", "graph", "unknown")
                 or recipe.get("changes_execution_shape", False))
        task = dict(task="v4-" + uuid.uuid4().hex, target=target, domain=domain, change=change,
                    changes_execution_shape=shape, lane=lane, verify_seconds=cost,
                    request=ref["path"], request_sha256=ref["sha256"],
                    hypothesis=recipe["hypothesis"], signal=recipe["signal"],
                    noise_floor=noise, priority=max(1, round(score * 1000)))
        task["deployment"] = strategy(task, supported)
        if "revisit_evidence" in recipe:
            check_evidence(recipe["revisit_evidence"])
            task["revisit_evidence"] = recipe["revisit_evidence"]["path"]
            task["revisit_sha256"] = recipe["revisit_evidence"]["sha256"]
        if "exploration" in recipe:
            task["exploration"] = recipe["exploration"]
        job, = validate(config, dict(result, tasks=[task]), state)
        reason = progress.blocked(job)
        # New profiler paths/timing jitter must not resurrect the same failed experiment.
        if target in tried and not progress.fresh(job):
            reason = "DUPLICATE"
        if target in winners:
            reason = "ALREADY_ACCEPTED"
        detail = dict(target=target, lane=lane, exposed_fraction=share, estimated_gain=gain,
                      score=score, blocked=reason, selected=False)
        details.append(detail)
        if not reason:
            key = direction(job)
            rank = ROADMAP.index(key) if key in ROADMAP else len(ROADMAP)
            candidates.append((progress.needs_review(job), rank, task, detail))
    chosen = set()
    while candidates and len(chosen) < options["wave_size"]:
        def order(item):
            review, rank, task, info = item
            lane = task["lane"]
            return (review, costs[lane] / weights[lane], -info["score"], rank)
        pick = min(candidates, key=order)
        candidates.remove(pick)
        _, _, task, detail = pick
        if task["target"] in chosen:
            continue
        detail["selected"] = True
        chosen.add(task["target"])
        result["tasks"].append(task)
        slots = 1 if task["domain"] == "kernel" and "exploration" not in task else len(config["slots"])
        costs[task["lane"]] += slots * task["verify_seconds"]
    return result, details
