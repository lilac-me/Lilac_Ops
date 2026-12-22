"""Use one native optimizer step per profiled rank. Communication is inclusive."""
import math


def validate(policy):
    target = policy.get("min_compute_fraction")
    ranks = policy.get("profile_ranks")
    if not (type(target) in (int, float) and 0 < target <= 1):
        raise ValueError("min_compute_fraction must be in (0, 1]")
    if not (isinstance(ranks, list) and ranks and
            all(type(i) is int and 0 <= i < policy["world_size"] for i in ranks)
            and len(ranks) == len(set(ranks))):
        raise ValueError("freeze unique profile_ranks before measurement")


def assess(record, policy):
    validate(policy)
    target = policy["min_compute_fraction"]
    step = record.get("profiled_optimizer_step")
    if not (type(step) is int and record["measurement_end_step"] < step <= record["completed_steps"]):
        raise ValueError("expected separate optimizer step after timing window")
    shares = {}
    total = work = 0.
    for sample in record.get("native_steps", []):
        rank = sample.get("rank")
        if (type(rank) is not int or rank in shares or rank not in policy["profile_ranks"]
                or sample.get("run_tag") != record["run_tag"] or sample.get("optimizer_step") != step
                or not sample.get("evidence")):
            raise ValueError("invalid rank or stale optimizer step evidence")
        row = sample["step_trace_time_us"]
        c, e, f, h, stage = (float(row[k]) for k in
            ("Computing", "Communication(Not Overlapped)", "Free", "Communication", "Stage"))
        elapsed = c + e + f
        if not (all(math.isfinite(v) and v >= 0 for v in (c, e, f, h, stage))
                and elapsed > 0 and stage > 0 and e <= h + 1
                and math.isclose(elapsed, stage, abs_tol=1, rel_tol=1e-7)):
            raise ValueError("invalid native profile decomposition")
        work += c
        total += elapsed
        shares[rank] = dict(fraction=c/elapsed, compute_ms=c/1000, exposed_ms=e/1000,
                            free_ms=f/1000, comm_ms=h/1000, stage_ms=elapsed/1000,
                            excess_noncompute_ms=max(0., elapsed-c/target)/1000)
    if set(shares) != set(policy["profile_ranks"]):
        raise ValueError("missing profile ranks")
    minimum = min(v["fraction"] for v in shares.values())
    return dict(run_tag=record["run_tag"], optimizer_step=step, minimum=minimum, weighted=work/total,
                by_rank={str(k):v for k,v in shares.items()}, target=target, passed=work/total >= target)
