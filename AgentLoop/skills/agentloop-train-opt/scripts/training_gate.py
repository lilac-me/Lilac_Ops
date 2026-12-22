"""Fail closed on unpaired work, unstable controls, accuracy drift or missing evidence."""
import argparse
import json
import math
import statistics
from pathlib import Path


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def number(x, minimum=0):
    require(type(x) in (int, float) and math.isfinite(x) and x >= minimum, f"invalid metric {x}")
    return x


def expected_env(policy, config):
    """Resolve every tracked setting from a frozen default plus the current overrides."""
    rules = policy.get("runtime_defaults", {})
    require(isinstance(rules, dict), "invalid runtime defaults")
    values = {}
    for name, rule in rules.items():
        require(isinstance(name, str) and name and isinstance(rule, dict)
                and isinstance(rule.get("key"), str) and rule["key"]
                and isinstance(rule.get("default"), str), "invalid runtime rule")
        value = config.get(rule["key"], rule["default"])
        require(type(value) in (str, int), "expected explicit environment string or integer")
        values[name] = str(value)
    return values


def check_env(policy, config, observed):
    for name, value in expected_env(policy, config).items():
        require(isinstance(observed, dict) and observed.get(name) == value,
                "missing or stale runtime setting: " + name)


def check_length(run, policy):
    # Legacy pairs without length metadata are replayable only against each other.
    if "sequence_length" in policy or "sequence_length" in run or "padded_global_batch_size" in run:
        length = run.get("sequence_length")
        require(type(length) is int and length > 0, "missing or invalid effective sequence_length")
        require(length == policy.get("sequence_length", length), "effective sequence_length differs from policy")
        if "padded_global_batch_size" in policy:
            require(run.get("padded_global_batch_size") == policy["padded_global_batch_size"],
                    "global batch size differs from frozen workload")
        if "padded_global_batch_size" in run:
            batch = run["padded_global_batch_size"]
            require(type(batch) is int and batch > 0, "invalid padded_global_batch_size")
            require(all(s["tokens"][0] == length * batch for s in run["samples"]),
                    "physical tokens differ from padded batch size times sequence length")
        return length
    return None


def window_mfu(run, policy):
    """Use model work for logical samples once, never executed FLOPs or mean step percentages."""
    require(run.get("flops_counter") == policy["flops_counter"], "FLOP counter mismatch")
    values = [s.get("useful_flops") for s in run["samples"][policy["warmup"]:policy["end"]]]
    require(len(values) == policy["end"] - policy["warmup"] and
            all(type(n) is int and n > 0 for n in values), "missing useful model FLOPs")
    seconds = number(run["max_rank_window_seconds"])
    require(seconds > 0, "invalid window duration")
    ratio = sum(values) / (policy["world_size"] * policy["peak_tflops_per_rank"] * 1e12 * seconds)
    require(0 < ratio <= 1, "implausible MFU, verify peak and partition accounting")
    return ratio


def check_policy(policy):
    expected_env(policy, {})
    if "min_compute_fraction" in policy:
        import compute_share
        compute_share.validate(policy)
    require(policy.get("objective", "mean_complete_step_ms") in ("mean_complete_step_ms", "window_mfu"),
            "unknown objective")
    if "padded_global_batch_size" in policy:
        batch = policy["padded_global_batch_size"]
        require(type(batch) is int and batch > 0 and "sequence_length" in policy, "invalid frozen batch")
    if policy.get("objective") == "window_mfu":
        require(number(policy.get("peak_tflops_per_rank")) > 0 and
                isinstance(policy.get("flops_counter"), str) and policy["flops_counter"].strip(),
                "missing peak or FLOP counter")
        if "sequence_length" in policy:
            require("padded_global_batch_size" in policy, "pin the original global batch for padded MFU")
    if "sequence_length" in policy:
        require(type(policy["sequence_length"]) is int and policy["sequence_length"] > 0,
                "invalid sequence_length")
    for key in ("steps", "world_size", "warmup", "end", "pairs"):
        require(type(policy[key]) is int, f"invalid {key}")
    require(0 <= policy["warmup"] < policy["end"] <= policy["steps"], "timing window")
    require(policy["pairs"] >= 3 and policy["world_size"] > 0, "invalid pair or rank count")
    require(policy.get("grad_mode", "bounded") in ("bounded", "no_spike"), "unknown grad_mode")
    for k in ("loss", "grad_norm"):
        if k == "grad_norm" and policy.get("grad_mode") == "no_spike" and k not in policy:
            continue
        atol, rtol = policy[k]
        number(atol)
        number(rtol)
    require(type(policy.get("require_determinism", True)) is bool, "invalid determinism flag")
    require(type(policy.get("require_packing", False)) is bool, "invalid packing flag")
    require(type(policy.get("require_real_images", False)) is bool, "invalid image workload flag")
    require(0 < number(policy["min_gain"]) < 1, "invalid min_gain")
    require(number(policy["hbm_limit_mib"]) > 0, "invalid HBM limit")
    number(policy["reserved_delta"])
    if "target_step_ms" in policy:
        require(number(policy["target_step_ms"]) > 0, "invalid target")


def steps(run, policy):
    rows = run["samples"]
    require(all(type(s["step"]) is int for s in rows) and
            [s["step"] for s in rows] == list(range(1, policy["steps"] + 1)), "missing/duplicate step")
    for s in rows:
        for k in ("loss", "grad_norm"):
            number(s[k])
    return rows


def drift(a, b, policy):
    """Also usable for rejection-only audits where old evidence is incomplete."""
    require(check_length(a, policy) == check_length(b, policy), "different sequence_length")
    pairs = list(zip(steps(a, policy), steps(b, policy)))
    report = {}
    for k in ("loss", "grad_norm"):
        observe = k == "grad_norm" and policy.get("grad_mode") == "no_spike"
        atol, rtol = map(number, policy.get(k, (0, 0)) if observe else policy[k])
        idx = int(k == "grad_norm")
        errors = []
        for x, y in pairs:
            values = [(x[k], y[k])]
            if "rank_range" in x and "rank_range" in y:
                values.extend(zip(x["rank_range"][idx], y["rank_range"][idx]))
            for ref, observed in values:
                delta = abs(number(ref) - number(observed))
                bound = atol + rtol * abs(ref)
                errors.append(dict(step=x["step"], absolute=delta, bound=bound,
                                   reference=ref, observed=observed))
        bad = [e for e in errors if e["absolute"] > e["bound"]]
        report[k] = dict(first_failure=bad[0] if bad else None,
                         failed_steps=sorted({e["step"] for e in bad}),
                         worst=max(errors, key=lambda e: e["absolute"] - e["bound"]))
        if observe:
            # Relative drift is descriptive. Surface new upward excursions for
            # review, including rank extremes and the right edge of a short run.
            def series(row):
                return [number(row[k])] + [number(v) for v in row.get("rank_range", [[], []])[1]]
            rising = []
            for i, (ref, obs) in enumerate(pairs):
                old = series(pairs[i-1][1]) if i else []
                if any(v > u and (j >= len(old) or v > old[j])
                       for j, (u, v) in enumerate(zip(series(ref), series(obs)))):
                    rising.append(obs["step"])
            report[k].update(mode="no_spike", review_steps=rising,
                             annotated_steps=report[k]["failed_steps"] if k in policy else [],
                             failed_steps=[])
    return report


def check_run(run, policy):
    rows = steps(run, policy)
    n, start, end = (policy[k] for k in ("steps", "warmup", "end"))
    require(0 <= start < end <= n and run["profiling_enabled"] is False, "timing window")
    require((run["completed_steps"], run["warmup_steps"], run["measurement_end_step"],
             run["measured_steps"], run["world_size"]) ==
            (n, start, end, end - start, policy["world_size"]), "workload dimensions")
    require(type(run["deterministic"]) is bool and run["identity"] and run["run_tag"]
            and isinstance(run["runtime_env"], dict) and run["runtime_env"]
            and (run.get("mesh") or number(run["mesh_sp"]) > 0),
            "missing run identity or effective config")
    if policy.get("require_determinism", True):
        require(run["deterministic"], "determinism required by policy")
    if any("packing" in row for row in rows) or policy.get("require_packing", False):
        require(all(isinstance(row.get("packing"), str) and row["packing"].strip() for row in rows),
                "missing packing digest")
    if policy.get("require_real_images"):
        require(run.get("data_kind") == "real", "real training data required")
        for row in rows:
            counts = row.get("image_workload")
            require(isinstance(counts, list) and len(counts) == 2 and
                    all(type(v) is int and v >= 0 for v in counts) and
                    counts[1] >= counts[0] and bool(counts[0]) == bool(counts[1]),
                    "missing or invalid real image and patch counts")
            if counts[0]:
                digest = row.get("image_digest")
                require(isinstance(digest, str) and len(digest) == 64 and
                        all(c in "0123456789abcdef" for c in digest), "missing ordered image SHA-256")
        require(any(row["image_workload"][0] for row in rows[max(1, start):end]),
                "no real images in timed steps after first optimizer update")
    for row in rows:
        require(row["batch"] and len(row["tokens"]) == 2 and
                all(type(x) is int and x > 0 for x in row["tokens"]) and
                row["tokens"][0] >= row["tokens"][1], "step workload")
        require(len(row["rank_range"]) == 3, "rank metrics missing")
        for k, (lo, hi) in zip(("loss", "grad_norm", "lr"), row["rank_range"]):
            require(number(lo) <= number(row[k]) <= number(hi), "inconsistent rank ranges")
        require(row["rank_range"][2][0] == row["rank_range"][2][1], "rank LR mismatch")
    for j, k in enumerate(("global_physical_input_tokens_including_padding", "global_supervised_tokens")):
        require(sum(s["tokens"][j] for s in rows[start:end]) == run[k], k)
    ms = number(run["mean_complete_step_ms"])
    require(ms > 0 and math.isclose(ms * (end - start), number(run["max_rank_window_seconds"]) * 1000,
                                     rel_tol=1e-6), "invalid completion time")
    require(number(run["max_peak_reserved_bytes"]) > 0, "allocator data")
    require(0 < number(run["hbm_max_mib"]), "missing HBM samples")
    workload = [(s["batch"], s.get("packing"), s["tokens"], s["lr"]) for s in rows]
    if policy.get("require_real_images"):
        workload = [fields + (s["image_workload"], s.get("image_digest"))
                    for fields, s in zip(workload, rows)]
    if policy.get("objective") == "window_mfu":
        window_mfu(run, policy)
        workload = (workload, [s["useful_flops"] for s in rows[start:end]])
    return run["identity"], run["deterministic"], workload, check_length(run, policy)


def config(run):
    return run.get("mesh", run.get("mesh_sp")), run["runtime_env"]


def evaluate(policy, controls, candidates, evidence, original=None):
    check_policy(policy)
    floor = policy["min_gain"]
    require(len(controls) >= 2 and len(candidates) <= len(controls), "need A/A first or missing pair")
    runs = controls + candidates
    require(len({r["run_tag"] for r in runs}) == len(runs), "duplicate run")
    identity = check_run(controls[0], policy)
    for r in runs[1:]:
        require(check_run(r, policy) == identity, "different checkpoint, batch, packing, image workload, token counts, LR or sequence_length")
    for group in (controls, candidates):
        require(all(config(r) == config(group[0]) for r in group), "config changed across repeats")
    if original is None:
        original = controls[0]
    require(check_run(original, policy) == identity, "original baseline workload mismatch")
    aa = [drift(controls[0], r, policy) for r in controls[1:]]
    ab = [drift(a, b, policy) for a, b in zip(controls, candidates)]
    anchor_controls = [drift(original, a, policy) for a in controls]
    anchor_candidates = [drift(original, b, policy) for b in candidates]
    result = dict(aa=aa, ab=ab, original=original["run_tag"], original_controls=anchor_controls,
                  original_candidates=anchor_candidates, accepted=False)
    if "min_compute_fraction" in policy:
        from compute_share import assess
        result["control_compute_share"] = assess(controls[0], policy)
        if candidates:
            result["compute_share"] = assess(candidates[0], policy)
            require(result["control_compute_share"]["optimizer_step"] == result["compute_share"]["optimizer_step"],
                    "profiled optimizer step changed")
    if policy.get("objective") == "window_mfu":
        controls_mfu = [window_mfu(r, policy) for r in controls]
        trial_mfu = [window_mfu(r, policy) for r in candidates]
        result["window_mfu"] = dict(controls=controls_mfu, candidates=trial_mfu,
            pair_relative_gains=[b/a-1 for a,b in zip(controls_mfu, trial_mfu)],
            control_noise=(max(controls_mfu)-min(controls_mfu))/statistics.median(controls_mfu),
            original=window_mfu(original, policy))
    if candidates:
        base_mesh, base_env = config(controls[0])
        trial_mesh, trial_env = config(candidates[0])
        changed = sorted(k for k in set(base_env) | set(trial_env)
                         if k not in base_env or k not in trial_env or base_env[k] != trial_env[k])
        contrast = dict(mesh_changed=base_mesh != trial_mesh, changed_settings=changed,
                        control_mesh=base_mesh, candidate_mesh=trial_mesh,
                        max_reserved_delta_bytes=max(b["max_peak_reserved_bytes"] -
                            min(a["max_peak_reserved_bytes"], original["max_peak_reserved_bytes"])
                            for a, b in zip(controls, candidates)))
        if contrast["mesh_changed"]:
            contrast["check"] = ("REPLAY_MESH_ONLY" if changed else "COMPARE_FIRST_UPDATE")
        result["contrast"] = contrast
    if any(r["hbm_max_mib"] > number(policy["hbm_limit_mib"]) for r in runs + [original]):
        return dict(result, status="MEMORY_FAILED")
    if any(r["run_tag"] == original["run_tag"] and r != original for r in runs):
        raise ValueError("original tag reused for different evidence")
    for reports, status in ((aa, "BASELINE_UNSTABLE"),
                            (anchor_controls, "REFERENCE_DRIFT"),
                            (ab + anchor_candidates, "ACCURACY_FAILED")):
        if any(v["failed_steps"] for report in reports for v in report.values()):
            return dict(result, status=status)
    if any(a["max_peak_reserved_bytes"] - original["max_peak_reserved_bytes"] > policy["reserved_delta"]
           for a in controls):
        return dict(result, status="MEMORY_FAILED")
    if not candidates:
        return dict(result, status="CONTROL_READY")
    require(config(controls[0]) != config(candidates[0]), "no effective config change")
    if result["contrast"]["max_reserved_delta_bytes"] > policy["reserved_delta"]:
        return dict(result, status="MEMORY_FAILED")
    times = [a["mean_complete_step_ms"] for a in controls]
    trial = [b["mean_complete_step_ms"] for b in candidates]
    noise = (max(times) - min(times)) / statistics.median(times)
    gains = [1 - b/a for a, b in zip(times, trial)]
    result.update(noise=noise, pair_step_reductions=gains, threshold=max(noise, floor))
    if "target_step_ms" in policy:
        target = policy["target_step_ms"]
        result.update(target_step_ms=target, slowest_candidate_ms=max(trial),
                      target_met=max(trial) < target)
        if not result["target_met"]:
            return dict(result, status="TARGET_MISSED")
    if len(ab) < policy["pairs"] or len(ab) != len(controls):
        return dict(result, status="SCREEN_ONLY")
    if (evidence.get("runs") != [r["run_tag"] for r in runs]
            or not all(evidence.get(k) is True for k in
                       ("dispatch_verified", "local_checks", "profile_rescan", "resources_verified"))):
        return dict(result, status="NOT_VERIFIED")
    if policy.get("grad_mode") == "no_spike":
        # A shape/layout change can legitimately move norms. Ask the adapter
        # for its paired loss/gradient review, never a percentage override.
        flagged = [d["grad_norm"]["review_steps"] for d in aa + anchor_controls + ab + anchor_candidates]
        if any(flagged):
            review = evidence.get("gradient_review") or {}
            if not (review.get("runs") == evidence["runs"] and review.get("evidence")
                    and review.get("no_spike") is True):
                return dict(result, status="GRAD_REVIEW_REQUIRED", review_steps=flagged)
    passed = min(gains) >= floor and min(gains) > noise
    if "window_mfu" in result:
        score = result["window_mfu"]
        worst = min(score["pair_relative_gains"])
        passed = min(gains) > 0 and worst >= floor and worst > score["control_noise"]
        result.update(objective="window_mfu", threshold=max(floor, score["control_noise"]))
    status = "BOUNDED_GAIN" if passed else "NO_E2E_GAIN"
    if passed and "compute_share" in result and not result["compute_share"]["passed"]:
        status = "COMPUTE_TARGET_MISSED"
        result["search_gain"] = True
        passed = False
    return dict(result, status=status, accepted=passed,
                throughput_gain=sum(times)/sum(trial)-1,
                median_window_step_ms=[statistics.median(group) for group in (times, trial)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--audit-only", action="store_true", help="reject drift even with incomplete old evidence")
    args = parser.parse_args()
    path = args.manifest
    try:
        m = json.loads(path.read_text())
        def read(key):
            return [json.loads((path.parent / p).read_text()) for p in m[key]]
        controls, candidates = read("controls"), read("candidates")
        if args.audit_only:
            require(len(controls) == len(candidates) == 1, "audit needs exactly one pair")
            audit = drift(controls[0], candidates[0], m["policy"])
            failed = any(v["failed_steps"] for v in audit.values())
            out = dict(status="ACCURACY_FAILED" if failed else "NOT_VERIFIED", accepted=False, audit=audit)
        else:
            original = json.loads((path.parent / m["original"]).read_text()) if "original" in m else None
            out = evaluate(m["policy"], controls, candidates, m.get("evidence", {}), original)
    except (ValueError, KeyError, TypeError, OSError, IndexError, OverflowError, AttributeError) as exc:
        out = dict(status="NOT_VERIFIED", accepted=False, error=str(exc))
    print(json.dumps(out, indent=2, allow_nan=False))
    return 0 if out["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
