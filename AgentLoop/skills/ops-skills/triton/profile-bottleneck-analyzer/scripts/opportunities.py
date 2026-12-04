"""Identify evidence-backed optimization opportunities, not proven fusion legality."""
import csv
import math
import re
from collections import defaultdict
from decimal import Decimal

MATMUL = re.compile(r"matmul|mat_mul|gemm|grouped[_ ]?mm|batch[_ ]?mm|(?:^|_)bmm(?:_|$)", re.I)
VECTOR = re.compile(r"gelu|silu|swish|relu|sigmoid|tanh|exp|rsqrt|sqrt|cast|add|sub|mul|div|clamp|maximum|minimum|square|neg|activation", re.I)
VECTOR_CORES = {"AI_VECTOR_CORE", "AIV", "VECTOR_CORE"}
CUBE_CORES = {"AI_CORE", "AIC", "MIX_AIC", "MIX_AIV"}


def number(value):
    try:
        n = float(str(value).strip())
        return n if math.isfinite(n) else None
    except (TypeError, ValueError):
        return None


def norm(row):
    return {k.strip().replace("μ", "u").replace("µ", "u"): (v or "").strip()
            for k, v in row.items() if k is not None}


def known(value):
    return bool(value and value.lower() not in ("n/a", "none", "-", "nan"))


def compatible_operand(producer, consumer):
    """Shape/dtype hint only; flattened binary operands still need dataflow review."""
    def operands(shapes, dtypes):
        shapes = shapes.strip('"').split(";")
        dtypes = dtypes.strip('"').split(";")
        if len(shapes) != len(dtypes):
            return []
        result = []
        for shape, dtype in zip(shapes, dtypes):
            dims = tuple(x.strip() for x in shape.split(","))
            if dims and all(x.isdecimal() and int(x) > 0 for x in dims) and known(dtype):
                result.append((tuple(map(int, dims)), dtype))
        return result
    outputs = operands(producer["output_shape"], producer["output_dtype"])
    if len(outputs) != 1:
        return None
    shape, dtype = outputs[0]
    for other, other_dtype in operands(consumer["shape"], consumer["dtype"]):
        if dtype != other_dtype:
            continue
        exact = shape == other
        flattened = (len(shape) == 1 or len(other) == 1) and math.prod(shape) == math.prod(other)
        if exact or flattened:
            return {"kind": "same_shape" if exact else "flattened_same_numel",
                    "producer_shape": shape, "consumer_operand_shape": other, "dtype": dtype,
                    "dependency_proven": False}
    return None


def identify(path, steps, threshold=0.03, max_gap_us=5.0, max_shapes=5):
    steady = {str(int(s)) for s in steps}
    totals = defaultdict(float)
    matmuls = defaultdict(list)
    native_ops = defaultdict(list)
    streams = defaultdict(list)
    missing_timing = False
    unlocated_compute = False
    communication_summaries = 0
    with open(path, encoding="utf-8-sig", newline="") as f:
        for raw in csv.DictReader(f):
            r = norm(raw)
            st, dur = number(r.get("Step Id")), number(r.get("Duration(us)"))
            if st is None or str(int(st)) not in steady or dur is None or dur <= 0:
                continue
            step = str(int(st))
            totals[step] += dur
            name, kind = r.get("Name", ""), r.get("Type", "")
            core = r.get("Accelerator Core", "").upper()
            shape, dtype = r.get("Input Shapes", ""), r.get("Input Data Types", "")
            output, outdtype = r.get("Output Shapes", ""), r.get("Output Data Types", "")
            start = number(r.get("Start Time(us)", r.get("Task Start Time(us)")))
            stream = r.get("Stream ID", "")
            item = {"name": name, "type": kind, "step": step, "stream": stream,
                    "start_us": start, "duration_us": dur, "shape": shape, "dtype": dtype,
                    "start_time_text": r.get("Start Time(us)", r.get("Task Start Time(us)")),
                    "duration_time_text": r.get("Duration(us)"),
                    "output_shape": output, "output_dtype": outdtype, "core": core,
                    "task_id": r.get("Task ID", ""),
                    "pipe": {k: number(r[k]) for k in ("aic_mac_ratio", "aic_mte2_ratio",
                              "aiv_vec_ratio", "aiv_mte2_ratio", "aiv_mte3_ratio",
                              "cube_utilization(%)", "cube_utilization( %)")
                             if k in r and number(r[k]) is not None}}
            is_matmul = bool(MATMUL.search(name + " " + kind))
            if is_matmul:
                matmuls[name].append(item)
            if re.match(r"^(aclnn|aclop|ascendc|ascend_c)", name, re.I):
                native_ops[name].append(item)
            item["vector"] = (not is_matmul and core in VECTOR_CORES
                              and bool(VECTOR.search(name + " " + kind))
                              and known(shape) and known(dtype))
            if start is None or not known(stream):
                missing_timing = True
                if core == "COMMUNICATION" and name.lower().startswith("hcom_"):
                    # These are aggregate communication spans, not entries in a
                    # compute stream's launch sequence. Preserve their duration
                    # and disclose incomplete chronology without suppressing all
                    # advisory compute-stream fusion candidates.
                    communication_summaries += 1
                else:
                    unlocated_compute = True
            else:
                streams[(step, stream)].append(item)
    def ratio(rows):
        by_step = defaultdict(float)
        for row in rows:
            by_step[row["step"]] += row["duration_us"]
        return sum(by_step[s] / totals[s] if totals[s] else 0 for s in steady) / max(1, len(steady))

    mm = []
    for name, rows in matmuls.items():
        share = ratio(rows)
        if share < threshold:
            continue
        shapes = {}
        for row in rows:
            if known(row["shape"]) and known(row["dtype"]):
                key = (row["shape"], row["dtype"], row["core"])
                shapes.setdefault(key, {"shape": key[0], "dtype": key[1], "core": key[2]})
        mm.append({"name": name, "route": "matmul_mfu", "mean_op_ratio": share,
                   "calls": len(rows), "shapes": list(shapes.values())[:max_shapes],
                   "evidence": rows[:max_shapes], "status": "NEEDS_SOURCE_AND_FLOPS",
                   "note": "Pipe metrics are hints, not MFU; resolve GEMM semantics and FLOPs, then benchmark."})
    groups = defaultdict(list)
    # Unknown compute chronology still prevents an adjacency claim. Aggregate
    # communication spans do not globally invalidate located compute streams.
    if not unlocated_compute:
        for key, rows in streams.items():
            rows.sort(key=lambda r: Decimal(r["start_time_text"]))
            chain = []
            def flush():
                if len(chain) >= 2:
                    signature = tuple((r["name"], r["shape"], r["dtype"]) for r in chain)
                    groups[signature].append(list(chain))
                chain.clear()
            for row in rows:
                if not row["vector"]:
                    flush()
                    continue
                if chain:
                    prev = chain[-1]
                    # Epoch-scale microsecond floats lose sub-microsecond gaps.
                    # Use the exported decimals for ordering and adjacency.
                    gap = (Decimal(row["start_time_text"]) - Decimal(prev["start_time_text"])
                           - Decimal(prev["duration_time_text"]))
                    link = compatible_operand(prev, row)
                    # Matching shape is weak evidence only, never a proof of producer/consumer.
                    if (not 0 <= gap <= Decimal(str(max_gap_us)) or len(chain) >= 8
                            or link is None):
                        flush()
                    else:
                        row["previous_output_compatibility"] = link
                chain.append(row)
            flush()
    fusion = []
    for signature, chains in groups.items():
        share = ratio([r for chain in chains for r in chain])
        if share < threshold:
            continue
        fusion.append({"route": "vector_fusion", "names": [x[0] for x in signature],
                       "mean_op_ratio": share, "occurrences": len(chains),
                       "evidence": chains[:max_shapes], "status": "NEEDS_DATAFLOW_REVIEW",
                       "note": "Same stream/step, close timing and compatible shapes are not proof of dependency. Check real graph, aliasing, autograd and external consumers before generating a fused op."})
    native = [{"name": name, "mean_op_ratio": ratio(rows), "evidence": rows[:max_shapes]}
              for name, rows in native_ops.items() if ratio(rows) >= threshold]
    return {"native_hotspots": sorted(native, key=lambda x: -x["mean_op_ratio"]),
            "matmul_mfu": sorted(mm, key=lambda x: -x["mean_op_ratio"]),
            "vector_fusion": sorted(fusion, key=lambda x: -x["mean_op_ratio"]),
            "fusion_scan_complete": not missing_timing,
            "located_compute_fusion_scanned": not unlocated_compute,
            "unlocated_communication_summaries": communication_summaries,
            "note": "Kernel-duration shares are not critical-path wall time. Builtin candidates remain advisory."}
