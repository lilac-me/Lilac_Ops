"""Compare same-step, same-group calls across ranks without assuming synchronized clocks."""
import argparse
from collections import defaultdict
import json
from pathlib import Path


def ordered(scan, op, group):
    result = []
    for bucket in scan["collectives"]:
        if (bucket["op"], bucket["group"]) != (op, group):
            continue
        identity = tuple(bucket[k] for k in ("ranks", "elements", "dtype", "algorithm"))
        if None in identity or bucket["calls"] != len(bucket["events"]):
            raise ValueError("incomplete bucket evidence")
        for event in bucket["events"]:
            if not event.get("host_chain"):
                raise ValueError("missing host identity")
            result.append((identity + (tuple(event["host_chain"]),), event))
    result.sort(key=lambda pair: pair[1]["start_ns"])
    if not result or len({e["start_ns"] for _, e in result}) != len(result):
        raise ValueError("empty or ambiguous collective order")
    return result


def align(scans, op, group):
    if len(scans) < 2:
        raise ValueError("need at least two ranks")
    inputs = {}
    anchor = None
    for scan in scans:
        window = scan["native_window"]
        rank = window["rank"]
        if not isinstance(rank, int) or rank < 0 or rank in inputs:
            raise ValueError("unknown or duplicate rank")
        if len(scan["steps"]) != 1 or not window["compute_in_step"]:
            raise ValueError("need one complete step")
        events = ordered(scan, op, group)
        signature = (scan["steps"][0]["id"], [key for key, event in events])
        if anchor is None:
            anchor = signature
        if signature != anchor:
            raise ValueError("different step, message, algorithm, host path or call order")
        inputs[rank] = events
    rows = []
    occurrences = defaultdict(int)
    for i, key in enumerate(anchor[1]):
        size, elements, dtype, algorithm, chain = key
        if size < len(inputs):
            raise ValueError("too many ranks for group")
        occurrences[key] += 1
        samples = []
        for rank, events in sorted(inputs.items()):
            e = events[i][1]
            elapsed = (e["start_ns"] - events[0][1]["start_ns"]) / 1e6
            samples.append(dict(rank=rank, name=e["name"], relative_start_ms=elapsed,
                                relative_finish_ms=elapsed + e["wall_ms"],
                                wall_ms=e["wall_ms"], exposed_ms=e["exposed_ms"],
                                timing=e["timing"], host_launch_ms=e["host_launch_ms"]))
        def spread(field):
            values = [s[field] for s in samples]
            return max(values) - min(values)
        rows.append(dict(index=i, occurrence=occurrences[key], host_chain=chain, ranks=size,
                         elements=elements, dtype=dtype, algorithm=algorithm, samples=samples,
                         start_drift_ms=spread("relative_start_ms"),
                         finish_drift_ms=spread("relative_finish_ms")))
    return dict(op=op, group=group, step=anchor[0], ranks=sorted(inputs), calls=rows,
                reference="Each rank's first start. Drift measures change, not absolute arrival skew.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--op", required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("scans", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(align([json.loads(p.read_text()) for p in args.scans], args.op, args.group),
                     ensure_ascii=False, indent=2, allow_nan=False))
