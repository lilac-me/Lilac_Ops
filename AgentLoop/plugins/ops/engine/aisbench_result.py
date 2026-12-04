#!/usr/bin/env python3
"""Read one AISBench perf JSON/CSV pair without accepting partial runs.

The common JSON's service-wide output throughput is authoritative; the CSV's
per-request OutputTokenThroughput average is deliberately not used.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re


def number(value, unit=""):
    if isinstance(value, bool):
        raise ValueError("boolean metric")
    match = re.fullmatch(r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(.*?)\s*", str(value))
    if not match or match[2] not in ("", unit):
        raise ValueError(f"invalid metric or unit: {value!r}; expected {unit!r}")
    result = float(match[1])
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"invalid metric: {value!r}")
    return result


def read_result(common_path, requests, input_tokens, output_tokens):
    common_path = Path(common_path)
    csv_path = common_path.with_suffix(".csv")
    common = json.loads(common_path.read_text())
    keys = {
        "requests": ("Total Requests", ""), "success": ("Success Requests", ""),
        "failed": ("Failed Requests", ""), "input_tokens": ("Total Input Tokens", ""),
        "output_tokens": ("Total Generated Tokens", ""),
        "output_token_throughput": ("Output Token Throughput", "token/s"),
        "request_throughput": ("Request Throughput", "req/s"),
        "duration_ms": ("Benchmark Duration", "ms"),
    }
    metrics = {name: number(common[key]["total"], unit) for name, (key, unit) in keys.items()}
    expected = dict(requests=requests, success=requests, failed=0,
                    input_tokens=input_tokens, output_tokens=output_tokens)
    for name, value in expected.items():
        if metrics[name] != value:
            raise ValueError(f"incomplete or incomparable run: {name}={metrics[name]}, expected {value}")
    if requests <= 0 or metrics["duration_ms"] <= 0 or metrics["output_token_throughput"] <= 0:
        raise ValueError("empty or zero-duration performance run")
    for name, total in (("output_token_throughput", output_tokens), ("request_throughput", requests)):
        calculated = total * 1000 / metrics["duration_ms"]
        if not math.isclose(metrics[name], calculated, rel_tol=0.001, abs_tol=0.0001):
            raise ValueError(f"inconsistent service throughput: {name}")
    with csv_path.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["Stage"] == "total"]
    applicable=("TTFT","E2EL") if output_tokens==requests else ("TTFT","TPOT","ITL","E2EL")
    for name in applicable:
        selected = [r for r in rows if r["Performance Parameters"] == name]
        if len(selected) != 1:
            raise ValueError(f"expected exactly one total {name} row")
        row = selected[0]
        if number(row["N"]) <= 0:
            raise ValueError(f"missing {name} samples")
        if name != "ITL" and number(row["N"]) != requests:
            raise ValueError(f"incomplete {name} samples")
        for stat in ("Average", "P99"):
            metrics[f"{name.lower()}_{stat.lower()}_ms"] = number(row[stat], "ms")
    return {"status": "PERFORMANCE_MEASURED", "operator_acceptance": "NOT_VERIFIED",
            "metrics": metrics, "sources": [
                {"path": str(p.resolve()), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                for p in (common_path, csv_path)]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--common-json", required=True)
    p.add_argument("--requests", type=int, required=True)
    p.add_argument("--input-tokens", type=int, required=True)
    p.add_argument("--output-tokens", type=int, required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    result = read_result(a.common_json, a.requests, a.input_tokens, a.output_tokens)
    Path(a.out).write_text(json.dumps(result, indent=2) + "\n")
