"""Classify measured outcomes and feed observations back to the next planner."""
import json
from statistics import median

from serial_acceptance import check_evidence


def classify(entry, report):
    if entry["decision"] == "ACCEPT":
        return "IMPROVED", "refresh profile and inspect newly exposed waits"
    if entry["decision"] == "ABORT":
        reason = entry["reason"]
        actions = {"NOT_INVOKED": "trace real dispatch and graph replay",
                   "OOM": "measure peak rank, KV and graph memory before changing layout",
                   "CORRECTNESS_FAILED": "repair implementation against frozen reference",
                   "GRAPH_RECAPTURE_FAILED": "check graph invalidation and replay"}
        return reason, actions.get(reason, "repair runtime before continuing")
    if not report["whole_model_correctness_passed"]:
        return "CORRECTNESS_FAILED", "repair candidate against frozen reference"
    if not all(report["guards"].values()):
        return "GUARD_FAILED", "check scheduling, workload and tail latency"
    if report.get("local_gain_verified"):
        return "LOCAL_ONLY", "check coverage, overlap and integration cost"
    if entry["incremental_gain"] > 0:
        return "BELOW_THRESHOLD", "compare effect with noise and required threshold"
    return "NO_GAIN", "change hypothesis"


def metrics(report):
    groups = {}
    for sample in report.get("samples", []):
        for name, value in sample["metrics"].items():
            groups.setdefault(sample["side"], {}).setdefault(name, []).append(value)
    return {side: {k: median(v) for k, v in values.items()} for side, values in groups.items()}


def analyze(folder, tasks, result, state):
    history = {entry["task"]: entry for entry in state["history"]}
    starts, costs, errors = {}, {}, {}
    for line in (folder / "events.jsonl").read_text().splitlines():
        event = json.loads(line)
        name = event.get("task")
        if event["action"] == "start" and event["slots"]:
            starts[name] = (event["seconds"], len(event["slots"]))
        if event["action"] == "finish" and name in starts:
            start, slots = starts.pop(name)
            costs[name] = costs.get(name, 0) + (event["seconds"] - start) * slots
        if event["action"] in ("failure", "stopped"):
            errors[name] = event.get("reason", event.get("error"))
    feedback = []
    for task in tasks:
        name = task["task"]
        decision = result["tasks"][name]
        row = {k: task[k] for k in ("task", "domain", "target", "lane", "hypothesis")}
        row.update(decision=decision, slot_seconds=costs.get(name, 0))
        if name in history:
            entry = history[name]
            report = check_evidence(entry["report"])
            reason, action = classify(entry, report)
            row.update(reason=reason, action=action, gain=entry["incremental_gain"],
                       noise=entry["baseline_noise"], acceptance_id=entry["acceptance_id"],
                       parent=entry["parent"], candidate=entry["candidate"],
                       metrics=metrics(report), report=entry["report"])
        else:
            row.update(reason=errors.get(name, decision),
                       action="inspect adapter" if decision == "FAILED" else "reconsider on fresh evidence")
        feedback.append(row)
    return feedback


def write_report(root, state, summary):
    """A human-readable index. Only final AISBench measurements describe total gain."""
    spec = check_evidence(state["contract"])["aisbench"]
    primary = spec.get("primary", "output_token_throughput")
    rows = [row for wave in summary.get("waves", []) for row in wave["feedback"]]
    lines = ["# AgentLoop V4", "", f'结束状态 **{summary["status"]}**', "",
             f'初始版本 `{state["initial"]["sha256"]}`', "",
             f'当前保留版本 `{state["incumbent"]["sha256"]}`', ""]
    if check_evidence(state["contract"]).get("synthetic"):
        lines.insert(2, "**模拟数据，仅用于检查流程。**\n")
    if "calibration" in summary:
        lines.extend([f'A/A 波动下限 {summary["calibration"]["floor"]:.2%}', ""])
    final = summary.get("final")
    if final:
        verdict = "通过" if final["passed"] else "需复核，不能宣称整网提速"
        lines.extend([f'最终对照 {verdict}。主指标 `{primary}`，速率变化 {final["gain"]:+.2%}。'
                      "延迟类主指标以倒数计算速率。", "",
                      "| 指标中位数 | 初始 | 最终 |", "|---|---:|---:|"])
        for name, value in final["metrics"]["baseline"].items():
            candidate = final["metrics"]["candidate"][name]
            lines.append(f"| {name} | {value:.6g} | {candidate:.6g} |")
        lines.extend(["", "原始文件索引见 [final.json](final.json)。", ""])
    else:
        lines.extend(["没有最终组合对照结果。", ""])
    if rows:
        lines.extend(["| 本次实验 | 结论 | 增量速率 | 原因 | 设备槽秒 |", "|---|---|---:|---|---:|"])
        for row in rows:
            gain = "—" if row.get("gain") is None else f'{row["gain"]:+.2%}'
            label = row["target"].replace("|", " / ").replace("\n", " ")
            reason = row["reason"].replace("|", " / ").replace("\n", " ")
            lines.append(f'| {label} | {row["decision"]} | {gain} | {reason} | {row["slot_seconds"]:.2f} |')
        lines.extend(["", "增量相对于各次接入时的保留版本，不能相加。逐轮证据见各目录的 feedback.json。"])
    (root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
